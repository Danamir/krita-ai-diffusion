from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from enum import Enum
from time import time
from typing import Any

from PyQt6.QtCore import QByteArray, QObject
from PyQt6.QtGui import QImageReader
from PyQt6.QtWidgets import QMessageBox

from . import eventloop
from .backend.api import InpaintMode, LoraInput
from .image import Image, ImageCollection
from .localization import translate as _
from .model.control import ControlLayer, ControlLayerList
from .model.custom_workflow import CustomWorkspace
from .model.jobs import Job, JobFlag, JobKind, JobParams, JobQueue
from .model.model import DocumentModel, InpaintContext, MaskSource
from .model.properties import deserialize, serialize
from .model.region import Region, RootRegion
from .settings import settings
from .style import Style, Styles
from .text import pattern_lora
from .util import client_logger as log
from .util import encode_json

# Version of the persistence format, increment when there are breaking changes
version = 2


@dataclass
class RecentlyUsedSync:
    """Stores the most recently used parameters for various settings across all models.
    This is used to initialize new models with the last used parameters if they are
    created from scratch (not opening an existing .kra with stored settings).
    """

    style: str = ""
    edit_style: str = ""
    batch_count: int = 1
    translation_enabled: bool = True
    inpaint_mode: str = "automatic"
    inpaint_use_model: bool | None = None
    inpaint_context: str = "automatic"
    upscale_model: str = ""

    @staticmethod
    def from_settings():
        try:
            names = {f.name for f in fields(RecentlyUsedSync)}
            values = {k: v for k, v in settings.document_defaults.items() if k in names}
            return RecentlyUsedSync(**values)
        except Exception as e:
            log.warning(f"Failed to load default document settings: {type(e)} {e}")
            return RecentlyUsedSync()

    def track(self, model: DocumentModel):
        try:
            if _find_annotation(model.document, "ui.json") is None:
                if style := Styles.list().find(self.style):
                    model.style = style
                if edit_style := Styles.list().find(self.edit_style):
                    model.edit_style = edit_style
                model.batch_count = self.batch_count
                model.translation_enabled = self.translation_enabled
                model.inpaint.mode = InpaintMode.__members__.get(
                    self.inpaint_mode, InpaintMode.automatic
                )
                model.inpaint.use_inpaint = self.inpaint_use_model
                model.upscale.upscaler = self.upscale_model
                if self.inpaint_context != InpaintContext.layer_bounds.name:
                    model.inpaint.context = InpaintContext[self.inpaint_context]
        except Exception as e:
            log.warning(f"Failed to apply default settings to new document: {type(e)} {e}")

        model.style_changed.connect(self._set("style"))
        model.edit_style_changed.connect(self._set("edit_style"))
        model.batch_count_changed.connect(self._set("batch_count"))
        model.translation_enabled_changed.connect(self._set("translation_enabled"))
        model.inpaint.mode_changed.connect(self._set("inpaint_mode"))
        model.inpaint.use_inpaint_changed.connect(self._set("inpaint_use_model"))
        model.inpaint.context_changed.connect(self._set("inpaint_context"))
        model.upscale.upscaler_changed.connect(self._set("upscale_model"))

    def _set(self, key):
        def setter(value):
            if isinstance(value, Style):
                value = value.filename
            if isinstance(value, Enum):
                value = value.name
            setattr(self, key, value)
            self._save()

        return setter

    def _save(self):
        settings.document_defaults = asdict(self)
        settings.save()


@dataclass
class _HistoryResult:
    id: str
    slot: int  # annotation slot where images are stored
    offsets: list[int]  # offsets in bytes for result images
    params: JobParams
    kind: JobKind = JobKind.diffusion
    flags: dict[int, JobFlag] = field(default_factory=dict)
    timestamp: str = ""

    @staticmethod
    def from_dict(data: dict[str, Any]):
        data["params"] = JobParams.from_dict(data["params"])
        data["kind"] = JobKind[data.get("kind", "diffusion")]
        in_use = data.pop("in_use", {})
        data["flags"] = {int(k): JobFlag(v) for k, v in data.get("flags", {}).items()}
        for index, used in in_use.items():
            if used:
                i = int(index)
                data["flags"][i] = data["flags"].get(i, JobFlag(0)) | JobFlag.applied
        return _HistoryResult(**data)


class ModelSync:
    """Synchronizes the model with the document's annotations."""

    def __init__(self, model: DocumentModel):
        self._model = model
        self._history: list[_HistoryResult] = []
        self._memory_used: dict[int, int] = {}  # slot -> memory used for images in bytes
        self._slot_index = 0
        self._last_change = 0
        self._save_task: asyncio.Task | None = None
        self._image_task: asyncio.Future | None = None
        if state_bytes := _find_annotation(model.document, "ui.json"):
            try:
                self._load(model, state_bytes.data())
            except Exception as e:
                msg = _("Failed to load state from") + f" {model.document.filename}: {e}"
                log.exception(msg)
                QMessageBox.warning(None, "AI Diffusion Plugin", msg)
        self._track(model)

    def __del__(self):
        try:
            if self._image_task is not None and not self._image_task.done():
                eventloop.run_until_complete(self._image_task)
        except Exception as e:
            log.warning(f"Persistence: failed to wait for image task completion: {e}")

    def _save(self):
        model = self._model
        state = _serialize(model)
        state["version"] = version
        state["preview_layer"] = model.preview_layer_id
        state["inpaint"] = _serialize(model.inpaint)
        state["upscale"] = _serialize(model.upscale)
        state["live"] = _serialize(model.live)
        state["animation"] = _serialize(model.animation)
        state["custom"] = _serialize_custom(model.custom)
        state["history"] = [asdict(h) for h in self._history]
        state["root"] = _serialize(model.regions)
        state["regions"] = [_serialize(r) for r in model.regions]
        regions = [model.regions, *model.regions]
        state["control"] = [
            {**_serialize(c), "region": regions.index(c._region)}
            for c in model.control.all
            if not c.prompt_kind
        ]
        state_str = json.dumps(state, indent=2, default=encode_json)
        state_bytes = QByteArray(state_str.encode("utf-8"))
        model.document.annotate("ui.json", state_bytes)

    def _load(self, model: DocumentModel, state_bytes: bytes):
        state = json.loads(state_bytes.decode("utf-8"))
        _upgrade(state)
        model.try_set_preview_layer(state.get("preview_layer", ""))
        state["loras"] = [LoraInput.from_dict(lora) for lora in state.get("loras", [])]
        _deserialize(model, state)
        inpaint_state = state.get("inpaint", {})
        if inpaint_state.get("mode") not in InpaintMode._value2member_map_:
            inpaint_state["mode"] = InpaintMode.automatic.value
        _deserialize(model.inpaint, inpaint_state)
        _deserialize(model.upscale, state.get("upscale", {}))
        _deserialize(model.live, state.get("live", {}))
        _deserialize(model.animation, state.get("animation", {}))
        _deserialize_custom(model.custom, state.get("custom", {}), model.name)
        # Restore manual controls before prompt text reconstructs its own controls.
        region_states = state.get("regions", [])
        regions = [model.regions, *(model.regions.emplace() for _ in region_states)]
        for control_state in state.get("control", []):
            region_index = control_state.get("region", 0)
            region = regions[region_index] if region_index < len(regions) else model.regions
            _deserialize(model.control.emplace(region), control_state)
        _deserialize(model.regions, state.get("root", {}))
        for region, region_state in zip(regions[1:], region_states):
            _deserialize(region, region_state)

        for result in state.get("history", []):
            item = _HistoryResult.from_dict(result)
            if images_bytes := _find_annotation(model.document, f"result{item.slot}.webp"):
                job = model.jobs.add_job(Job(item.id, item.kind, item.params))
                if item.timestamp:
                    job.timestamp = datetime.fromisoformat(item.timestamp)
                job.flags = item.flags
                results = ImageCollection.from_bytes(images_bytes, item.offsets)
                model.jobs.set_results(job, results)
                model.jobs.notify_finished(job)
                self._history.append(item)
                self._memory_used[item.slot] = images_bytes.size()
                self._slot_index = max(self._slot_index, item.slot + 1)

    def _track(self, model: DocumentModel):
        model.modified.connect(self._save_later)
        model.inpaint.modified.connect(self._save_later)
        model.upscale.modified.connect(self._save_later)
        model.live.modified.connect(self._save_later)
        model.animation.modified.connect(self._save_later)
        model.custom.modified.connect(self._save_later)
        model.jobs.job_finished.connect(self._save_results)
        model.jobs.job_discarded.connect(self._remove_results)
        model.jobs.result_discarded.connect(self._remove_image)
        model.jobs.result_flags_changed.connect(self._save_later)
        model.jobs.selection_changed.connect(self._save_later)
        self._track_regions(model.regions)
        self._track_control_layers(model.control)

    def _track_control(self, control: ControlLayer):
        self._save()
        control.modified.connect(self._save_later)

    def _track_control_layers(self, control_layers: ControlLayerList):
        control_layers.added.connect(self._track_control)
        control_layers.removed.connect(self._save_later)
        for control in control_layers.all:
            self._track_control(control)

    def _track_region(self, region: Region):
        region.modified.connect(self._save_later)

    def _track_regions(self, root_region: RootRegion):
        root_region.added.connect(self._track_region)
        root_region.removed.connect(self._save_later)
        root_region.modified.connect(self._save_later)
        for region in root_region:
            self._track_region(region)

    def _save_results(self, job: Job):
        if job.kind in [JobKind.diffusion, JobKind.animation] and len(job.results) > 0:
            slot = self._slot_index
            self._slot_index += 1
            self._image_task = eventloop.run(self._save_result_images(job, slot, self._image_task))

    async def _save_result_images(
        self, job: Job, slot: int, prev_task: asyncio.Future | None = None
    ):
        if prev_task is not None:
            await prev_task
        if settings.multi_threading:
            loop = asyncio.get_running_loop()
            image_data, image_offsets = await loop.run_in_executor(
                None, job.results.to_bytes, settings.history_format
            )
        else:
            image_data, image_offsets = job.results.to_bytes(settings.history_format)

        time = job.timestamp.isoformat()
        self._model.document.annotate(f"result{slot}.webp", image_data)
        self._history.append(
            _HistoryResult(job.id or "", slot, image_offsets, job.params, job.kind, job.flags, time)
        )
        self._memory_used[slot] = image_data.size()
        self._prune()
        self._save()

    def _remove_results(self, job: Job):
        index = next((i for i, h in enumerate(self._history) if h.id == job.id), None)
        if index is not None:
            item = self._history.pop(index)
            self._model.document.remove_annotation(f"result{item.slot}.webp")
            self._memory_used.pop(item.slot, None)
        self._save()

    def _remove_image(self, item: JobQueue.Item):
        if history := next((h for h in self._history if h.id == item.job), None):
            if job := self._model.jobs.find(item.job):
                image_data, history.offsets = job.results.to_bytes()
                self._model.document.annotate(f"result{history.slot}.webp", image_data)
                self._memory_used[history.slot] = image_data.size()
                self._save()

    def _save_later(self):
        self._last_change = time()
        if self._save_task is None or self._save_task.done():
            self._save_task = eventloop.run(self._delayed_save())

    async def _delayed_save(self):
        while time() - self._last_change < 1.0:
            await asyncio.sleep(1.0)
            self._save()

    @property
    def memory_used(self):
        return sum(self._memory_used.values())

    def _prune(self):
        limit = settings.history_storage * 1024 * 1024
        used = self.memory_used
        for item in list(self._history):
            if used <= limit:
                break
            if any(item.flags.values()):
                continue
            self._history.remove(item)
            slot = item.slot
            self._model.document.remove_annotation(f"result{slot}.webp")
            used -= self._memory_used.pop(slot, 0)


def _serialize(obj: QObject):
    def converter(obj):
        if isinstance(obj, Style):
            return obj.filename
        return obj

    return serialize(obj, converter)


def _deserialize(obj: QObject, data: dict[str, Any]):
    def converter(type, value):
        if type is Style:
            style = Styles.list().find(value)
            return style or Styles.list().default
        return value

    if "unblur_strength" in data and not isinstance(data["unblur_strength"], float):
        data["unblur_strength"] = 0.5

    return deserialize(obj, data, converter)


def _upgrade(state: dict[str, Any]):
    if state.get("version", 0) < 2:
        _upgrade_to_v2(state)


def _upgrade_to_v2(state: dict[str, Any]):
    """Version 1 stored a separate prompt and a separate set of regions for edit mode, and
    control layers were kept in the region they were linked to. The prompts are merged into the
    shared regions, which have an additional "positive_edit" prompt, and all control layers are
    collected in a single list where "region" is an index into [root, *regions].
    """
    if state.get("workspace") == 2:  # former live workspace, was removed
        state["workspace"] = 0  # map to generation workspace

    if "mask_source" not in state and state.pop("region_only", False):
        state["mask_source"] = MaskSource.region.value

    root: dict[str, Any] = state.get("root", {})
    edit: dict[str, Any] = state.pop("edit", {})
    root["positive_gen"] = root.pop("positive", root.get("positive_gen", ""))
    root["positive_edit"] = edit.get("positive", root.get("positive_edit", ""))
    root["negative"] = root.get("negative", "") or edit.get("negative", "")
    state["root"] = root

    regions: list[dict[str, Any]] = state.setdefault("regions", [])
    for region in regions:
        region["positive_gen"] = region.pop("positive", region.get("positive_gen", ""))

    # control layer region indices: [generate root, edit root, *regions, *edit regions]
    region_indices = [0, 0, *(1 + i for i in range(len(regions)))]
    for edit_region in state.pop("edit_regions", []):
        layer_ids = edit_region.get("layer_ids", "")
        region = next((r for r in regions if layer_ids and r.get("layer_ids") == layer_ids), None)
        if region is None:
            region = edit_region
            regions.append(region)
        elif controls := edit_region.get("control", []):
            region.setdefault("control", []).extend(controls)
        region["positive_edit"] = edit_region.pop("positive", "")
        region_indices.append(1 + next(i for i, r in enumerate(regions) if r is region))

    controls = []
    for index, region in enumerate(regions):
        for control in region.pop("control", []):
            controls.append({**control, "region": index + 1})
    existing_controls = state.get("control", [])
    for control in existing_controls:
        index = control.get("region", 0)  # version 1 without "region" are root controls
        control["region"] = region_indices[index] if 0 <= index < len(region_indices) else 0
    state["control"] = controls + existing_controls

    state["version"] = 2


def _serialize_custom(custom: CustomWorkspace):
    result = _serialize(custom)
    result["workflow_id"] = custom.workflow_id
    result["graph"] = custom.graph.root if custom.graph else None
    return result


def _deserialize_custom(custom: CustomWorkspace, data: dict[str, Any], document_name: str):
    _deserialize(custom, data)
    workflow_id = data.get("workflow_id", "")
    graph = data.get("graph", None)
    if workflow_id and graph:
        custom.set_graph(workflow_id, graph, document_name)
        if params := data.get("params"):  # old documents, replaced by workflow_params
            custom.workflow_params[workflow_id] = params


def _find_annotation(document, name: str):
    if result := document.find_annotation(name):
        return result
    without_ext = name.rsplit(".", 1)[0]
    if result := document.find_annotation(without_ext):
        return result
    return None


def _read_image_text(filename: str) -> dict[str, str]:
    """Text chunks of an image, keyed by keyword ('parameters', 'prompt', ...).

    PNGs are parsed directly: QImageReader collapses newlines in text chunks, which would
    flatten a multi-line prompt into a single paragraph. WebPs are parsed directly for the
    EXIF tags written by ComfyUI, which Qt doesn't expose. Other formats fall back to Qt.
    """
    if filename.lower().endswith(".png"):
        if text := Image.read_png_text(filename):
            return text
    elif filename.lower().endswith(".webp"):
        if text := Image.read_webp_text(filename):
            return text
    reader = QImageReader(filename)
    return {key: reader.text(key) for key in reader.textKeys()}


def import_prompt_from_file(model: DocumentModel):
    exts = (".png", ".jpg", ".jpeg", ".webp")
    filename = model.document.filename
    if model.regions.positive == "" and model.regions.negative == "" and filename.lower().endswith(exts):
        try:
            positive, negative = _extract_prompts(_read_image_text(filename))
            model.regions.positive = positive
            model.regions.negative = negative
        except Exception as e:
            log.warning(f"Failed to read PNG metadata from {filename}: {type(e).__name__} {e}")


def _extract_prompts(image_text: dict[str, str]) -> tuple[str, str]:
    """Positive and negative prompts found in the text metadata of an A1111 or ComfyUI image."""
    positive, negative = "", ""

    # A1111
    if text := image_text.get("parameters"):
        if "Negative prompt:" in text:
            positive, negative = text.split("Negative prompt:", 1)
            negative = negative.split("Steps:", 1)[0]

    # ComfyUI
    elif text := image_text.get("prompt"):
        prompt: dict[str, dict] = json.loads(text)
        for node in prompt.values():
            if node.get("class_type") in _comfy_sampler_types:
                inputs = node.get("inputs", {})
                if isinstance(inputs.get("guider"), list):
                    # SamplerCustomAdvanced: conditionings on the guider (CFGGuider, BasicGuider)
                    guider_inputs = prompt.get(inputs["guider"][0], {}).get("inputs", {})
                    inputs = {
                        "positive": guider_inputs.get("positive", guider_inputs.get("conditioning")),
                        "negative": guider_inputs.get("negative"),
                    }
                if isinstance(inputs.get("positive"), list):
                    positive = _find_text_prompt_custom(prompt, *inputs["positive"][:2])
                if isinstance(inputs.get("negative"), list):
                    negative = _find_text_prompt_custom(prompt, *inputs["negative"][:2])

        if not positive.strip():
            # try detection from clip text encode, ie. for regional workflows
            positive = ""
            for node in prompt.values():
                inputs = node.get("inputs", {})
                if node.get("class_type") == "CLIPTextEncode":
                    text_input = inputs.get("text")
                elif node.get("class_type") == "CLIPTextEncodeSDXL":
                    text_input = inputs.get("text_g")
                else:
                    continue
                if isinstance(text_input, list):  # only linked texts, literal ones are mostly negatives
                    positive += _find_text_prompt_custom(prompt, *text_input[:2], extended=True)

            if "\n" in positive:
                positive = "\n".join(dict.fromkeys(positive.split("\n")))

        # Append the LoRAs applied to the model, unless already in the prompt
        tagged = {match[1].lower() for match in pattern_lora.finditer(positive)}
        tags = [tag for name, tag in _find_lora_tags(prompt) if name.lower() not in tagged]
        if tags:
            positive = "\n".join([positive.strip(), *tags])

    # ComfyUI fallback (older workflows)
    elif text := image_text.get("workflow"):
        workflow: dict = json.loads(text)
        for node in workflow.get("nodes", []):
            if node.get("type") in _comfy_prompt_text_nodes:
                # ImpactWildcardProcessor: populated text in second position, CLIPTextEncode: text in first
                widgets_values = node.get("widgets_values", [])[:2]
                values = [v for v in widgets_values if isinstance(v, str) and v.strip()]
                if values:
                    positive = values[-1]
                    break

        if not positive:
            # Text typed in a string primitive linked to a prompt node
            linked = _linked_to_prompt_nodes(workflow)
            for node in workflow.get("nodes", []):
                values = node.get("widgets_values", [])
                if node.get("type") in _comfy_primitive_string_nodes and node.get("id") in linked:
                    if values and isinstance(values[0], str) and values[0].strip():
                        positive = values[0]
                        break

    return positive.strip(), negative.strip()


_comfy_sampler_types = ["KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"]
# Generated texts are not stored in the image, zeroed out conditionings have no text
_comfy_ignore_nodes = ["LLMPromptGenerator", "LLMSampler", "TextGenerate", "ConditioningZeroOut"]
_comfy_prompt_text_nodes = ["CLIPTextEncode", "ImpactWildcardProcessor"]
# Core string primitives, possibly linked to the text input of the prompt nodes
_comfy_primitive_string_nodes = ["PrimitiveStringMultiline", "PrimitiveString"]
_comfy_text_links = ["conditioning", "positive", "text", "string", "prompt"]  # Followed first by the fallback
_comfy_model_links = ["model", "guider"]  # Followed from a sampler up to the model loader


def _linked_to_prompt_nodes(workflow: dict) -> set:
    """Ids of the UI workflow nodes having an output linked to a prompt text node."""
    nodes = workflow.get("nodes", [])
    prompt_ids = {node.get("id") for node in nodes if node.get("type") in _comfy_prompt_text_nodes}
    linked = set()
    for link in workflow.get("links", []):
        # Links are [id, origin_id, origin_slot, target_id, target_slot, type] lists, or dicts
        if isinstance(link, list) and len(link) >= 4:
            origin, target = link[1], link[3]
        elif isinstance(link, dict):
            origin, target = link.get("origin_id"), link.get("target_id")
        else:
            continue
        if target in prompt_ids:
            linked.add(origin)
    return linked


def _find_lora_tags(prompt: dict[str, dict]) -> list[tuple[str, str]]:
    """LoRAs applied to the diffusion model, as (name, `<lora:name:strength>` tag) in application order.

    Follows the model chain from the samplers up to the loader, ignoring the unused branches.
    The name is normalized like the remote LoRA files: forward slashes, without extension.
    """
    found: list[tuple[str, Any]] = []
    visited = set()

    def follow(node_key: str):
        if node_key in visited or node_key not in prompt:
            return
        visited.add(node_key)
        inputs = prompt[node_key].get("inputs", {})

        node_loras = []
        if isinstance(inputs.get("lora_name"), str):  # LoraLoader, LoraLoaderModelOnly
            node_loras.append((inputs["lora_name"], inputs.get("strength_model")))
        for value in inputs.values():  # rgthree Power Lora Loader entries
            if isinstance(value, dict) and value.get("on") and isinstance(value.get("lora"), str):
                node_loras.append((value["lora"], value.get("strength")))
        found.extend(reversed(node_loras))  # Whole list reversed below, from the loader to the sampler

        for key in _comfy_model_links:
            if isinstance(inputs.get(key), list):
                follow(inputs[key][0])

    for node_key, node in prompt.items():
        if node.get("class_type") in _comfy_sampler_types:
            follow(node_key)

    tags: dict[str, str] = {}
    for file, strength in reversed(found):
        if file == "None":
            continue
        name = file.replace("\\", "/")
        name = name[: name.rfind(".")] if "." in name else name
        if name not in tags:
            linked = not isinstance(strength, (int, float)) or isinstance(strength, bool)
            tags[name] = f"<lora:{name}>" if linked else f"<lora:{name}:{strength:g}>"
    return list(tags.items())


def _find_text_prompt_custom(
    workflow: dict[str, dict], node_key: str, output: int = 0, extended=False
) -> str:
    """Follow the inputs of a ComfyUI prompt node until finding the text typed by the user.

    The output index selects the positive or negative text of nodes having both.
    """
    node = workflow.get(node_key)
    if not node:
        return ""

    class_type = node.get("class_type", "")
    inputs = node.get("inputs", {})

    def follow(link: list) -> str:  # Link to another node: [node_key, output_index]
        return _find_text_prompt_custom(workflow, link[0], *link[1:2], extended=extended)

    def resolve(value) -> str:
        if isinstance(value, list):
            return follow(value)
        return value if isinstance(value, str) else ""

    def combine() -> str:
        return "".join(follow(i) + "\n" for i in inputs.values() if isinstance(i, list))

    def resolve_bool(value) -> bool | None:
        if isinstance(value, list):  # Linked boolean, ie. PrimitiveBoolean
            value = workflow.get(value[0], {}).get("inputs", {}).get("value")
        return value if isinstance(value, bool) else None

    def branch(condition, if_true, if_false) -> str:
        """Follow the branch selected by the condition, or both when it can not be evaluated."""
        if (selected := resolve_bool(condition)) is not None:
            return resolve(if_true if selected else if_false)
        texts = (resolve(if_true), resolve(if_false))
        return "\n".join(dict.fromkeys(text for text in texts if text.strip()))

    if "CLIPTextEncode" in class_type:
        if text := inputs.get("text", "") or inputs.get("text_g", ""):
            return resolve(text)
    elif class_type == "ImpactWildcardProcessor":
        if text := inputs.get("populated_text", ""):
            return resolve(text)
    elif class_type == "Concat Text _O" or (class_type == "SeargePromptCombiner" and extended):
        return combine()
    elif class_type == "Text _O":
        return resolve(inputs.get("text", ""))
    elif class_type == "SDXLPromptStylerAdvanced":
        # Outputs: positive G, L and combined text (0-2), then negative G, L and combined (3-5)
        if output >= 3:
            return resolve(inputs.get("text_negative", ""))
        return resolve(inputs.get("text_positive_g") or inputs.get("text_positive_l", ""))
    elif class_type.startswith("SDXLPromptStyler"):
        return resolve(inputs.get("text_negative" if output == 1 else "text_positive", ""))
    elif class_type in _comfy_primitive_string_nodes:
        return resolve(inputs.get("value", ""))
    elif class_type == "ImpactConditionalBranch":
        return branch(inputs.get("cond"), inputs.get("tt_value", ""), inputs.get("ff_value", ""))
    elif "on_true" in inputs and "on_false" in inputs:  # ComfySwitchNode and similar switches
        return branch(inputs.get("switch", inputs.get("boolean")), inputs["on_true"], inputs["on_false"])
    elif class_type in _comfy_ignore_nodes:
        return ""

    # Fallback: follow a text or conditioning input, or else the first linked input
    for value in [inputs[key] for key in _comfy_text_links if key in inputs] + list(inputs.values()):
        if isinstance(value, list):
            return follow(value)
    return ""