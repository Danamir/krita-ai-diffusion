from __future__ import annotations

from typing import Any, cast

from krita import DoubleSliderSpinBox, Selection
from PyQt6.QtCore import (
    QByteArray,
    QMetaObject,
    QObject,
    QPoint,
    QRect,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUuid,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QRadioButton,
    QSizePolicy,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..backend.api import InpaintContext, InpaintParams
from ..image import Bounds, Extent, Image, Mask
from ..localization import translate as _
from ..model.model import DocumentModel, MaskSource
from ..model.properties import Binding
from ..model.root import root
from ..settings import settings
from ..text import pattern_lora
from ..util import client_logger as log
from ..util import is_one
from . import theme
from .settings_widgets import WarningIcon
from .widget import TextPromptWidget

_noise_preview: QPixmap | None = None


def _fixed_preview():
    global _noise_preview
    if _noise_preview is None:
        _noise_preview = QPixmap(str(theme.icon_path / "diffusion-noise.jpg"))
    return _noise_preview


class ContextPreview(QWidget):
    _background_top = QColor(theme.base).darker(120)
    _background_bottom = QColor(theme.base).lighter(120)

    def __init__(self, parent=None, interactive=True):
        super().__init__(parent)
        self._interactive = interactive
        self._hovered = False
        self._pixmap = QPixmap()
        self._aspect = 1.0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus if interactive else Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        return QSize(180, 120)

    def set_preview(self, pixmap: QPixmap, aspect: float):
        self._pixmap = pixmap
        self._aspect = aspect
        self.update()

    def paintEvent(self, a0: QPaintEvent | None):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0, self._background_top)
        gradient.setColorAt(1, self._background_bottom)
        painter.fillRect(self.rect(), gradient)

        target = _fit_aspect(self.rect(), self._aspect)
        painter.fillRect(target, Qt.GlobalColor.black)
        if not self._pixmap.isNull():
            painter.drawPixmap(target, self._pixmap, self._pixmap.rect())

        if self._interactive and self._hovered:
            painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
            outer = self.rect().adjusted(12, 12, -12, -12)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(Qt.GlobalColor.white, 1))
            painter.drawRect(outer)
            painter.setPen(QPen(Qt.GlobalColor.white, 1, Qt.PenStyle.DashLine))
            painter.drawRect(outer.adjusted(12, 12, -12, -12))

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, a0):
        self._hovered = False
        self.update()
        super().leaveEvent(a0)


class ContextPopup(QFrame):
    def __init__(self, owner: ContextWidget):
        super().__init__(None, Qt.WindowType.Popup)
        self.owner = owner
        self._syncing = False
        self.setFrameShape(QFrame.Shape.StyledPanel)

        self.context_combo = QComboBox(self)
        self.context_combo.setMinimumContentsLength(18)
        self.context_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.context_combo.currentIndexChanged.connect(owner._set_context)

        self.padding = _slider(_("Pad"), 0, 25, "%", settings.selection_padding, self)
        self.feather = _slider(_("Feather"), 0, 25, "%", settings.selection_feather, self)
        self.blend = _slider(_("Blend"), 0, 100, " px", settings.selection_blend, self)
        self.padding.widget().valueChanged.connect(
            lambda value: self._set_setting("selection_padding", value)
        )
        self.feather.widget().valueChanged.connect(
            lambda value: self._set_setting("selection_feather", value)
        )
        self.blend.widget().valueChanged.connect(
            lambda value: self._set_setting("selection_blend", value)
        )

        self.target_group = QButtonGroup(self)
        target_layout = QHBoxLayout()
        target_layout.setContentsMargins(0, 0, 0, 0)
        for text, source in (
            (_("Canvas"), MaskSource.none),
            (_("Selection"), MaskSource.selection),
            (_("Region"), MaskSource.region),
        ):
            button = QRadioButton(text, self)
            self.target_group.addButton(button, source.value)
            target_layout.addWidget(button)
        self.target_group.idClicked.connect(owner._set_mask_source)

        self.analyze_button = QToolButton(self)
        self.analyze_button.setIcon(theme.icon("image-analyze"))
        self.analyze_button.setText(_("Analyze Image"))
        self.analyze_button.setToolTip(
            _("Describe the canvas or selection, replacing the selected prompt text")
            + "\n"
            + _("or copying the description to the clipboard")
        )
        self.analyze_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.analyze_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.analyze_button.setMenu(self._create_analyze_menu())
        self.analyze_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.analyze_warning = WarningIcon(self)
        analyze_layout = QHBoxLayout()
        analyze_layout.setContentsMargins(0, 0, 0, 0)
        analyze_layout.addWidget(self.analyze_button, 1)
        analyze_layout.addWidget(self.analyze_warning)
        self.analyze_line = theme.horizontal_line(self)

        controls_widget = QWidget(self)
        controls_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        controls = QVBoxLayout(controls_widget)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addLayout(analyze_layout)
        controls.addWidget(self.analyze_line)
        controls.addWidget(QLabel(_("Context"), self))
        controls.addWidget(self.context_combo)
        controls.addWidget(self.padding.widget())
        controls.addWidget(theme.horizontal_line(self))
        controls.addWidget(QLabel(_("Target"), self))
        controls.addLayout(target_layout)
        controls.addWidget(self.feather.widget())
        controls.addWidget(self.blend.widget())

        self.preview = ContextPreview(self, interactive=False)
        self.info_label = QLabel(self.preview)
        self.info_label.setText(
            _(
                "Canvas content is ignored.\n\n"
                "Lower the strength, create a selection,"
                "or switch to Edit mode to modify existing content."
            )
        )
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet(
            "background-color: rgba(0, 0, 0, 160); color: white; border-radius: 4px; padding: 8px;"
        )
        self.info_label.setVisible(False)
        preview_layout = QVBoxLayout(self.preview)
        preview_layout.setContentsMargins(12, 12, 12, 12)
        preview_layout.addStretch()
        preview_layout.addWidget(self.info_label, alignment=Qt.AlignmentFlag.AlignHCenter)
        preview_layout.addStretch()
        topleft = Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        layout = QHBoxLayout(self)
        layout.addWidget(controls_widget, alignment=topleft)
        layout.addWidget(self.preview, alignment=topleft)
        self.setLayout(layout)

    def _set_setting(self, name: str, value: float):
        if not self._syncing:
            self.owner._set_setting(name, value)

    def _create_analyze_menu(self):
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        for text, instruction in _analyze_instructions:
            action = QAction(text, menu)
            action.setToolTip(instruction or _("Instruction from Settings > Diffusion"))
            action.triggered.connect(lambda _checked, i=instruction: self._analyze(i))
            menu.addAction(action)
        return menu

    def _analyze(self, instruction: str | None):
        self.hide()
        self.owner.analyze_image(instruction)

    def _sync_analyze(self):
        encoder = self.owner.model.analyze_image_encoder
        for widget in (self.analyze_button, self.analyze_line):
            widget.setVisible(encoder is not None)
        if encoder is not None and encoder.is_extra:
            name = encoder.file.replace("\\", "/").rsplit("/", 1)[-1]
            self.analyze_warning.show_message(
                _("The text encoder of this model can't describe images.")
                + "\n"
                + _("Another model is loaded in VRAM to analyze the image:")
                + f"\n{name}"
            )
        else:
            self.analyze_warning.hide()

    def sync(self):
        owner = self.owner
        self._sync_analyze()
        owner._update_context_layers(self.context_combo)
        context = owner.model.inpaint.context
        data = (
            owner.model.inpaint.context_layer_id
            if context is InpaintContext.layer_bounds
            else context
        )
        index = self.context_combo.findData(data)
        if index >= 0:
            self.context_combo.setCurrentIndex(index)
        self._syncing = True
        try:
            self.padding.widget().setValue(settings.selection_padding)
            self.feather.widget().setValue(settings.selection_feather)
            self.blend.widget().setValue(settings.selection_blend)
        finally:
            self._syncing = False
        if button := self.target_group.button(owner.model.mask_source.value):
            button.setChecked(True)
        self.padding.widget().setEnabled(
            owner._has_mask and context is not InpaintContext.entire_image
        )
        self.context_combo.setEnabled(owner._has_mask)
        has_selection = owner.model.document.selection_bounds is not None
        enabled = owner.model.mask_source is not MaskSource.none
        enabled = enabled and not (
            owner.model.mask_source is MaskSource.selection and not has_selection
        )
        self.feather.widget().setEnabled(enabled)
        self.blend.widget().setEnabled(enabled)
        self.info_label.setVisible(owner._ignores_canvas)
        self.preview.set_preview(owner._pixmap, owner._aspect)

    def resize_preview(self):
        layout = self.layout()
        assert layout is not None
        controls_item = layout.itemAt(0)
        assert controls_item is not None
        controls_height = controls_item.sizeHint().height()
        max_height = max(320, controls_height)
        aspect = self.owner._aspect
        width = min(320, round(max_height * aspect))
        height = min(max_height, round(width / max(aspect, 0.001)))
        self.preview.setFixedSize(width, height)


class _ResizeSignals(QObject):
    finished = pyqtSignal(int, object, object)
    failed = pyqtSignal(int, object)


class _ResizeJob(QRunnable):
    def __init__(
        self,
        request: int,
        image_data: QByteArray,
        image_extent: Extent,
        mask: Mask | None,
        maximum: QSize,
    ):
        super().__init__()
        self.setAutoDelete(False)
        self.request = request
        self.image_data = image_data
        self.image_extent = image_extent
        self.mask = mask
        self.maximum = maximum
        self.signals = _ResizeSignals()

    def run(self):
        try:
            preview, original_mask = _resize_preview_bytes(
                self.image_data,
                self.image_extent,
                self.mask,
                self.maximum,
            )
            self.image_data = QByteArray()
            self.mask = None
            self.signals.finished.emit(self.request, preview, original_mask)
        except Exception as error:
            self.image_data = QByteArray()
            self.mask = None
            self.signals.failed.emit(self.request, error)


class ContextWidget(ContextPreview):
    def __init__(self, parent=None):
        super().__init__(parent, interactive=True)
        self._model = root.active_model
        self._connections: list[QMetaObject.Connection | Binding] = []
        self._popup: ContextPopup | None = None
        self._resize_pool = QThreadPool(self)
        self._resize_pool.setMaxThreadCount(1)
        self._resize_request = 0
        self._resize_running: tuple[_ResizeJob, tuple] | None = None
        self._refresh_pending = False
        self._ignores_canvas = False
        self._has_mask = False
        # Prompt selection when the context widget got focus, and for the running analysis
        self._prompt_selection: tuple[QTextCursor, str] | None = None
        self._analyze_target: tuple[QTextCursor, str] | None = None
        if app := cast(QApplication | None, QApplication.instance()):
            app.focusChanged.connect(self._focus_changed)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh)
        self._selection_timer = QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setInterval(400)
        self._selection_timer.timeout.connect(self._selection_changed)
        self.setToolTip(_("Preview and tune the image context used for generation"))
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        settings.changed.connect(self._settings_changed)
        self.model = self._model
        self.refresh()

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model: DocumentModel):
        if self._connections:
            Binding.disconnect_all(self._connections)
        self._model = model
        self._connections = [
            model.mask_source_changed.connect(self._sub_setting_changed),
            model.strength_changed.connect(self._sub_setting_changed),
            model.edit_mode_changed.connect(self._sub_setting_changed),
            model.inpaint.context_changed.connect(self._sub_setting_changed),
            model.inpaint.context_layer_id_changed.connect(self._sub_setting_changed),
            model.layers.changed.connect(self._layers_changed),
            model.document.selection_bounds_changed.connect(self._selection_update_requested),
            model.regions.active_changed.connect(self._target_changed),
            model.regions.active_layer_changed.connect(self._target_changed),
            model.image_analyzed.connect(self._apply_image_description),
        ]
        self.refresh()

    def showEvent(self, a0):
        super().showEvent(a0)
        if self._refresh_pending or self._pixmap.isNull():
            self.refresh()

    def resizeEvent(self, a0):
        width = round(self.height() * 1.5)
        if self.width() != width:
            self.setFixedWidth(width)
        super().resizeEvent(a0)

    def enterEvent(self, event):
        self.refresh()
        super().enterEvent(event)

    def focusInEvent(self, a0):
        self.refresh()
        super().focusInEvent(a0)

    def mouseReleaseEvent(self, a0: QMouseEvent | None):
        if a0 and a0.button() is Qt.MouseButton.LeftButton:
            self.show_popup()
        super().mouseReleaseEvent(a0)

    def refresh(self):
        self._selection_timer.stop()
        self._refresh_timer.stop()
        if not self.isVisible() or self._resize_running is not None:
            self._refresh_pending = True
            return

        self._refresh_pending = False
        self._resize_request += 1
        request = self._resize_request
        try:
            bounds, mask, params = self.model.get_generation_context()
            self._has_mask = mask is not None
            self._ignores_canvas = (
                mask is None and not self.model.is_editing and is_one(self.model.strength)
            )
            if self._ignores_canvas:
                pixmap = _fixed_preview()
                self._aspect = pixmap.width() / max(1, pixmap.height())
                self._pixmap = pixmap
                self.update()
                self._update_popup()
                return
            if mask:
                mask.bounds = mask.bounds.relative_to(bounds)
            image_data, _ = self.model.get_current_image_bytes(bounds)
            self._aspect = bounds.width / max(1, bounds.height)
            job = _ResizeJob(
                request,
                image_data,
                bounds.extent,
                mask,
                QSize(320, 320),
            )
            job.signals.finished.connect(self._resize_finished)
            job.signals.failed.connect(self._resize_failed)
            context = (bounds.extent, params)
            self._resize_running = (job, context)
            self._resize_pool.start(job)
        except Exception as error:
            log.warning("Failed to update context preview: %r", error, exc_info=True)
            self._ignores_canvas = False
            self._has_mask = False
            self._pixmap = QPixmap()
            extent = self.model.document.extent
            self._aspect = extent.width / max(1, extent.height)
            self.update()

    def _resize_finished(self, request: int, preview: QImage, original_mask: QImage | None):
        context = self._complete_resize(request)
        if request != self._resize_request or context is None:
            return
        source_extent, params = context
        self._pixmap = _compose_preview(preview, original_mask, source_extent, params)
        self.update()
        self._update_popup()
        self._schedule_pending_refresh()

    def _update_popup(self):
        if self._popup and self._popup.isVisible():
            self._popup.sync()
            self._popup.resize_preview()

    def _resize_failed(self, request: int, error: Exception):
        context = self._complete_resize(request)
        if context is not None:
            log.warning(
                "Failed to resize context preview: %r",
                error,
                exc_info=(type(error), error, error.__traceback__),
            )
            self._schedule_pending_refresh()

    def _complete_resize(self, request: int):
        if self._resize_running is None or self._resize_running[0].request != request:
            return None
        _, context = self._resize_running
        self._resize_running = None
        return context

    def _schedule_pending_refresh(self):
        if self._refresh_pending and self.isVisible():
            self._refresh_pending = False
            self._refresh_timer.start(0)

    def show_popup(self):
        if self._popup is None:
            self._popup = ContextPopup(self)
        self._popup.sync()
        self._popup.resize_preview()
        self._popup.adjustSize()
        pos = self.mapToGlobal(QPoint(0, self.height()))
        screen_object = self.screen()
        assert screen_object is not None
        screen = screen_object.availableGeometry()
        if pos.y() + self._popup.height() > screen.bottom():
            pos.setY(self.mapToGlobal(QPoint(0, 0)).y() - self._popup.height())
        pos.setX(min(pos.x(), screen.right() - self._popup.width()))
        self._popup.move(pos)
        self._popup.show()

    def _focus_changed(self, old: QWidget | None, new: QWidget | None):
        if new is self:  # the prompt keeps its selection, remember it to replace it later
            self._prompt_selection = None
            if isinstance(old, TextPromptWidget) and old.textCursor().hasSelection():
                cursor = old.textCursor()
                self._prompt_selection = (cursor, cursor.selectedText())

    def analyze_image(self, instruction: str | None):
        self._analyze_target = self._prompt_selection
        self.model.analyze_image(instruction)

    def _apply_image_description(self, text: str):
        pos = self.mapToGlobal(self.rect().bottomLeft())
        target, self._analyze_target = self._analyze_target, None
        if target:
            # The cursor follows edits made meanwhile, only replace if the selection is unchanged
            cursor, selected = target
            if not cursor.isNull() and cursor.selectedText() == selected:
                loras = [m.group(0) for m in pattern_lora.finditer(selected)]
                cursor.insertText(" ".join([text, *loras]))
                QToolTip.showText(pos, _("Image description inserted in prompt"), self)
                return
        if clipboard := QGuiApplication.clipboard():
            clipboard.setText(text)
            QToolTip.showText(pos, _("Image description copied to clipboard"), self)

    def _set_context(self):
        if self._popup is None:
            return
        data = self._popup.context_combo.currentData()
        if isinstance(data, QUuid):
            self.model.inpaint.context = InpaintContext.layer_bounds
            self.model.inpaint.context_layer_id = data
        elif isinstance(data, InpaintContext):
            self.model.inpaint.context = data

    def _set_mask_source(self, value: int):
        self.model.mask_source = MaskSource(value)

    def _set_setting(self, name: str, value: float):
        setattr(settings, name, round(value))

    def _settings_changed(self, name: str, value: object):
        if name in {"selection_padding", "selection_feather", "selection_blend"}:
            self.refresh()

    def _sub_setting_changed(self, value=None):
        self.refresh()

    def _target_changed(self, value=None):
        if self._popup:
            self._popup.sync()
        self.refresh()

    def _selection_update_requested(self):
        if self._popup:
            self._popup.sync()
        self._selection_timer.start()

    def _selection_changed(self):
        self.refresh()

    def _layers_changed(self):
        if self._popup:
            self._update_context_layers(self._popup.context_combo)

    def _update_context_layers(self, combo: QComboBox):
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(theme.icon("context-automatic"), _("Automatic"), InpaintContext.automatic)
        combo.addItem(theme.icon("context-mask"), _("Selection"), InpaintContext.mask_bounds)
        combo.addItem(theme.icon("context-image"), _("Entire Canvas"), InpaintContext.entire_image)
        for layer in self.model.layers.masks:
            combo.addItem(theme.icon("context-layer"), layer.name, layer.id)
        index = combo.findData(current)
        if index >= 0:
            combo.setCurrentIndex(index)
        combo.blockSignals(False)


def _slider(label: str, minimum: int, maximum: int, suffix: str, value: int, parent):
    slider = DoubleSliderSpinBox()
    slider.setRange(minimum, maximum, 0)
    spin = slider.widget()
    spin.setPrefix(label + ": ")
    spin.setSuffix(suffix)
    spin.setValue(value)
    return slider


def _fit_aspect(rect: QRect, aspect: float):
    width = rect.width()
    height = round(width / max(aspect, 0.001))
    if height > rect.height():
        height = rect.height()
        width = round(height * aspect)
    result = QRect(0, 0, width, height)
    result.moveCenter(rect.center())
    return result


def _resize_preview_bytes(
    image_data: QByteArray, image_extent: Extent, mask: Mask | None, maximum: QSize
):
    source = QImage(
        cast(bytes, memoryview(cast(Any, image_data))),
        image_extent.width,
        image_extent.height,
        image_extent.width * 4,
        QImage.Format.Format_ARGB32,
    )
    extent = image_extent.scale_keep_aspect(Extent(maximum.width(), maximum.height()))
    preview = source.scaled(
        extent.width,
        extent.height,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )

    original_mask = None
    if mask:
        mask_source = mask.image
        scale_x = extent.width / image_extent.width
        scale_y = extent.height / image_extent.height
        target = Bounds.scale(mask.bounds, (scale_x, scale_y))
        scaled_mask = mask_source.scaled(
            target.width,
            target.height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        original_mask = QImage(extent.width, extent.height, QImage.Format.Format_Grayscale8)
        original_mask.fill(0)
        painter = QPainter(original_mask)
        painter.drawImage(target.x, target.y, scaled_mask)
        painter.end()
    return preview, original_mask


def _compose_preview(
    preview: QImage,
    mask: QImage | None,
    source_extent: Extent,
    params: InpaintParams | None,
):
    if mask is None:
        return QPixmap.fromImage(preview)

    original_mask = Image(mask)
    transition_mask = _transition_mask(original_mask, source_extent, params)
    painter = QPainter(preview)
    darkened = _masked_color(original_mask, QColor(0, 0, 0, 170), invert=True)
    painter.drawImage(0, 0, darkened)
    if transition_mask is not None:
        col = _masked_color(transition_mask, QColor(255, 210, 32, 105))
        painter.drawImage(0, 0, col)
    painter.end()
    return QPixmap.fromImage(preview)


def _transition_mask(original: Image, source_extent: Extent, params: InpaintParams | None):
    if params is None:
        return None
    scale = original.width / max(1, source_extent.width)
    grow = round(max(0, params.feather - params.blend // 2) * scale)
    feather = round(params.blend * scale)
    if grow == 0 and feather == 0:
        return None

    selection = Selection()
    if not hasattr(selection, "grow") or not hasattr(selection, "feather"):
        return None
    selection.setPixelData(original.to_packed_bytes(), 0, 0, original.width, original.height)
    if grow > 0:
        selection.grow(grow, grow)
    if feather > 0:
        selection.feather(feather)
    processed = Image.from_packed_bytes(
        selection.pixelData(0, 0, original.width, original.height),
        original.extent,
        channels=1,
    )
    return Image.mask_subtract(processed, original)


def _masked_color(mask: Image, color: QColor, invert=False):
    overlay = QImage(mask.width, mask.height, QImage.Format.Format_ARGB32_Premultiplied)
    overlay.fill(color)
    alpha = mask._qimage.copy()
    alpha.reinterpretAsFormat(QImage.Format.Format_Alpha8)
    painter = QPainter(overlay)
    mode = QPainter.CompositionMode.CompositionMode_DestinationIn
    if invert:
        mode = QPainter.CompositionMode.CompositionMode_DestinationOut
    painter.setCompositionMode(mode)
    painter.drawImage(0, 0, alpha)
    painter.end()
    return overlay


# (menu text, instruction) - None uses the instruction from settings
_analyze_instructions: list[tuple[str, str | None]] = [
    (
        _("Short caption"),
        "In a few words, say what the main subject of this image is, as a short caption for a text-to-image prompt, for example 'a woman in a red coat holding an umbrella'. Mention only the subject itself, not the style, lighting, background or scene. Output only the caption, without a period.",
    ),
    (
        _("Medium caption"),
        "In one sentence, describe the main subject of this image as a caption for a text-to-image prompt, with its key visible details such as clothing, colors, pose and action, for example 'a young woman with short black hair in a long red coat and black boots, holding an open umbrella and walking forward'. Mention only the subject itself, not the art style, lighting, background or scene. Output only the caption, without a period.",
    ),
    (_("Description"), None),
    (
        _("Factual description"),
        "Write a detailed text-to-image prompt that would recreate this image as faithfully as possible. Start with the medium and art style, then describe the main subjects (gender and age when apparent, physical appearance, clothing, pose, action and position in the frame), secondary elements, the environment, the composition and camera angle, the lighting and the dominant colors. Use factual visual language: no mood, atmosphere, emotions, story or subjective adjectives such as 'beautiful' or 'cozy'. Quote any visible text verbatim. Write natural sentences in a single paragraph, without labels or headings, and output only the prompt.",
    ),
]
