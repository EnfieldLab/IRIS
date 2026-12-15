import napari
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtGui import QColor, QPainter
from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget


class CanvasScaleBarOverlay(QWidget):
    """A QuPath-style thick scale bar overlay for the Napari canvas."""

    def __init__(self, viewer: napari.Viewer, *, calibrated: bool = True):
        qt_viewer = getattr(viewer.window, '_qt_viewer', None)
        canvas_native = getattr(qt_viewer.canvas, 'native', None) if qt_viewer and hasattr(qt_viewer, 'canvas') else None
        super().__init__(canvas_native)

        self.viewer = viewer
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(6, 4, 6, 4)
        self.layout.setSpacing(2)
        self.layout.setAlignment(Qt.AlignBottom | Qt.AlignLeft)
        self.setLayout(self.layout)

        self._scale_val = 1.0
        self._calibrated: bool = bool(calibrated)
        self._unit = "µm" if self._calibrated else "px"

        # Text label (e.g. "100 µm" or "100 px")
        self.lbl_text = QLabel(f"100 {self._unit}")
        self.lbl_text.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.lbl_text)

        # Thick bar
        self.lbl_bar = QLabel()
        self.lbl_bar.setStyleSheet("background-color: white; border: 1px solid black;")
        self.layout.addWidget(self.lbl_bar)

        self._position = "bottom_left"
        self._font_size = 26
        self._thickness = 10
        self._bg_opacity = 0.0
        self._show_text = True
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.setInterval(30)
        self._zoom_timer.timeout.connect(self._update_scale_bar)
        self._update_style()

        # Hook into viewer zoom changes (coalesced at 30 ms for smooth interaction)
        camera = getattr(self.viewer.scene, 'camera', None) if hasattr(self.viewer, 'scene') else getattr(self.viewer, 'camera', None)
        if camera and hasattr(camera, 'events') and hasattr(camera.events, 'zoom'):
            camera.events.zoom.connect(self._on_camera_zoom)
        elif hasattr(self.viewer, 'camera') and hasattr(self.viewer.camera.events, 'zoom'):
            self.viewer.camera.events.zoom.connect(self._on_camera_zoom)

        # We need to position it manually on resize events of the parent
        if self.parent():
            self.parent().installEventFilter(self)

        self.show() # Always shown
        self._update_scale_bar()

    def _update_style(self):
        self.lbl_text.setStyleSheet(f"color: white; font-weight: bold; font-size: {self._font_size}px; background: transparent;")
        self.lbl_bar.setFixedHeight(self._thickness)
        self.adjustSize()
        self._reposition()

    def paintEvent(self, event):
        if self._bg_opacity > 0.0:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            alpha = int(self._bg_opacity * 255)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(self.rect(), 4, 4)
        super().paintEvent(event)

    def set_opacity(self, opacity: float):
        """Set the background opacity of the scale bar box (0.0 to 1.0)."""
        self._bg_opacity = max(0.0, min(1.0, float(opacity)))
        self.update()

    def set_font_size(self, size: int):
        self._font_size = size
        self._update_style()

    def set_thickness(self, thickness: int):
        self._thickness = thickness
        self._update_style()

    def set_position(self, pos: str):
        self._position = pos
        self._reposition()

    def set_show_text(self, show: bool) -> None:
        """Toggle visibility of the numeric scale bar text label."""
        self._show_text = bool(show)
        self.lbl_text.setVisible(self._show_text)
        self.adjustSize()
        self._reposition()

    def _on_camera_zoom(self, *_args) -> None:
        """Coalesce rapid camera zoom bursts via a 30 ms single-shot timer."""
        try:
            self._zoom_timer.start(30)
        except RuntimeError:
            pass

    def flush_pending_update(self) -> None:
        """Synchronously flush any queued scalebar zoom recalculation."""
        if getattr(self, "_zoom_timer", None) is not None and self._zoom_timer.isActive():
            self._zoom_timer.stop()
        self._update_scale_bar()

    def set_calibrated(self, calibrated: bool) -> None:
        """Set whether physical unit calibration (um) or pixel units are active."""
        self._calibrated = bool(calibrated)
        self._unit = "µm" if self._calibrated else "px"
        if getattr(self, "_zoom_timer", None) is not None and self._zoom_timer.isActive():
            self._zoom_timer.stop()
        self._update_scale_bar()

    def set_physical_scale(
        self,
        scale_val: float,
        calibrated: bool | None = None,
    ) -> None:
        """Called when the user changes physical scale in the UI."""
        if calibrated is not None:
            self._calibrated = bool(calibrated)
        self._scale_val = float(scale_val)
        self._unit = "µm" if self._calibrated else "px"
        if getattr(self, "_zoom_timer", None) is not None and self._zoom_timer.isActive():
            self._zoom_timer.stop()
        self._update_scale_bar()

    def eventFilter(self, obj, event):
        if obj == self.parent() and event.type() in (QEvent.Resize, QEvent.Move):
            self._reposition()
        return super().eventFilter(obj, event)

    def _reposition(self):
        if not self.parent(): return

        pw = self.parent().width()
        ph = self.parent().height()

        margin = 30
        if self._position == "bottom_right":
            self.move(pw - self.width() - margin, ph - self.height() - margin)
        elif self._position == "bottom_left":
            self.move(margin, ph - self.height() - margin)
        elif self._position == "top_right":
            self.move(pw - self.width() - margin, margin)
        elif self._position == "top_left":
            self.move(margin, margin)

        self.raise_()

    def _update_scale_bar(self, *args):
        if self.isHidden():
            return

        camera = getattr(self.viewer.scene, 'camera', None) if hasattr(self.viewer, 'scene') else getattr(self.viewer, 'camera', None)
        zoom = getattr(camera, 'zoom', 1.0)
        if zoom <= 0: return

        # Determine target length in pixels (e.g., around 150 pixels on screen)
        target_px = 150

        # In Napari, camera zoom maps screen pixels to world units.
        # When calibrated, world units are already µm; when uncalibrated,
        # 1 image pixel maps to `world_per_px` world units.
        import math

        if self._calibrated:
            target_units = target_px / zoom
            unit_to_world = 1.0
        else:
            world_per_px = self._scale_val if self._scale_val > 0 else 1.0
            target_units = (target_px / zoom) / world_per_px
            unit_to_world = world_per_px

        if target_units <= 0:
            return

        # Find the nearest "nice" number (1, 2, 5, 10, 20, 50, 100...)
        magnitude = 10 ** math.floor(math.log10(target_units))
        residual = target_units / magnitude

        if residual < 2:
            nice_val = 1 * magnitude
        elif residual < 5:
            nice_val = 2 * magnitude
        elif residual < 10:
            nice_val = 5 * magnitude
        else:
            nice_val = 10 * magnitude

        # Calculate actual screen pixels for the nice value
        actual_px = nice_val * unit_to_world * zoom

        self.lbl_bar.setFixedWidth(int(actual_px))

        # Format text
        if isinstance(nice_val, int) or nice_val.is_integer() or nice_val >= 1:
            val_str = f"{int(nice_val)}"
        else:
            val_str = f"{nice_val:.2g}"

        label_unit = self._unit if self._calibrated else "px"
        self.lbl_text.setText(f"{val_str} {label_unit}")
        self.lbl_text.setVisible(self._show_text)

        self.adjustSize()
        self._reposition()
