"""Borderless centered IRIS eye animation overlay displayed over an empty canvas."""
from __future__ import annotations

import importlib.resources
from pathlib import Path
from typing import Optional

from qtpy.QtCore import QEvent, QObject, QSize, Qt
from qtpy.QtGui import QColor, QImageReader, QMovie, QPainter, QPen, QRadialGradient
from qtpy.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget


def resolve_iris_welcome_gif_path() -> Optional[Path]:
    """Locate ``iris_blink.gif`` safely across source checkouts and wheel installs."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "image" / "iris_blink.gif",
        here.parents[2] / "image" / "iris_blink.gif",
        here.parents[1] / "image" / "iris_blink.gif",
    ]
    for pkg_name in ("iris_viewer", "iris_common"):
        for rel in ("image/iris_blink.gif", "../image/iris_blink.gif"):
            try:
                res = importlib.resources.files(pkg_name).joinpath(rel)
                with importlib.resources.as_file(res) as resolved:
                    p = Path(resolved)
                    if p.is_file():
                        return p
            except Exception:
                pass
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class _PaintedEyeEmblem(QWidget):
    """Crisp vector fallback IRIS emblem rendered when ``iris_blink.gif`` is absent."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFixedSize(180, 120)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        scale = min(w / 132.0, h / 88.0)
        cx = w / 2.0
        cy = h / 2.0

        glow = QRadialGradient(cx, cy, 46.0 * scale)
        glow.setColorAt(0.0, QColor(56, 189, 248, 80))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(
            int(round(cx - 46.0 * scale)),
            int(round(cy - 34.0 * scale)),
            int(round(92.0 * scale)),
            int(round(68.0 * scale)),
        )

        painter.setPen(QPen(QColor("#38BDF8"), max(1.5, 2.0 * scale)))
        painter.setBrush(QColor("#0F172A"))
        painter.drawEllipse(
            int(round(cx - 38.0 * scale)),
            int(round(cy - 22.0 * scale)),
            int(round(76.0 * scale)),
            int(round(44.0 * scale)),
        )

        iris_grad = QRadialGradient(cx, cy, 17.0 * scale)
        iris_grad.setColorAt(0.0, QColor("#0EA5E9"))
        iris_grad.setColorAt(0.65, QColor("#1D4ED8"))
        iris_grad.setColorAt(1.0, QColor("#1E3A8A"))
        painter.setPen(QPen(QColor("#7DD3FC"), max(1.0, 1.2 * scale)))
        painter.setBrush(iris_grad)
        painter.drawEllipse(
            int(round(cx - 17.0 * scale)),
            int(round(cy - 17.0 * scale)),
            int(round(34.0 * scale)),
            int(round(34.0 * scale)),
        )

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#020617"))
        painter.drawEllipse(
            int(round(cx - 7.0 * scale)),
            int(round(cy - 7.0 * scale)),
            int(round(14.0 * scale)),
            int(round(14.0 * scale)),
        )

        painter.setBrush(QColor(255, 255, 255, 210))
        painter.drawEllipse(
            int(round(cx - 5.0 * scale)),
            int(round(cy - 6.0 * scale)),
            max(2, int(round(4.0 * scale))),
            max(2, int(round(4.0 * scale))),
        )


class IrisCanvasLogoOverlay(QWidget):
    """Pure borderless centered IRIS eye animation shown while the canvas has zero layers."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        target_canvas: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._target_canvas = target_canvas
        self.setObjectName("IrisCanvasLogoOverlay")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(0, 0)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            "QWidget#IrisCanvasLogoOverlay { background-color: #000000; border: none; }"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.lbl_logo = QLabel(self)
        self.lbl_logo.setObjectName("IrisCanvasLogo")
        self.lbl_logo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.lbl_logo.setMinimumSize(0, 0)
        self.lbl_logo.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.lbl_logo.setStyleSheet(
            "QLabel#IrisCanvasLogo { background-color: transparent; border: none; }"
        )
        self.lbl_logo.setAlignment(Qt.AlignCenter)

        self._movie = QMovie(self)
        self._orig_size = QSize(1800, 1195)
        self._emblem: Optional[_PaintedEyeEmblem] = None

        if target_canvas is not None and target_canvas is not parent:
            target_canvas.installEventFilter(self)
            self.sync_geometry_to_canvas()
        elif parent is not None:
            parent.installEventFilter(self)
            self.sync_geometry_to_canvas()

        gif_path = resolve_iris_welcome_gif_path()
        if gif_path is not None:
            movie = QMovie(str(gif_path))
            movie.setParent(self)
            if movie.isValid():
                orig_size = QImageReader(str(gif_path)).size()
                if orig_size.isEmpty():
                    movie.jumpToFrame(0)
                    orig_size = movie.currentImage().size()
                if orig_size.isEmpty():
                    orig_size = movie.frameRect().size()
                if not orig_size.isEmpty():
                    self._orig_size = orig_size
                self._movie = movie
                self.lbl_logo.setMovie(movie)
                outer.addWidget(self.lbl_logo)
                self._apply_scaled_logo_size()
                movie.start()
            else:
                self.lbl_logo.hide()
                self._emblem = _PaintedEyeEmblem(self)
                outer.addWidget(self._emblem, alignment=Qt.AlignCenter)
                self._apply_scaled_logo_size()
        else:
            self.lbl_logo.hide()
            self._emblem = _PaintedEyeEmblem(self)
            outer.addWidget(self._emblem, alignment=Qt.AlignCenter)
            self._apply_scaled_logo_size()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, 0)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(240, 160)

    def _apply_scaled_logo_size(self) -> None:
        """Rescale ``QMovie`` proportionally so both horizontal ends fit with clean padding."""
        tc = self._target_canvas
        if tc is not None and int(tc.width()) > 1 and int(tc.height()) > 1:
            w = int(tc.width())
            h = int(tc.height())
        else:
            w = int(self.width())
            h = int(self.height())
            if w <= 1 or h <= 1:
                ref = self.parentWidget()
                if ref is not None:
                    w = max(w, int(ref.width()))
                    h = max(h, int(ref.height()))
        if w <= 1 or h <= 1:
            w, h = 640, 480

        max_w = max(96, min(int(w * 0.58), 560))
        max_h = max(64, min(int(h * 0.58), 372))
        scaled = self._orig_size.scaled(
            max_w,
            max_h,
            Qt.KeepAspectRatio,
        )
        if self._movie.isValid():
            if self._movie.scaledSize() != scaled:
                self._movie.setScaledSize(scaled)
                if self._movie.state() != QMovie.NotRunning:
                    self._movie.jumpToNextFrame()
            self.lbl_logo.updateGeometry()
        elif self._emblem is not None:
            self._emblem.setFixedSize(scaled)

    def pause_animation(self) -> None:
        """Pause GIF decoding so zero background CPU is consumed while hidden."""
        if self._movie.isValid() and self._movie.state() == QMovie.Running:
            self._movie.setPaused(True)

    def resume_animation(self) -> None:
        """Resume or start GIF playback when the canvas becomes empty."""
        if not self._movie.isValid():
            return
        state = self._movie.state()
        if state == QMovie.Paused:
            self._movie.setPaused(False)
        elif state == QMovie.NotRunning:
            self._movie.start()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#000000"))
        super().paintEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled_logo_size()

    def sync_geometry_to_canvas(self) -> None:
        """Align overlay geometry cleanly with the target canvas or parent widget."""
        canvas = self._target_canvas
        parent = self.parentWidget()
        try:
            if canvas is not None and canvas is not parent:
                self.setGeometry(canvas.geometry())
            elif parent is not None:
                self.setGeometry(parent.rect())
        except RuntimeError:
            return
        self._apply_scaled_logo_size()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj in (self._target_canvas, self.parentWidget()) and event.type() in (
            QEvent.Resize,
            QEvent.Move,
            QEvent.Show,
        ):
            self.sync_geometry_to_canvas()
        return super().eventFilter(obj, event)


IrisWelcomeLaunchpad = IrisCanvasLogoOverlay

__all__ = [
    "IrisCanvasLogoOverlay",
    "IrisWelcomeLaunchpad",
    "resolve_iris_welcome_gif_path",
]
