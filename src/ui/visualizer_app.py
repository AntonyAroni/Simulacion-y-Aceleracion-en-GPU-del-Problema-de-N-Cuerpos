"""
Visualizador Científico Interactivo en Tiempo Real (PySide6 + PyTorch/CUDA):
  - Renderizado de partículas mediante Gaussian Splats radiales suaves (inspirado en ParticleGS).
  - Comparación simultánea superpuesta: RK4 (No Simpléctico) vs. Yoshida 4.º Orden vs. E(3)-Transformer.
  - Mapa Fractal Interactivo de Cuencas de Escape / FTLE (clic en cualquier píxel lanza esa órbita).
  - Monitor de Visión por Computadora en vivo (Hybrid CNN-ViT + Attention Rollout sobre mapa de fase).
"""

from collections import deque
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import torch

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.config import TransformerConfig
from ..core.state import PhaseSpaceState
from ..physics.gravity_kernel import DirectGravityKernel
from ..physics.invariants import HamiltonianAuditor
from ..physics.initial_conditions import InitialConditionFactory
from ..physics.chaos_fractals import ChaosFractalAnalyzer
from ..integrators.euler import EulerIntegrator, EulerCromerIntegrator
from ..integrators.runge_kutta import RK4Integrator
from ..integrators.symplectic import VelocityVerletIntegrator, Yoshida4Integrator
from ..models.equivariant_transformer import EquivariantSymplecticTransformer
from ..models.transformer import SurrogateTransformerIntegrator
from ..vision.phase_vit import HybridCNNViTChaosMonitor, REGIME_LABELS


def _apply_colormap_inferno(arr: np.ndarray) -> np.ndarray:
    """Mapeo de color estilo inferno/plasma en [0, 255] uint8 RGB sin dependencias externas."""
    x = np.clip(arr, 0.0, 1.0)
    r = np.clip(np.interp(x, [0.0, 0.25, 0.55, 0.85, 1.0], [10, 87, 187, 249, 252]), 0, 255)
    g = np.clip(np.interp(x, [0.0, 0.25, 0.55, 0.85, 1.0], [8, 16, 55, 142, 255]), 0, 255)
    b = np.clip(np.interp(x, [0.0, 0.25, 0.55, 0.85, 1.0], [28, 110, 84, 9, 164]), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _numpy_rgb_to_qimage(rgb: np.ndarray) -> QtGui.QImage:
    h, w, _ = rgb.shape
    rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
    qimg = QtGui.QImage(rgb_c.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
    return qimg.copy()


class OrbitalCanvasWidget(QtWidgets.QWidget):
    """
    Lienzo 2D/3D proyectado con estética astrofísica oscura, estelas con decaimiento alfa,
    Gaussian Splats radiales suaves (estilo ParticleGS), cámara orbital 3D en perspectiva
    para el cúmulo de Plummer y mini gráfica deslizante (sparkline) logarítmica de |ΔE/E0|.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 520)
        self.scale_px = 180.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._last_drag: QtCore.QPointF | None = None

        # Parámetros de cámara orbital 3D en perspectiva (Plummer N=128)
        self.is_3d_mode = False
        self.yaw = 0.45
        self.pitch = 0.30
        self.cam_dist = 4.2
        self.auto_rotate_3d = True

        # Historial deslizante para el sparkline de deriva energética |ΔE/E0|
        self.drift_hist_primary: deque = deque(maxlen=220)
        self.drift_hist_secondary: deque = deque(maxlen=220)

        self.primary_trails: List[deque] = []
        self.secondary_trails: List[deque] = []
        self.primary_pos: np.ndarray | None = None
        self.primary_vel: np.ndarray | None = None
        self.secondary_pos: np.ndarray | None = None
        self.primary_label = "Yoshida 4.º Orden"
        self.secondary_label = "Runge-Kutta 4 (RK4)"
        self.show_secondary = True
        self.hud_lines: List[str] = []

    def reset_trails(self, n_bodies: int) -> None:
        max_len = 260 if n_bodies <= 8 else 16
        self.primary_trails = [deque(maxlen=max_len) for _ in range(n_bodies)]
        self.secondary_trails = [deque(maxlen=max_len) for _ in range(n_bodies)]
        self.drift_hist_primary.clear()
        self.drift_hist_secondary.clear()
        self.is_3d_mode = n_bodies > 12
        self.offset_x = 0.0
        self.offset_y = 0.0
        if self.is_3d_mode:
            self.yaw = 0.45
            self.pitch = 0.30
            self.cam_dist = 4.2

    def update_states(
        self,
        pos_primary: np.ndarray,
        vel_primary: np.ndarray,
        pos_secondary: np.ndarray | None,
        hud_lines: List[str],
        drift_primary: float = 0.0,
        drift_secondary: float | None = None,
    ) -> None:
        n_bodies = pos_primary.shape[0]
        if len(self.primary_trails) != n_bodies:
            self.reset_trails(n_bodies)

        self.primary_pos = pos_primary
        self.primary_vel = vel_primary
        self.secondary_pos = pos_secondary
        self.hud_lines = hud_lines

        self.drift_hist_primary.append(float(drift_primary))
        if drift_secondary is not None:
            self.drift_hist_secondary.append(float(drift_secondary))
        else:
            self.drift_hist_secondary.clear()

        if self.is_3d_mode and self.auto_rotate_3d and self._last_drag is None:
            self.yaw += 0.008

        if n_bodies <= 12:
            for i in range(n_bodies):
                self.primary_trails[i].append((float(pos_primary[i, 0]), float(pos_primary[i, 1])))
                if pos_secondary is not None:
                    self.secondary_trails[i].append((float(pos_secondary[i, 0]), float(pos_secondary[i, 1])))
        self.update()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self.is_3d_mode:
            factor = 0.90 if event.angleDelta().y() > 0 else 1.11
            self.cam_dist = float(np.clip(self.cam_dist * factor, 1.4, 18.0))
        else:
            factor = 1.12 if event.angleDelta().y() > 0 else 0.89
            self.scale_px = float(np.clip(self.scale_px * factor, 25.0, 900.0))
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._last_drag = event.position()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._last_drag is not None:
            delta = event.position() - self._last_drag
            if self.is_3d_mode:
                self.yaw += delta.x() * 0.0085
                self.pitch = float(np.clip(self.pitch + delta.y() * 0.0085, -1.45, 1.45))
            else:
                self.offset_x += delta.x()
                self.offset_y += delta.y()
            self._last_drag = event.position()
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._last_drag = None

    def _world_to_screen(self, x: float, y: float) -> Tuple[float, float]:
        cx = self.width() * 0.5 + self.offset_x
        cy = self.height() * 0.5 + self.offset_y
        return cx + x * self.scale_px, cy - y * self.scale_px

    def _project_3d(self, x: float, y: float, z: float) -> Tuple[float, float, float, float]:
        """Proyección 3D en perspectiva con rotación orbital (yaw, pitch)."""
        cy_a, sy_a = float(np.cos(self.yaw)), float(np.sin(self.yaw))
        cp_a, sp_a = float(np.cos(self.pitch)), float(np.sin(self.pitch))

        # Rotación alrededor del eje Y (yaw)
        x1 = cy_a * x + sy_a * z
        z1 = -sy_a * x + cy_a * z
        # Rotación alrededor del eje X (pitch)
        y2 = cp_a * y - sp_a * z1
        z2 = sp_a * y + cp_a * z1

        denom = max(self.cam_dist - z2, 0.35)
        fov = min(self.width(), self.height()) * 0.62
        persp = fov / denom
        sx = self.width() * 0.5 + x1 * persp
        sy = self.height() * 0.5 - y2 * persp
        return sx, sy, z2, persp

    def _draw_3d_axes(self, painter: QtGui.QPainter) -> None:
        """Dibuja ejes cartesianos 3D sutiles en perspectiva para orientar la rotación."""
        ox, oy, _, _ = self._project_3d(0.0, 0.0, 0.0)
        axes = [
            ((1.4, 0.0, 0.0), QtGui.QColor(239, 68, 68, 120), "X"),
            ((0.0, 1.4, 0.0), QtGui.QColor(52, 211, 153, 120), "Y"),
            ((0.0, 0.0, 1.4), QtGui.QColor(56, 189, 248, 120), "Z"),
        ]
        font = QtGui.QFont("Monospace", 8)
        painter.setFont(font)
        for (ax, ay, az), col, lbl in axes:
            ex, ey, _, _ = self._project_3d(ax, ay, az)
            painter.setPen(QtGui.QPen(col, 1.2))
            painter.drawLine(int(ox), int(oy), int(ex), int(ey))
            painter.drawText(int(ex) + 4, int(ey) + 3, lbl)

    def _draw_gaussian_splat(
        self, painter: QtGui.QPainter, sx: float, sy: float, radius: float, core_color: QtGui.QColor, alpha_mul: float = 1.0
    ) -> None:
        a0 = int(np.clip(245 * alpha_mul, 20, 255))
        a1 = int(np.clip(190 * alpha_mul, 15, 255))
        grad = QtGui.QRadialGradient(sx, sy, radius)
        grad.setColorAt(0.0, QtGui.QColor(255, 255, 255, a0))
        grad.setColorAt(0.28, QtGui.QColor(core_color.red(), core_color.green(), core_color.blue(), a1))
        grad.setColorAt(1.0, QtGui.QColor(core_color.red(), core_color.green(), core_color.blue(), 0))
        painter.setBrush(QtGui.QBrush(grad))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(QtCore.QPointF(sx, sy), radius, radius)

    def _draw_energy_sparkline(self, painter: QtGui.QPainter) -> None:
        """Mini gráfica deslizante (sparkline) en escala log10 de |ΔE/E0| en la esquina inferior izquierda."""
        if len(self.drift_hist_primary) < 2:
            return
        w_box, h_box = 285, 96
        x0 = 14
        y0 = self.height() - h_box - 14
        rect = QtCore.QRectF(x0, y0, w_box, h_box)

        painter.setBrush(QtGui.QColor(11, 18, 34, 210))
        painter.setPen(QtGui.QPen(QtGui.QColor(51, 65, 85, 220), 1.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        font = QtGui.QFont("Monospace", 7.5)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(148, 163, 184))
        painter.drawText(x0 + 8, y0 + 13, "Sparkline log10 |ΔE/E0|  (— Prim.  -- Comp.)")

        px0, py0 = x0 + 34, y0 + 20
        pw, ph = w_box - 44, h_box - 28
        log_min, log_max = -16.0, 0.5

        def to_py(val: float) -> float:
            lv = float(np.log10(max(val, 1e-16)))
            norm = (lv - log_min) / (log_max - log_min)
            return py0 + ph * (1.0 - float(np.clip(norm, 0.0, 1.0)))

        # Líneas de referencia horizontales (10^0, 10^-8, 10^-16)
        ref_pen = QtGui.QPen(QtGui.QColor(45, 58, 84, 170), 0.8, QtCore.Qt.PenStyle.DotLine)
        for exp_val in (0, -8, -16):
            gy = to_py(10.0 ** exp_val)
            painter.setPen(ref_pen)
            painter.drawLine(int(px0), int(gy), int(px0 + pw), int(gy))
            painter.setPen(QtGui.QColor(120, 138, 166))
            painter.drawText(x0 + 4, int(gy) + 3, f"1e{exp_val}")

        def draw_series(series: deque, color: QtGui.QColor, dashed: bool) -> None:
            n = len(series)
            if n < 2:
                return
            style = QtCore.Qt.PenStyle.DashLine if dashed else QtCore.Qt.PenStyle.SolidLine
            painter.setPen(QtGui.QPen(color, 1.6, style))
            pts = []
            for idx, val in enumerate(series):
                sx = px0 + (idx / float(max(series.maxlen - 1, 1))) * pw
                sy = to_py(val)
                pts.append(QtCore.QPointF(sx, sy))
            painter.drawPolyline(QtGui.QPolygonF(pts))

        if self.show_secondary and len(self.drift_hist_secondary) >= 2:
            draw_series(self.drift_hist_secondary, QtGui.QColor(255, 92, 74, 230), dashed=True)
        draw_series(self.drift_hist_primary, QtGui.QColor(0, 229, 255, 240), dashed=False)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        # Fondo espacial oscuro
        painter.fillRect(self.rect(), QtGui.QColor(9, 13, 24))

        if self.is_3d_mode:
            self._draw_3d_axes(painter)
        else:
            grid_pen = QtGui.QPen(QtGui.QColor(28, 38, 62), 1)
            painter.setPen(grid_pen)
            cx, cy = self._world_to_screen(0.0, 0.0)
            painter.drawLine(int(cx), 0, int(cx), self.height())
            painter.drawLine(0, int(cy), self.width(), int(cy))

        if self.primary_pos is None:
            return

        n_bodies = self.primary_pos.shape[0]
        palette_primary = [
            QtGui.QColor(0, 229, 255),
            QtGui.QColor(72, 245, 160),
            QtGui.QColor(175, 130, 255),
        ]
        color_secondary = QtGui.QColor(255, 92, 74)

        if self.is_3d_mode:
            # Renderizado 3D en perspectiva con ordenamiento por profundidad (Painter's algorithm)
            speeds = np.linalg.norm(self.primary_vel, axis=-1) if self.primary_vel is not None else np.ones(n_bodies)
            max_spd = float(np.max(speeds)) + 1e-6
            draw_items = []
            for i in range(n_bodies):
                sx, sy, depth, persp = self._project_3d(
                    float(self.primary_pos[i, 0]),
                    float(self.primary_pos[i, 1]),
                    float(self.primary_pos[i, 2]),
                )
                draw_items.append((depth, sx, sy, persp, float(speeds[i])))
            draw_items.sort(key=lambda item: item[0])  # De más lejano a más cercano

            for depth, sx, sy, persp, spd in draw_items:
                t = float(np.clip(spd / max_spd, 0.0, 1.0))
                base_col = QtGui.QColor(
                    int(40 + 215 * t),
                    int(140 + 100 * (1 - abs(2 * t - 1))),
                    int(255 * (1 - t)),
                )
                radius = float(np.clip(persp * 0.095, 3.0, 18.0))
                alpha_mul = float(np.clip(0.45 + 0.55 * ((depth + 2.5) / 5.0), 0.35, 1.0))
                self._draw_gaussian_splat(painter, sx, sy, radius, base_col, alpha_mul=alpha_mul)
        else:
            # 1. Estelas secundarias (ej. RK4 / Euler) en rojo discontinuo
            if self.show_secondary and self.secondary_pos is not None:
                for i in range(n_bodies):
                    pts = self.secondary_trails[i]
                    if len(pts) > 1:
                        pen = QtGui.QPen(QtGui.QColor(255, 92, 74, 155), 1.6, QtCore.Qt.PenStyle.DashLine)
                        painter.setPen(pen)
                        poly = QtGui.QPolygonF([QtCore.QPointF(*self._world_to_screen(x, y)) for x, y in pts])
                        painter.drawPolyline(poly)
                    sx, sy = self._world_to_screen(float(self.secondary_pos[i, 0]), float(self.secondary_pos[i, 1]))
                    self._draw_gaussian_splat(painter, sx, sy, 12.0, color_secondary)

            # 2. Estelas y splats gaussianos primarios (Yoshida / E(3)-Transformer)
            for i in range(n_bodies):
                base_col = palette_primary[i % len(palette_primary)]
                pts = self.primary_trails[i]
                if len(pts) > 1:
                    pen = QtGui.QPen(QtGui.QColor(base_col.red(), base_col.green(), base_col.blue(), 215), 2.1)
                    painter.setPen(pen)
                    poly = QtGui.QPolygonF([QtCore.QPointF(*self._world_to_screen(x, y)) for x, y in pts])
                    painter.drawPolyline(poly)
                sx, sy = self._world_to_screen(float(self.primary_pos[i, 0]), float(self.primary_pos[i, 1]))
                self._draw_gaussian_splat(painter, sx, sy, 16.0, base_col)

        # 3. HUD de telemetría superior y sparkline inferior
        painter.setPen(QtGui.QColor(225, 236, 255))
        font = QtGui.QFont("Monospace", 9)
        painter.setFont(font)
        y_cursor = 20
        for line in self.hud_lines:
            painter.drawText(14, y_cursor, line)
            y_cursor += 17
        if self.is_3d_mode:
            painter.setPen(QtGui.QColor(148, 163, 184))
            painter.drawText(14, y_cursor, "Cámara 3D: Arrastrar = rotar órbita | Rueda = zoom")

        self._draw_energy_sparkline(painter)


class FractalBasinWidget(QtWidgets.QLabel):
    """
    Widget interactivo que muestra el Mapa Fractal de Cuencas / FTLE con zoom real en GPU:
      - Clic izquierdo: emite (dvx, dvy) para lanzar esa condición inicial.
      - Rueda del ratón: emite (factor, wx, wy) para hacer zoom in/out centrado en el cursor.
    """

    point_selected = QtCore.Signal(float, float)
    zoom_requested = QtCore.Signal(float, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(260, 230)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #334155; background-color: #0b132b;")
        self.center_x = 0.0
        self.center_y = 0.0
        self.dv_range = 0.28
        self.marker_x = 0.0
        self.marker_y = 0.0
        self._base_pixmap: QtGui.QPixmap | None = None
        self.setCursor(QtCore.Qt.CursorShape.CrossCursor)

    @staticmethod
    def _colorize_basins(escape_body: np.ndarray, escape_time: np.ndarray, max_time: float) -> np.ndarray:
        """Colorea cuencas de escape (m1 rojo, m2 verde, m3 amarillo, acotado índigo) sombreadas por tiempo."""
        h, w = escape_body.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        t_norm = np.clip(escape_time / max(max_time, 1e-6), 0.0, 1.0)
        shade = 0.42 + 0.58 * (1.0 - np.log1p(t_norm * 10.0) / np.log(11.0))

        m0 = escape_body == 0
        m1 = escape_body == 1
        m2 = escape_body == 2
        m3 = escape_body == 3

        rgb[m0] = [14, 24, 58]
        rgb[m1, 0] = np.clip(239 * shade[m1] + 16, 0, 255).astype(np.uint8)
        rgb[m1, 1] = np.clip(68 * shade[m1], 0, 255).astype(np.uint8)
        rgb[m1, 2] = np.clip(68 * shade[m1], 0, 255).astype(np.uint8)

        rgb[m2, 0] = np.clip(34 * shade[m2], 0, 255).astype(np.uint8)
        rgb[m2, 1] = np.clip(197 * shade[m2] + 35, 0, 255).astype(np.uint8)
        rgb[m2, 2] = np.clip(94 * shade[m2] + 18, 0, 255).astype(np.uint8)

        rgb[m3, 0] = np.clip(250 * shade[m3] + 5, 0, 255).astype(np.uint8)
        rgb[m3, 1] = np.clip(204 * shade[m3] + 18, 0, 255).astype(np.uint8)
        rgb[m3, 2] = np.clip(21 * shade[m3] + 12, 0, 255).astype(np.uint8)
        return np.flipud(rgb)

    def set_fractal_data(
        self,
        ftle_map: np.ndarray,
        escape_body_map: np.ndarray | None,
        escape_time_map: np.ndarray | None,
        center_x: float,
        center_y: float,
        dv_range: float,
        mode: str = "basins",
    ) -> None:
        self.center_x = center_x
        self.center_y = center_y
        self.dv_range = dv_range

        if mode == "basins" and escape_body_map is not None and escape_time_map is not None:
            rgb = self._colorize_basins(escape_body_map, escape_time_map, float(np.max(escape_time_map)))
        else:
            f_min, f_max = float(np.percentile(ftle_map, 2)), float(np.percentile(ftle_map, 98))
            norm = (ftle_map - f_min) / (f_max - f_min + 1e-8)
            rgb = _apply_colormap_inferno(np.flipud(norm))

        qimg = _numpy_rgb_to_qimage(rgb)
        self._base_pixmap = QtGui.QPixmap.fromImage(qimg).scaled(
            self.size(),
            QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
            QtCore.Qt.TransformationMode.FastTransformation,
        )
        self._redraw_with_marker()

    def set_marker(self, dvx: float, dvy: float) -> None:
        self.marker_x = dvx
        self.marker_y = dvy
        self._redraw_with_marker()

    def _redraw_with_marker(self) -> None:
        if self._base_pixmap is None:
            return
        pm = self._base_pixmap.copy()
        nx = (self.marker_x - (self.center_x - self.dv_range)) / (2.0 * self.dv_range)
        ny = (self.marker_y - (self.center_y - self.dv_range)) / (2.0 * self.dv_range)
        if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
            painter = QtGui.QPainter(pm)
            painter.setPen(QtGui.QPen(QtGui.QColor(0, 229, 255), 1.5))
            cx = int(nx * (pm.width() - 1))
            cy = int((1.0 - ny) * (pm.height() - 1))
            painter.drawLine(cx - 7, cy, cx + 7, cy)
            painter.drawLine(cx, cy - 7, cx, cy + 7)
            painter.drawEllipse(QtCore.QPoint(cx, cy), 4, 4)
            painter.end()
        self.setPixmap(pm)

    def _pixel_to_world(self, pos: QtCore.QPointF) -> Tuple[float, float]:
        nx = float(np.clip(pos.x() / max(self.width(), 1), 0.0, 1.0))
        ny = float(np.clip(1.0 - (pos.y() / max(self.height(), 1)), 0.0, 1.0))
        dvx = self.center_x + (nx * 2.0 - 1.0) * self.dv_range
        dvy = self.center_y + (ny * 2.0 - 1.0) * self.dv_range
        return dvx, dvy

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            dvx, dvy = self._pixel_to_world(event.position())
            self.point_selected.emit(dvx, dvy)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        wx, wy = self._pixel_to_world(event.position())
        factor = 0.5 if event.angleDelta().y() > 0 else 2.0
        self.zoom_requested.emit(factor, wx, wy)


class NBodyVisualizerWindow(QtWidgets.QMainWindow):
    """Ventana principal del simulador científico interactivo + Monitor Visual CNN-ViT."""

    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root
        self.setWindowTitle("Simulador GPU N-Cuerpos — Simpléctico vs RK4 + Monitor Visual CNN-ViT (UNSA)")
        self.resize(1220, 740)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #0f172a; color: #e2e8f0; font-family: Sans-Serif; }
            QGroupBox { border: 1px solid #334155; border-radius: 6px; margin-top: 8px; padding-top: 10px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #38bdf8; }
            QPushButton { background-color: #1e293b; border: 1px solid #475569; border-radius: 4px; padding: 6px 10px; }
            QPushButton:hover { background-color: #334155; }
            QComboBox { background-color: #1e293b; border: 1px solid #475569; padding: 4px; border-radius: 4px; }
            """
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float64
        self.kernel = DirectGravityKernel(g_const=1.0, softening=1e-4)
        self.auditor = HamiltonianAuditor(self.kernel)

        self.integrators: Dict[str, object] = {
            "Yoshida 4.º Orden (Simpléctico)": Yoshida4Integrator(self.kernel),
            "Runge-Kutta 4 (RK4)": RK4Integrator(self.kernel),
            "Velocity Verlet (Orden 2)": VelocityVerletIntegrator(self.kernel),
            "Euler-Cromer (Orden 1)": EulerCromerIntegrator(self.kernel),
            "Euler Explícito (Inestable)": EulerIntegrator(self.kernel),
        }

        # Cargar E(3)-Equivariant Symplectic Transformer entrenado si existe checkpoint
        self.surrogate_model = None
        e3_ckpt = self.project_root / "checkpoints" / "e3_symplectic_transformer.pt"
        if e3_ckpt.exists():
            t_cfg = TransformerConfig(d_model=96, n_heads=4, n_layers=3, d_ff=192, seq_history=4, macro_step_jump=10)
            model = EquivariantSymplecticTransformer(t_cfg, self.kernel, macro_dt=0.03).to(self.device, self.dtype)
            model.load_state_dict(torch.load(e3_ckpt, map_location=self.device, weights_only=True))
            model.eval()
            self.surrogate_model = model
            self.integrators["E(3)-Symplectic Transformer (10x)"] = SurrogateTransformerIntegrator(
                model=model,
                warmup_integrator=Yoshida4Integrator(self.kernel),
                auditor=self.auditor,
                macro_step_jump=10,
                custom_name="E(3)-Symplectic Transformer (10x)",
            )

        # Cargar Hybrid CNN-ViT Chaos Monitor entrenado si existe checkpoint
        self.vit_monitor = HybridCNNViTChaosMonitor(in_channels=3, num_classes=3).to(self.device)
        vit_ckpt = self.project_root / "checkpoints" / "hybrid_cnn_vit_chaos.pt"
        self.vit_loaded = False
        if vit_ckpt.exists():
            self.vit_monitor.load_state_dict(torch.load(vit_ckpt, map_location=self.device, weights_only=True))
            self.vit_monitor.eval()
            self.vit_loaded = True

        self.running = True
        self.dt = 0.015
        self.dvx_custom = 0.0
        self.dvy_custom = 0.0
        self.frame_counter = 0
        self.last_fps_time = time.perf_counter()
        self.fps_value = 0.0

        self.vit_pos_buf: deque = deque(maxlen=160)
        self.vit_vel_buf: deque = deque(maxlen=160)
        self.vit_drift_buf: deque = deque(maxlen=160)

        self._build_ui()
        self._load_or_compute_fractal()
        self._reset_simulation()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)  # ~60 FPS

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        # Panel izquierdo: Canvas + Barra de controles
        left_col = QtWidgets.QVBoxLayout()
        self.canvas = OrbitalCanvasWidget()
        left_col.addWidget(self.canvas, stretch=1)

        ctrl_box = QtWidgets.QGroupBox("Controles de Simulación en Tiempo Real")
        ctrl_grid = QtWidgets.QGridLayout(ctrl_box)

        self.combo_scenario = QtWidgets.QComboBox()
        self.combo_scenario.addItems(["Figura-8 Estable (3 Cuerpos)", "3-Cuerpos Caótico (Perturbado)", "Cúmulo de Plummer (N=128)"])
        self.combo_scenario.currentIndexChanged.connect(self._on_scenario_changed)

        self.combo_primary = QtWidgets.QComboBox()
        self.combo_primary.addItems(list(self.integrators.keys()))
        self.combo_primary.currentIndexChanged.connect(self._reset_simulation)

        self.combo_secondary = QtWidgets.QComboBox()
        self.combo_secondary.addItems(["Runge-Kutta 4 (RK4)", "Euler Explícito (Inestable)", "Velocity Verlet (Orden 2)", "Ninguno"])
        self.combo_secondary.currentIndexChanged.connect(self._reset_simulation)

        self.slider_dt = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_dt.setRange(2, 95)
        self.slider_dt.setValue(15)
        self.slider_dt.valueChanged.connect(self._on_dt_changed)
        self.lbl_dt = QtWidgets.QLabel("dt = 0.015")

        self.btn_play = QtWidgets.QPushButton("Pausar")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QtWidgets.QPushButton("Reiniciar")
        self.btn_reset.clicked.connect(self._reset_simulation)
        self.chk_auto_rotate = QtWidgets.QCheckBox("Auto-rotar 3D (Plummer)")
        self.chk_auto_rotate.setChecked(True)
        self.chk_auto_rotate.toggled.connect(self._on_auto_rotate_toggled)

        ctrl_grid.addWidget(QtWidgets.QLabel("Escenario:"), 0, 0)
        ctrl_grid.addWidget(self.combo_scenario, 0, 1)
        ctrl_grid.addWidget(QtWidgets.QLabel("Integrador Primario (Cian):"), 0, 2)
        ctrl_grid.addWidget(self.combo_primary, 0, 3)

        ctrl_grid.addWidget(QtWidgets.QLabel("Integrador Comparado (Rojo):"), 1, 0)
        ctrl_grid.addWidget(self.combo_secondary, 1, 1)
        ctrl_grid.addWidget(self.lbl_dt, 1, 2)
        ctrl_grid.addWidget(self.slider_dt, 1, 3)

        ctrl_grid.addWidget(self.btn_play, 2, 0, 1, 1)
        ctrl_grid.addWidget(self.btn_reset, 2, 1, 1, 1)
        ctrl_grid.addWidget(self.chk_auto_rotate, 2, 2, 1, 2)
        left_col.addWidget(ctrl_box)
        main_layout.addLayout(left_col, stretch=3)

        # Panel derecho: Mapa Fractal Interactivo + Monitor Visual Hybrid CNN-ViT
        right_col = QtWidgets.QVBoxLayout()

        fractal_box = QtWidgets.QGroupBox("Fractal 3 Cuerpos (Zoom GPU)")
        f_lay = QtWidgets.QVBoxLayout(fractal_box)
        self.fractal_widget = FractalBasinWidget()
        self.fractal_widget.point_selected.connect(self._on_fractal_clicked)
        self.fractal_widget.zoom_requested.connect(self._on_fractal_zoom_wheel)

        f_btn_row = QtWidgets.QHBoxLayout()
        f_btn_row.setSpacing(4)
        self.btn_f_in = QtWidgets.QPushButton("+")
        self.btn_f_in.setToolTip("Acercar y recalcular en GPU")
        self.btn_f_in.clicked.connect(lambda: self._zoom_fractal(0.45))
        self.btn_f_out = QtWidgets.QPushButton("−")
        self.btn_f_out.setToolTip("Alejar fractal")
        self.btn_f_out.clicked.connect(lambda: self._zoom_fractal(2.2))
        self.btn_f_edge = QtWidgets.QPushButton("Borde")
        self.btn_f_edge.setToolTip("Ir al borde fractal autosimilar")
        self.btn_f_edge.clicked.connect(self._go_fractal_edge)
        self.btn_f_reset = QtWidgets.QPushButton("1×")
        self.btn_f_reset.setToolTip("Restaurar vista 1×")
        self.btn_f_reset.clicked.connect(self._reset_fractal_view)
        self.btn_f_mode = QtWidgets.QPushButton("Cuencas")
        self.btn_f_mode.setToolTip("Alternar Cuencas RGB / FTLE")
        self.btn_f_mode.clicked.connect(self._toggle_fractal_mode)

        for b in (self.btn_f_in, self.btn_f_out, self.btn_f_edge, self.btn_f_reset, self.btn_f_mode):
            b.setStyleSheet("padding: 3px 6px; font-size: 11px;")
            f_btn_row.addWidget(b)

        self.lbl_fractal_info = QtWidgets.QLabel("Zoom 1.0× | D0 = -- | Rueda = zoom")
        self.lbl_fractal_info.setWordWrap(True)
        self.lbl_fractal_info.setStyleSheet("font-size: 11px; color: #94a3b8;")
        f_lay.addWidget(self.fractal_widget, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        f_lay.addLayout(f_btn_row)
        f_lay.addWidget(self.lbl_fractal_info)
        right_col.addWidget(fractal_box)

        vit_box = QtWidgets.QGroupBox("Monitor Visual CNN–ViT (Rollout)")
        v_lay = QtWidgets.QVBoxLayout(vit_box)
        self.lbl_vit_img = QtWidgets.QLabel("Esperando ventana orbital...")
        self.lbl_vit_img.setFixedSize(260, 200)
        self.lbl_vit_img.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_vit_img.setStyleSheet("border: 1px solid #334155; background-color: #0b132b;")
        self.lbl_vit_diag = QtWidgets.QLabel("Diagnóstico ViT: Recolectando trayectoria...")
        self.lbl_vit_diag.setWordWrap(True)
        v_lay.addWidget(self.lbl_vit_img, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        v_lay.addWidget(self.lbl_vit_diag)
        right_col.addWidget(vit_box)

        main_layout.addLayout(right_col, stretch=1)

    def _load_or_compute_fractal(self) -> None:
        self.fractal_mode = "basins"
        self.f_base_range = 0.28
        self.f_center_x = 0.0
        self.f_center_y = 0.0
        self.f_range = 0.28
        self._last_f_data = None

        cache_path = self.project_root / "results" / "fractal_basin.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            ftle = data["ftle_map"]
            esc_body = data["escape_body_map"] if "escape_body_map" in data else None
            esc_time = data["escape_time_map"] if "escape_time_map" in data else None
            self.f_base_range = float(data["dv_range"])
            self.f_range = self.f_base_range
            d0 = float(data["d0"])
            self._last_f_data = (ftle, esc_body, esc_time, d0)
            self.fractal_widget.set_fractal_data(ftle, esc_body, esc_time, 0.0, 0.0, self.f_range, self.fractal_mode)
            self.lbl_fractal_info.setText(f"Zoom 1.0× | D0 = {d0:.3f} | Rueda/+ recalcula en GPU")
        else:
            self._recompute_fractal_gpu()

    def _recompute_fractal_gpu(self) -> None:
        zoom = self.f_base_range / max(self.f_range, 1e-6)
        zoom_str = f"{int(round(zoom))}×" if zoom >= 100 else f"{zoom:.1f}×"
        steps = min(540, int(round(280 + 44 * np.log2(max(1.0, zoom)))))
        self.lbl_fractal_info.setText(f"Recalculando en GPU ({zoom_str}, {steps} pasos)...")
        QtWidgets.QApplication.processEvents()

        res = ChaosFractalAnalyzer.compute_fractal_stability_basin(
            integrator=Yoshida4Integrator(self.kernel),
            grid_size=72,
            dv_range=self.f_range,
            center_x=self.f_center_x,
            center_y=self.f_center_y,
            dt=0.02,
            num_steps=steps,
            escape_radius=3.2,
            chunk_size=1024,
            device=self.device,
            dtype=torch.float32,
        )
        self._last_f_data = (res.ftle_map, res.escape_body_map, res.escape_time_map, res.fractal_dimension_d0)
        self.fractal_widget.set_fractal_data(
            res.ftle_map,
            res.escape_body_map,
            res.escape_time_map,
            self.f_center_x,
            self.f_center_y,
            self.f_range,
            self.fractal_mode,
        )
        self.lbl_fractal_info.setText(
            f"Zoom {zoom_str} | D0 = {res.fractal_dimension_d0:.3f} | {res.elapsed_ms:.0f} ms GPU"
        )
        self.last_fps_time = time.perf_counter()
        self.frame_counter = 0

    def _zoom_fractal(self, factor: float) -> None:
        self.f_center_x = self.dvx_custom
        self.f_center_y = self.dvy_custom
        self.f_range = float(np.clip(self.f_range * factor, 1e-5, self.f_base_range * 2.0))
        self._recompute_fractal_gpu()

    def _on_fractal_zoom_wheel(self, factor: float, wx: float, wy: float) -> None:
        self.f_center_x = wx
        self.f_center_y = wy
        self.f_range = float(np.clip(self.f_range * factor, 1e-5, self.f_base_range * 2.0))
        self._recompute_fractal_gpu()

    def _go_fractal_edge(self) -> None:
        self.f_center_x = 0.165
        self.f_center_y = 0.205
        self.f_range = 0.045
        self.dvx_custom = 0.165
        self.dvy_custom = 0.205
        self.fractal_widget.set_marker(self.dvx_custom, self.dvy_custom)
        self.combo_scenario.blockSignals(True)
        self.combo_scenario.setCurrentIndex(1)
        self.combo_scenario.blockSignals(False)
        self._recompute_fractal_gpu()
        self._reset_simulation()

    def _reset_fractal_view(self) -> None:
        self.f_center_x = 0.0
        self.f_center_y = 0.0
        self.f_range = self.f_base_range
        self._load_or_compute_fractal()

    def _toggle_fractal_mode(self) -> None:
        self.fractal_mode = "ftle" if self.fractal_mode == "basins" else "basins"
        self.btn_f_mode.setText("FTLE" if self.fractal_mode == "ftle" else "Cuencas")
        if self._last_f_data is not None:
            ftle, esc_b, esc_t, _ = self._last_f_data
            self.fractal_widget.set_fractal_data(
                ftle, esc_b, esc_t, self.f_center_x, self.f_center_y, self.f_range, self.fractal_mode
            )

    def _on_scenario_changed(self) -> None:
        idx = self.combo_scenario.currentIndex()
        if idx == 0:
            self.dvx_custom, self.dvy_custom = 0.0, 0.0
            self.fractal_widget.set_marker(0.0, 0.0)
        elif idx == 1:
            self.dvx_custom, self.dvy_custom = 0.165, 0.205
            self.fractal_widget.set_marker(0.165, 0.205)
        elif idx == 2 and self.dt > 0.03:
            self.slider_dt.setValue(15)
        self._reset_simulation()

    def _on_fractal_clicked(self, dvx: float, dvy: float) -> None:
        self.combo_scenario.blockSignals(True)
        self.combo_scenario.setCurrentIndex(1)
        self.combo_scenario.blockSignals(False)
        self.dvx_custom, self.dvy_custom = dvx, dvy
        self.fractal_widget.set_marker(dvx, dvy)
        self.lbl_fractal_info.setText(f"Semilla: dv=({dvx:+.4f}, {dvy:+.4f}) | Rueda/+ = zoom")
        self._reset_simulation()

    def _on_dt_changed(self, value: int) -> None:
        self.dt = value / 1000.0
        self.lbl_dt.setText(f"dt = {self.dt:.3f}")

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.btn_play.setText("Pausar" if self.running else "Reanudar")

    def _on_auto_rotate_toggled(self, checked: bool) -> None:
        self.canvas.auto_rotate_3d = checked

    def _reset_simulation(self) -> None:
        scen = self.combo_scenario.currentIndex()
        if scen == 2:
            init = InitialConditionFactory.create_plummer_cluster(
                num_bodies=128, batch_size=1, device=self.device, dtype=torch.float32
            )
            self.canvas.scale_px = 120.0
        else:
            init = InitialConditionFactory.create_figure8_three_body(device=self.device, dtype=self.dtype)
            if abs(self.dvx_custom) > 1e-6 or abs(self.dvy_custom) > 1e-6:
                init.velocities[:, 2, 0] += self.dvx_custom
                init.velocities[:, 2, 1] += self.dvy_custom
                com_v = torch.sum(init.masses * init.velocities, dim=1, keepdim=True) / torch.sum(
                    init.masses, dim=1, keepdim=True
                )
                init.velocities = init.velocities - com_v
            self.canvas.scale_px = 185.0

        self.state_primary = init.clone()
        self.state_secondary = init.clone()
        self.e0 = float(self.auditor.evaluate_invariants(init)["total_energy"][0].item())
        self.l0 = self.auditor.evaluate_invariants(init)["angular_momentum"][0].detach()

        prim_int = self.integrators[self.combo_primary.currentText()]
        if hasattr(prim_int, "reset_history"):
            prim_int.reset_history(self.state_primary)

        self.vit_pos_buf.clear()
        self.vit_vel_buf.clear()
        self.vit_drift_buf.clear()
        self.canvas.reset_trails(init.num_bodies)

    def _run_vit_diagnostic(self) -> None:
        if len(self.vit_pos_buf) < 120 or self.state_primary.num_bodies != 3:
            return
        pos_arr = np.stack(list(self.vit_pos_buf), axis=0)
        vel_arr = np.stack(list(self.vit_vel_buf), axis=0)
        drift_arr = np.array(list(self.vit_drift_buf), dtype=np.float32)

        img = ChaosFractalAnalyzer.render_phase_portrait_tensor(pos_arr, vel_arr, drift_arr, img_size=64)
        x_in = torch.tensor(img, dtype=torch.float32, device=self.device).unsqueeze(0)
        _, probs, heat = self.vit_monitor.predict_with_attention_map(x_in)
        pred_cls = int(torch.argmax(probs[0]).item())
        conf = float(probs[0, pred_cls].item()) * 100.0

        # Superponer mapa de atención (Attention Rollout) sobre el retrato de fase
        rgb_base = np.transpose(np.flipud(np.transpose(img, (1, 2, 0))), (0, 1, 2))
        heat_rgb = _apply_colormap_inferno(np.flipud(heat[0])) / 255.0
        blended = np.clip(0.55 * rgb_base + 0.55 * heat_rgb, 0.0, 1.0)
        qimg = _numpy_rgb_to_qimage((blended * 255.0).astype(np.uint8))
        self.lbl_vit_img.setPixmap(
            QtGui.QPixmap.fromImage(qimg).scaled(
                self.lbl_vit_img.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio
            )
        )
        status_note = "" if self.vit_loaded else " (sin checkpoint)"
        self.lbl_vit_diag.setText(
            f"Diagnóstico ViT{status_note}:\n{REGIME_LABELS[pred_cls]} ({conf:.1f}%)"
        )

    def _tick(self) -> None:
        if not self.running:
            return

        prim_name = self.combo_primary.currentText()
        sec_name = self.combo_secondary.currentText()
        prim_int = self.integrators[prim_name]

        # Avanzar integrador primario (mantener macro_dt = 0.03 entrenado para el Transformer)
        if "Transformer" in prim_name:
            self.state_primary = prim_int.step(self.state_primary, 0.003)
        else:
            self.state_primary = prim_int.step(self.state_primary, self.dt)

        # Avanzar integrador secundario para comparación directa
        sec_pos_np = None
        sec_drift_str = ""
        d_es_val: float | None = None
        if sec_name != "Ninguno" and self.state_primary.num_bodies <= 12:
            sec_int = self.integrators[sec_name]
            step_dt = 0.03 if "Transformer" in prim_name else self.dt
            self.state_secondary = sec_int.step(self.state_secondary, step_dt)
            sec_pos_np = self.state_secondary.positions[0].detach().cpu().numpy()
            inv_s = self.auditor.evaluate_invariants(self.state_secondary)
            e_s = float(inv_s["total_energy"][0].item())
            d_es_val = abs(e_s - self.e0) / (abs(self.e0) + 1e-15)
            sec_drift_str = f"Comparado ({sec_name}): |dE/E0| = {d_es_val:.2e}"

        inv_p = self.auditor.evaluate_invariants(self.state_primary)
        e_p = float(inv_p["total_energy"][0].item())
        d_ep = abs(e_p - self.e0) / (abs(self.e0) + 1e-15)
        d_lp = float(torch.linalg.norm(inv_p["angular_momentum"][0] - self.l0).item())

        p_np = self.state_primary.positions[0].detach().cpu().numpy()
        v_np = self.state_primary.velocities[0].detach().cpu().numpy()

        # Alimentar monitor ViT con el integrador más propenso a deriva o el primario
        if self.state_primary.num_bodies == 3:
            self.vit_pos_buf.append(p_np)
            self.vit_vel_buf.append(v_np)
            self.vit_drift_buf.append(d_ep)

        self.frame_counter += 1
        now = time.perf_counter()
        if now - self.last_fps_time >= 0.5:
            self.fps_value = self.frame_counter / (now - self.last_fps_time)
            self.frame_counter = 0
            self.last_fps_time = now
            self._run_vit_diagnostic()

        hud = [
            f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | FPS: {self.fps_value:.1f} | t = {self.state_primary.time:.2f}",
            f"Primario ({prim_name}): |dE/E0| = {d_ep:.2e} | |dL| = {d_lp:.2e}",
        ]
        if sec_drift_str:
            hud.append(sec_drift_str)

        self.canvas.show_secondary = sec_name != "Ninguno"
        self.canvas.update_states(p_np, v_np, sec_pos_np, hud, drift_primary=d_ep, drift_secondary=d_es_val)


def run_visualizer_app(project_root: Path | None = None) -> None:
    root = project_root if project_root is not None else Path(__file__).resolve().parents[2]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = NBodyVisualizerWindow(project_root=root)
    win.show()
    sys.exit(app.exec())
