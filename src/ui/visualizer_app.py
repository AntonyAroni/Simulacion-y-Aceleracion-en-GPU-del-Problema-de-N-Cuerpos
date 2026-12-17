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
    Lienzo 2D/3D proyectado con estética astrofísica oscura, estelas con decaimiento alfa
    y Gaussian Splats radiales suaves (estilo ParticleGS).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 520)
        self.scale_px = 180.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._last_drag: QtCore.QPointF | None = None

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
        max_len = 260 if n_bodies <= 8 else 24
        self.primary_trails = [deque(maxlen=max_len) for _ in range(n_bodies)]
        self.secondary_trails = [deque(maxlen=max_len) for _ in range(n_bodies)]

    def update_states(
        self,
        pos_primary: np.ndarray,
        vel_primary: np.ndarray,
        pos_secondary: np.ndarray | None,
        hud_lines: List[str],
    ) -> None:
        n_bodies = pos_primary.shape[0]
        if len(self.primary_trails) != n_bodies:
            self.reset_trails(n_bodies)

        self.primary_pos = pos_primary
        self.primary_vel = vel_primary
        self.secondary_pos = pos_secondary
        self.hud_lines = hud_lines

        for i in range(n_bodies):
            self.primary_trails[i].append((float(pos_primary[i, 0]), float(pos_primary[i, 1])))
            if pos_secondary is not None:
                self.secondary_trails[i].append((float(pos_secondary[i, 0]), float(pos_secondary[i, 1])))
        self.update()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        factor = 1.12 if event.angleDelta().y() > 0 else 0.89
        self.scale_px = float(np.clip(self.scale_px * factor, 25.0, 900.0))
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._last_drag = event.position()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._last_drag is not None:
            delta = event.position() - self._last_drag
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

    def _draw_gaussian_splat(
        self, painter: QtGui.QPainter, sx: float, sy: float, radius: float, core_color: QtGui.QColor
    ) -> None:
        grad = QtGui.QRadialGradient(sx, sy, radius)
        c0 = QtGui.QColor(255, 255, 255, 245)
        c1 = QtGui.QColor(core_color.red(), core_color.green(), core_color.blue(), 190)
        c2 = QtGui.QColor(core_color.red(), core_color.green(), core_color.blue(), 0)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(0.28, c1)
        grad.setColorAt(1.0, c2)
        painter.setBrush(QtGui.QBrush(grad))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(QtCore.QPointF(sx, sy), radius, radius)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        # Fondo espacial oscuro
        painter.fillRect(self.rect(), QtGui.QColor(9, 13, 24))

        # Rejilla de coordenadas sutil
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

        # 1. Estelas secundarias (ej. RK4 / Euler) en rojo discontinuo
        if self.show_secondary and self.secondary_pos is not None and n_bodies <= 12:
            for i in range(n_bodies):
                pts = self.secondary_trails[i]
                if len(pts) > 1:
                    pen = QtGui.QPen(QtGui.QColor(255, 92, 74, 155), 1.6, QtCore.Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    poly = QtGui.QPolygonF([QtCore.QPointF(*self._world_to_screen(x, y)) for x, y in pts])
                    painter.drawPolyline(poly)
                sx, sy = self._world_to_screen(float(self.secondary_pos[i, 0]), float(self.secondary_pos[i, 1]))
                self._draw_gaussian_splat(painter, sx, sy, 12.0, color_secondary)

        # 2. Estelas y splats gaussianos primarios (Yoshida / E(3)-Transformer / Plummer)
        speeds = np.linalg.norm(self.primary_vel, axis=-1) if self.primary_vel is not None else np.ones(n_bodies)
        max_spd = float(np.max(speeds)) + 1e-6

        for i in range(n_bodies):
            if n_bodies <= 12:
                base_col = palette_primary[i % len(palette_primary)]
                pts = self.primary_trails[i]
                if len(pts) > 1:
                    pen = QtGui.QPen(QtGui.QColor(base_col.red(), base_col.green(), base_col.blue(), 215), 2.1)
                    painter.setPen(pen)
                    poly = QtGui.QPolygonF([QtCore.QPointF(*self._world_to_screen(x, y)) for x, y in pts])
                    painter.drawPolyline(poly)
                radius = 16.0
            else:
                # Cúmulo de Plummer: color por energía cinética local (azul frío -> amarillo caliente)
                t = float(np.clip(speeds[i] / max_spd, 0.0, 1.0))
                base_col = QtGui.QColor(int(40 + 215 * t), int(140 + 100 * (1 - abs(2 * t - 1))), int(255 * (1 - t)))
                radius = 7.5

            sx, sy = self._world_to_screen(float(self.primary_pos[i, 0]), float(self.primary_pos[i, 1]))
            self._draw_gaussian_splat(painter, sx, sy, radius, base_col)

        # 3. HUD de telemetría
        painter.setPen(QtGui.QColor(225, 236, 255))
        font = QtGui.QFont("Monospace", 9)
        painter.setFont(font)
        y_cursor = 20
        for line in self.hud_lines:
            painter.drawText(14, y_cursor, line)
            y_cursor += 17


class FractalBasinWidget(QtWidgets.QLabel):
    """Widget interactivo que muestra el Mapa Fractal de Cuencas / FTLE y emite (dvx, dvy) al hacer clic."""

    point_selected = QtCore.Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(260, 260)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #334155; background-color: #0b132b;")
        self.dv_range = 0.28
        self.setCursor(QtCore.Qt.CursorShape.CrossCursor)

    def set_basin_image(self, ftle_map: np.ndarray, dv_range: float) -> None:
        self.dv_range = dv_range
        f_min, f_max = float(np.percentile(ftle_map, 2)), float(np.percentile(ftle_map, 98))
        norm = (ftle_map - f_min) / (f_max - f_min + 1e-8)
        rgb = _apply_colormap_inferno(np.flipud(norm))
        qimg = _numpy_rgb_to_qimage(rgb)
        self.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(self.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        px = event.position().x() / max(self.width(), 1)
        py = 1.0 - (event.position().y() / max(self.height(), 1))
        dvx = (px * 2.0 - 1.0) * self.dv_range
        dvy = (py * 2.0 - 1.0) * self.dv_range
        self.point_selected.emit(float(dvx), float(dvy))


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

        ctrl_grid.addWidget(QtWidgets.QLabel("Escenario:"), 0, 0)
        ctrl_grid.addWidget(self.combo_scenario, 0, 1)
        ctrl_grid.addWidget(QtWidgets.QLabel("Integrador Primario (Cian):"), 0, 2)
        ctrl_grid.addWidget(self.combo_primary, 0, 3)

        ctrl_grid.addWidget(QtWidgets.QLabel("Integrador Comparado (Rojo):"), 1, 0)
        ctrl_grid.addWidget(self.combo_secondary, 1, 1)
        ctrl_grid.addWidget(self.lbl_dt, 1, 2)
        ctrl_grid.addWidget(self.slider_dt, 1, 3)

        ctrl_grid.addWidget(self.btn_play, 2, 0, 1, 2)
        ctrl_grid.addWidget(self.btn_reset, 2, 2, 1, 2)
        left_col.addWidget(ctrl_box)
        main_layout.addLayout(left_col, stretch=3)

        # Panel derecho: Mapa Fractal Interactivo + Monitor Visual Hybrid CNN-ViT
        right_col = QtWidgets.QVBoxLayout()

        fractal_box = QtWidgets.QGroupBox("Mapa Fractal FTLE (Clic para elegir órbita)")
        f_lay = QtWidgets.QVBoxLayout(fractal_box)
        self.fractal_widget = FractalBasinWidget()
        self.fractal_widget.point_selected.connect(self._on_fractal_clicked)
        self.lbl_fractal_info = QtWidgets.QLabel("Dimensión Fractal D0: -- | Clic en el mapa")
        self.lbl_fractal_info.setWordWrap(True)
        f_lay.addWidget(self.fractal_widget, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        f_lay.addWidget(self.lbl_fractal_info)
        right_col.addWidget(fractal_box)

        vit_box = QtWidgets.QGroupBox("Monitor Visual CNN–ViT (Rollout)")
        v_lay = QtWidgets.QVBoxLayout(vit_box)
        self.lbl_vit_img = QtWidgets.QLabel("Esperando ventana orbital...")
        self.lbl_vit_img.setFixedSize(260, 220)
        self.lbl_vit_img.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_vit_img.setStyleSheet("border: 1px solid #334155; background-color: #0b132b;")
        self.lbl_vit_diag = QtWidgets.QLabel("Diagnóstico ViT: Recolectando trayectoria...")
        self.lbl_vit_diag.setWordWrap(True)
        v_lay.addWidget(self.lbl_vit_img, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        v_lay.addWidget(self.lbl_vit_diag)
        right_col.addWidget(vit_box)

        main_layout.addLayout(right_col, stretch=1)

    def _load_or_compute_fractal(self) -> None:
        cache_path = self.project_root / "results" / "fractal_basin.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            ftle = data["ftle_map"]
            dv_range = float(data["dv_range"])
            d0 = float(data["d0"])
            self.fractal_widget.set_basin_image(ftle, dv_range)
            self.lbl_fractal_info.setText(f"Dimensión Fractal D0 = {d0:.3f} | Clic en cualquier píxel para simular")
        else:
            res = ChaosFractalAnalyzer.compute_fractal_stability_basin(
                Yoshida4Integrator(self.kernel), grid_size=48, num_steps=200, device=self.device
            )
            self.fractal_widget.set_basin_image(res.ftle_map, float(res.dvx_axis[-1]))
            self.lbl_fractal_info.setText(f"Dimensión Fractal D0 = {res.fractal_dimension_d0:.3f}")

    def _on_scenario_changed(self) -> None:
        idx = self.combo_scenario.currentIndex()
        if idx == 0:
            self.dvx_custom, self.dvy_custom = 0.0, 0.0
        elif idx == 1:
            self.dvx_custom, self.dvy_custom = 0.16, -0.14
        self._reset_simulation()

    def _on_fractal_clicked(self, dvx: float, dvy: float) -> None:
        self.combo_scenario.blockSignals(True)
        self.combo_scenario.setCurrentIndex(1)
        self.combo_scenario.blockSignals(False)
        self.dvx_custom, self.dvy_custom = dvx, dvy
        self.lbl_fractal_info.setText(f"Semilla fractal seleccionada: dv=({dvx:+.3f}, {dvy:+.3f})")
        self._reset_simulation()

    def _on_dt_changed(self, value: int) -> None:
        self.dt = value / 1000.0
        self.lbl_dt.setText(f"dt = {self.dt:.3f}")

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.btn_play.setText("Pausar" if self.running else "Reanudar")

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

        # Avanzar integrador primario
        if "Transformer" in prim_name and self.state_primary.num_bodies == 3:
            self.state_primary = prim_int.step(self.state_primary, 0.003)
        else:
            self.state_primary = prim_int.step(self.state_primary, self.dt)

        # Avanzar integrador secundario para comparación directa
        sec_pos_np = None
        sec_drift_str = ""
        if sec_name != "Ninguno" and self.state_primary.num_bodies <= 12:
            sec_int = self.integrators[sec_name]
            step_dt = 0.03 if "Transformer" in prim_name else self.dt
            self.state_secondary = sec_int.step(self.state_secondary, step_dt)
            sec_pos_np = self.state_secondary.positions[0].detach().cpu().numpy()
            inv_s = self.auditor.evaluate_invariants(self.state_secondary)
            e_s = float(inv_s["total_energy"][0].item())
            d_es = abs(e_s - self.e0) / (abs(self.e0) + 1e-15)
            sec_drift_str = f"Comparado ({sec_name}): |dE/E0| = {d_es:.2e}"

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
        self.canvas.update_states(p_np, v_np, sec_pos_np, hud)


def run_visualizer_app(project_root: Path | None = None) -> None:
    root = project_root if project_root is not None else Path(__file__).resolve().parents[2]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = NBodyVisualizerWindow(project_root=root)
    win.show()
    sys.exit(app.exec())
