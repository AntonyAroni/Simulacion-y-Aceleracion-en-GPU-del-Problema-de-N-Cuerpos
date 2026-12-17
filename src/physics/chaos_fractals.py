"""
Análisis de Caos Determinista, Exponentes de Lyapunov (FTLE), Cuencas Fractales de Escape
en el Problema de 3 Cuerpos y Rasterización de Retratos de Fase para Visión por Computadora.

Referencias:
  - E. E. Zotos (2016), "Escape Dynamics and Fractal Basin Boundaries in the Three-Dimensional
    Earth-Moon System", Astrophysics and Space Science, 361:94 (arXiv:1604.03403)
  - S. C. de Assis & M. O. Terra (2014), "Escape Dynamics and Fractal Basin Boundaries in the
    Planar Earth-Moon System", Celestial Mechanics and Dynamical Astronomy, 120:105-130
  - V. Peano (2026), "Poincaré Vision Transformer, a foundational model to analyze Poincaré maps",
    arXiv:2611.36115
"""

from dataclasses import dataclass
from typing import Dict
import math
import numpy as np
import torch
from ..core.interfaces import IIntegrator
from ..core.state import PhaseSpaceState
from .initial_conditions import InitialConditionFactory


@dataclass
class FractalBasinResult:
    """Resultado del barrido masivo paralelo en GPU de cuencas fractales de 3 cuerpos."""
    grid_size: int
    dvx_axis: np.ndarray
    dvy_axis: np.ndarray
    ftle_map: np.ndarray          # Exponente de Lyapunov de tiempo finito [H, W]
    escape_body_map: np.ndarray   # 0=acotado, 1/2/3=cuerpo eyectado [H, W]
    escape_time_map: np.ndarray   # Tiempo de escape normalizado [H, W]
    fractal_dimension_d0: float   # Dimensión fractal de Box-Counting D_0 de la frontera
    fractal_fit_r2: float         # Coeficiente R^2 del ajuste log-log
    elapsed_ms: float             # Tiempo de cómputo en GPU (ms)
    total_universes: int          # Número de sistemas simulados en paralelo


class ChaosFractalAnalyzer:
    """
    Calcula indicadores cuantitativos de caos y geometría fractal sobre el problema de 3 cuerpos:
      1. Mapa Fractal de Cuencas de Estabilidad y Escape (variando perturbaciones iniciales en GPU).
      2. Exponente de Lyapunov de Tiempo Finito (FTLE) mediante trayectorias gemelas (shadowing).
      3. Dimensión Fractal de Minkowski-Bouligand (Box-Counting D_0) sobre la frontera caótica.
      4. Generación de imágenes multicanal del espacio de fases para el Vision Transformer (PhaseViT).
    """

    @staticmethod
    @torch.no_grad()
    def compute_fractal_stability_basin(
        integrator: IIntegrator,
        grid_size: int = 96,
        dv_range: float = 0.28,
        center_x: float = 0.0,
        center_y: float = 0.0,
        dt: float = 0.02,
        num_steps: int = 320,
        escape_radius: float = 3.2,
        chunk_size: int = 1024,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> FractalBasinResult:
        """
        Evalúa en paralelo sobre GPU una malla de (grid_size x grid_size) universos de 3 cuerpos
        alrededor de (center_x, center_y) con semiancho dv_range sobre la órbita Figura-8.
        """
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        dvx_vals = torch.linspace(center_x - dv_range, center_x + dv_range, grid_size, device=dev, dtype=dtype)
        dvy_vals = torch.linspace(center_y - dv_range, center_y + dv_range, grid_size, device=dev, dtype=dtype)
        grid_vx, grid_vy = torch.meshgrid(dvx_vals, dvy_vals, indexing="xy")

        flat_dvx = grid_vx.reshape(-1)
        flat_dvy = grid_vy.reshape(-1)
        total_u = int(flat_dvx.shape[0])

        base = InitialConditionFactory.create_figure8_three_body(device=dev, dtype=dtype)

        ftle_out = torch.zeros(total_u, device=dev, dtype=dtype)
        esc_body_out = torch.zeros(total_u, device=dev, dtype=torch.int64)
        esc_time_out = torch.full((total_u,), float(num_steps * dt), device=dev, dtype=dtype)

        delta0 = 1e-5
        total_time = float(num_steps * dt)

        use_cuda = dev.type == "cuda"
        if use_cuda:
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
        else:
            import time
            t0 = time.perf_counter()

        for start in range(0, total_u, chunk_size):
            end = min(start + chunk_size, total_u)
            b = end - start

            pos = base.positions.repeat(b, 1, 1).clone()
            vel = base.velocities.repeat(b, 1, 1).clone()
            masses = base.masses.repeat(b, 1, 1).clone()

            # Perturbar velocidad del cuerpo 3 y re-centrar momento lineal total P = 0
            vel[:, 2, 0] += flat_dvx[start:end]
            vel[:, 2, 1] += flat_dvy[start:end]
            com_v = torch.sum(masses * vel, dim=1, keepdim=True) / torch.sum(masses, dim=1, keepdim=True)
            vel = vel - com_v

            # Trayectoria gemela desplazada en delta0 para calcular el FTLE (Benettin shadowing)
            pos_twin = pos.clone()
            pos_twin[:, 0, 0] += delta0
            pos_twin[:, 1, 0] -= delta0

            s_main = PhaseSpaceState(positions=pos, velocities=vel, masses=masses, time=0.0)
            s_twin = PhaseSpaceState(positions=pos_twin, velocities=vel.clone(), masses=masses, time=0.0)

            escaped_mask = torch.zeros(b, dtype=torch.bool, device=dev)
            esc_body = torch.zeros(b, dtype=torch.int64, device=dev)
            esc_time = torch.full((b,), total_time, dtype=dtype, device=dev)
            lyap_accum = torch.zeros(b, dtype=dtype, device=dev)

            renorm_every = 20
            for step_i in range(1, num_steps + 1):
                s_main = integrator.step(s_main, dt)
                s_twin = integrator.step(s_twin, dt)

                # Verificar escape gravitacional (distancia baricéntrica > escape_radius)
                radii = torch.linalg.norm(s_main.positions, dim=-1)  # [b, 3]
                max_r, arg_r = torch.max(radii, dim=-1)
                newly_escaped = (~escaped_mask) & (max_r > escape_radius)
                if torch.any(newly_escaped):
                    escaped_mask = escaped_mask | newly_escaped
                    esc_body = torch.where(newly_escaped, arg_r + 1, esc_body)
                    esc_time = torch.where(
                        newly_escaped,
                        torch.full_like(esc_time, float(step_i * dt)),
                        esc_time,
                    )

                # Renormalización periódica de Benettin para estimar el exponente de Lyapunov sin overflow
                if step_i % renorm_every == 0:
                    dq = s_twin.positions - s_main.positions
                    dv = s_twin.velocities - s_main.velocities
                    sep = torch.sqrt(
                        torch.sum(dq * dq, dim=(1, 2)) + torch.sum(dv * dv, dim=(1, 2)) + 1e-18
                    )
                    lyap_accum += torch.log(torch.clamp(sep / delta0, min=1e-12))
                    # Re-escalar vector tangente hacia delta0
                    factor = (delta0 / sep).view(b, 1, 1)
                    s_twin = PhaseSpaceState(
                        positions=s_main.positions + dq * factor,
                        velocities=s_main.velocities + dv * factor,
                        masses=masses,
                        time=s_main.time,
                    )

            ftle_out[start:end] = lyap_accum / max(total_time, 1e-9)
            esc_body_out[start:end] = esc_body
            esc_time_out[start:end] = esc_time

        if use_cuda:
            end_evt.record()
            end_evt.synchronize()
            elapsed_ms = float(start_evt.elapsed_time(end_evt))
        else:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ftle_map = ftle_out.reshape(grid_size, grid_size).cpu().numpy()
        esc_body_map = esc_body_out.reshape(grid_size, grid_size).cpu().numpy()
        esc_time_map = esc_time_out.reshape(grid_size, grid_size).cpu().numpy()

        # Detectar frontera fractal entre cuencas de escape y órbita acotada
        boundary = ChaosFractalAnalyzer.extract_basin_boundary(esc_body_map, ftle_map)
        d0, r2 = ChaosFractalAnalyzer.compute_box_counting_dimension(boundary)

        return FractalBasinResult(
            grid_size=grid_size,
            dvx_axis=dvx_vals.cpu().numpy(),
            dvy_axis=dvy_vals.cpu().numpy(),
            ftle_map=ftle_map,
            escape_body_map=esc_body_map,
            escape_time_map=esc_time_map,
            fractal_dimension_d0=d0,
            fractal_fit_r2=r2,
            elapsed_ms=elapsed_ms,
            total_universes=total_u,
        )

    @staticmethod
    def extract_basin_boundary(escape_body_map: np.ndarray, ftle_map: np.ndarray) -> np.ndarray:
        """
        Extrae la máscara binaria de puntos pertenecientes a la frontera fractal entre cuencas
        (donde píxeles adyacentes cambian de cuenca o el gradiente de FTLE supera el percentil 75).
        """
        diff_x = np.zeros_like(escape_body_map, dtype=bool)
        diff_y = np.zeros_like(escape_body_map, dtype=bool)
        diff_x[:, :-1] = escape_body_map[:, :-1] != escape_body_map[:, 1:]
        diff_y[:-1, :] = escape_body_map[:-1, :] != escape_body_map[1:, :]
        basin_edge = diff_x | diff_y

        if np.sum(basin_edge) < 30:
            # Respaldo por cresta de FTLE (Lagrangian Coherent Structures)
            gx, gy = np.gradient(ftle_map)
            gmag = np.hypot(gx, gy)
            thresh = float(np.percentile(gmag, 78))
            basin_edge = gmag >= thresh

        return basin_edge

    @staticmethod
    def compute_box_counting_dimension(binary_mask: np.ndarray) -> tuple[float, float]:
        """
        Calcula la dimensión fractal de Minkowski-Bouligand D_0 mediante conteo de cajas diádicas:
            D_0 = - lim_{eps -> 0} log(N(eps)) / log(eps)
        Retorna (D_0, R^2).
        """
        h, w = binary_mask.shape
        min_dim = min(h, w)
        box_sizes = [s for s in [2, 3, 4, 6, 8, 12, 16, 24, 32] if s <= min_dim // 2]

        log_inv_eps = []
        log_counts = []
        for s in box_sizes:
            nh = h // s
            nw = w // s
            trimmed = binary_mask[: nh * s, : nw * s]
            blocks = trimmed.reshape(nh, s, nw, s)
            occupied = np.sum(np.any(blocks, axis=(1, 3)))
            if occupied > 0:
                log_inv_eps.append(math.log(1.0 / float(s)))
                log_counts.append(math.log(float(occupied)))

        if len(log_inv_eps) < 2:
            return 1.0, 0.0

        x = np.array(log_inv_eps)
        y = np.array(log_counts)
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        return float(np.clip(slope, 1.0, 2.0)), float(r2)

    @staticmethod
    def render_phase_portrait_tensor(
        positions_hist: np.ndarray,
        velocities_hist: np.ndarray,
        energy_drift_hist: np.ndarray | None = None,
        img_size: int = 64,
        pos_bound: float = 1.65,
        vel_bound: float = 1.65,
    ) -> np.ndarray:
        """
        Convierte una trayectoria [T, N, 3] en una imagen científica normalizada [3, H, W]
        con splatting gaussiano suave para inspección mediante Vision Transformers:
          - Canal 0: Densidad orbital en plano de configuración (q_x, q_y).
          - Canal 1: Retrato en el espacio de fases (q_x, p_x) ponderado por rapidez.
          - Canal 2: Firma de radio/curvatura y deriva energética normalizada.
        """
        img = np.zeros((3, img_size, img_size), dtype=np.float32)
        t_len, n_bodies, _ = positions_hist.shape

        def splat_points(channel: int, xs: np.ndarray, ys: np.ndarray, weights: np.ndarray, bound_x: float, bound_y: float) -> None:
            ix = np.clip(((xs + bound_x) / (2.0 * bound_x) * (img_size - 1)).astype(np.int32), 1, img_size - 2)
            iy = np.clip(((ys + bound_y) / (2.0 * bound_y) * (img_size - 1)).astype(np.int32), 1, img_size - 2)
            # Kernel gaussiano 3x3 discreto (estilo ParticleGS 2D)
            for dy, ky in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                for dx, kx in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                    np.add.at(img[channel], (iy + dy, ix + dx), weights * (kx * ky))

        # Canal 0: Órbitas (q_x, q_y) de todos los cuerpos
        qx = positions_hist[:, :, 0].reshape(-1)
        qy = positions_hist[:, :, 1].reshape(-1)
        time_weights = np.repeat(np.linspace(0.4, 1.0, t_len, dtype=np.float32), n_bodies)
        splat_points(0, qx, qy, time_weights, pos_bound, pos_bound)

        # Canal 1: Retrato en espacio de fases (q_x, v_x) ponderado por energía cinética
        vx = velocities_hist[:, :, 0].reshape(-1)
        speed = np.linalg.norm(velocities_hist, axis=-1).reshape(-1).astype(np.float32)
        splat_points(1, qx, vx, speed / (np.max(speed) + 1e-6), pos_bound, vel_bound)

        # Canal 2: Mapa de fase secundario (q_y, v_y) modulada por evolución temporal / deriva
        vy = velocities_hist[:, :, 1].reshape(-1)
        if energy_drift_hist is not None and len(energy_drift_hist) == t_len:
            drift_w = np.log10(np.maximum(energy_drift_hist, 1e-12) + 1e-12)
            drift_norm = np.clip((drift_w + 12.0) / 12.0, 0.1, 1.0).astype(np.float32)
            w2 = np.repeat(drift_norm, n_bodies)
        else:
            w2 = time_weights
        splat_points(2, qy, vy, w2, pos_bound, vel_bound)

        # Normalización logarítmica suave por canal en [0, 1]
        for c in range(3):
            c_max = float(np.max(img[c]))
            if c_max > 1e-9:
                img[c] = np.log1p(img[c] / c_max * 10.0) / math.log(11.0)

        return img
