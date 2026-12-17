"""
Generador de Gráficas Científicas para Artículo IEEE / Scopus.
Principio SOLID: Single Responsibility Principle (SRP) - separa la representación visual del cálculo numérico.
"""

from pathlib import Path
from typing import List, Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..pipeline.pipeline_farm import SimulationResult


class ScientificPlotter:
    """Genera figuras comparativas de alta resolución (300 DPI) para el artículo final."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
        })

    def plot_orbits_and_phase_space(self, results: List[SimulationResult]) -> Path:
        """
        Figura 1: Trayectorias orbitales (q_x vs q_y) y Retrato en el Espacio de Fases (q_x vs v_x).
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        colors = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"]

        ax_orb, ax_phase = axes[0], axes[1]
        for idx, res in enumerate(results):
            color = colors[idx % len(colors)]
            pos = res.positions_history.numpy()  # [T, N, 3]
            vel = res.velocities_history.numpy()
            linestyle = "--" if "Transformer" in res.integrator_name else "-"
            alpha = 0.9 if ("Yoshida" in res.integrator_name or "Transformer" in res.integrator_name) else 0.7

            # Graficar cuerpo 1 en el plano orbital XY
            ax_orb.plot(
                pos[:, 0, 0],
                pos[:, 0, 1],
                label=res.integrator_name,
                color=color,
                linestyle=linestyle,
                linewidth=1.5,
                alpha=alpha,
            )
            # Retrato de fase (q_x vs p_x) del cuerpo 1
            ax_phase.plot(
                pos[:, 0, 0],
                vel[:, 0, 0],
                label=res.integrator_name,
                color=color,
                linestyle=linestyle,
                linewidth=1.4,
                alpha=alpha,
            )

        ax_orb.set_title("A) Órbita Coreográfica de 3 Cuerpos (Plano $q_x - q_y$)")
        ax_orb.set_xlabel("Posición $q_x$")
        ax_orb.set_ylabel("Posición $q_y$")
        ax_orb.grid(True, linestyle=":", alpha=0.6)
        ax_orb.legend(loc="upper right")

        ax_phase.set_title("B) Retrato en el Espacio de Fases ($q_x$ vs $p_x$)")
        ax_phase.set_xlabel("Coordenada Generalizada $q_x$")
        ax_phase.set_ylabel("Momento Conjugado $p_x$")
        ax_phase.grid(True, linestyle=":", alpha=0.6)
        ax_phase.legend(loc="upper right")

        fig.tight_layout()
        out_path = self.output_dir / "fig1_orbitas_y_espacio_fases.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_conservation_invariants(self, results: List[SimulationResult]) -> Path:
        """
        Figura 2: Deriva Relativa del Hamiltoniano |Delta E / E_0| en escala logarítmica
        y evolución de la Energía Total H(t).
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        colors = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"]

        ax_drift, ax_energy = axes[0], axes[1]
        for idx, res in enumerate(results):
            color = colors[idx % len(colors)]
            t_arr = res.times.numpy()
            drift = np.maximum(res.relative_energy_drift.numpy(), 1e-16)
            energy = res.energy_history.numpy()

            ax_drift.semilogy(
                t_arr,
                drift,
                label=res.integrator_name,
                color=color,
                linewidth=1.6,
            )
            ax_energy.plot(
                t_arr,
                energy,
                label=res.integrator_name,
                color=color,
                linewidth=1.6,
            )

        ax_drift.set_title(r"A) Deriva Energética Relativa $|\Delta H(t) / H_0|$ (Escala Log)")
        ax_drift.set_xlabel("Tiempo Físico $t$")
        ax_drift.set_ylabel(r"Error Relativo $|\Delta E / E_0|$")
        ax_drift.grid(True, which="both", linestyle=":", alpha=0.6)
        ax_drift.legend(loc="best")

        ax_energy.set_title(r"B) Evolución del Hamiltoniano Total $H(\mathbf{q}, \mathbf{p}) = T + V$")
        ax_energy.set_xlabel("Tiempo Físico $t$")
        ax_energy.set_ylabel("Energía Total $H(t)$")
        ax_energy.grid(True, linestyle=":", alpha=0.6)
        ax_energy.legend(loc="best")

        fig.tight_layout()
        out_path = self.output_dir / "fig2_conservacion_hamiltoniano.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_soap_and_gpu_scaling(
        self,
        training_logs: List[Dict[str, float]],
        scaling_records: List[Dict[str, float]],
    ) -> Path:
        """
        Figura 3: Convergencia del Optimizador de 2.º Orden SOAP + Escalabilidad GPU vs CPU (Speedup y GFLOPS).
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        ax_train, ax_scale = axes[0], axes[1]

        epochs = [row["epoch"] for row in training_logs]
        pos_mse = [max(row["pos_mse"], 1e-12) for row in training_logs]
        vel_mse = [max(row["vel_mse"], 1e-12) for row in training_logs]
        ham_mse = [max(row["hamiltonian_mse"], 1e-12) for row in training_logs]

        ax_train.semilogy(epochs, pos_mse, label="MSE Posición $\\mathcal{L}_q$", color="#2980b9", linewidth=1.6)
        ax_train.semilogy(epochs, vel_mse, label="MSE Velocidad $\\mathcal{L}_v$", color="#27ae60", linewidth=1.6)
        ax_train.semilogy(epochs, ham_mse, label="Residuo Hamiltoniano $\\mathcal{L}_H$", color="#8e44ad", linewidth=1.6)
        ax_train.set_title("A) Convergencia del Transformer con Optimizador SOAP")
        ax_train.set_xlabel("Época de Entrenamiento")
        ax_train.set_ylabel("Pérdida Física (Escala Log)")
        ax_train.grid(True, which="both", linestyle=":", alpha=0.6)
        ax_train.legend(loc="upper right")

        n_vals = [int(r["num_bodies"]) for r in scaling_records]
        speedups = [r["speedup_gpu_vs_cpu"] for r in scaling_records]
        gflops_gpu = [r["gpu_gflops"] for r in scaling_records]

        color_sp = "#d35400"
        color_gf = "#16a085"
        ax_scale.plot(n_vals, speedups, marker="o", color=color_sp, linewidth=2.0, label="Speedup GPU vs CPU ($\\times$)")
        ax_scale.set_xscale("log", base=2)
        ax_scale.set_title("B) Escalabilidad en GPU (RTX 4050) con Arquitectura Pipeline-Farm")
        ax_scale.set_xlabel("Número de Cuerpos $N$ (Complejidad $\\mathcal{O}(N^2)$)")
        ax_scale.set_ylabel("Factor de Aceleración Speedup ($\\times$)", color=color_sp)
        ax_scale.tick_params(axis="y", labelcolor=color_sp)
        ax_scale.grid(True, which="both", linestyle=":", alpha=0.6)

        ax_gf = ax_scale.twinx()
        ax_gf.plot(n_vals, gflops_gpu, marker="s", linestyle="--", color=color_gf, linewidth=1.8, label="Rendimiento GPU (GFLOPS)")
        ax_gf.set_ylabel("Rendimiento Computacional (GFLOPS)", color=color_gf)
        ax_gf.tick_params(axis="y", labelcolor=color_gf)

        fig.tight_layout()
        out_path = self.output_dir / "fig3_optimizador_soap_y_escalabilidad_gpu.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_optimizer_and_model_ablation(
        self,
        optimizer_curves: Dict[str, List[Dict[str, float]]],
        model_ablation_records: List[Dict[str, float | str]],
    ) -> Path:
        """
        Figura 4: Estudio de Ablación de Optimizadores (AdamW vs Muon vs SOAP vs SOAP-Muon)
        y Comparativa de Conservación Física entre 4 Arquitecturas Neuronales.
        """
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
        ax_opt, ax_mod = axes[0], axes[1]

        opt_colors = {
            "AdamW": "#7f8c8d",
            "Muon": "#e67e22",
            "SOAP": "#2980b9",
            "SOAP-Muon": "#27ae60",
        }
        opt_styles = {
            "AdamW": ":",
            "Muon": "-.",
            "SOAP": "--",
            "SOAP-Muon": "-",
        }
        for opt_name, logs in optimizer_curves.items():
            epochs = [row["epoch"] for row in logs]
            pos_mse = [max(row["pos_mse"], 1e-14) for row in logs]
            ax_opt.semilogy(
                epochs,
                pos_mse,
                label=opt_name,
                color=opt_colors.get(opt_name, "#34495e"),
                linestyle=opt_styles.get(opt_name, "-"),
                linewidth=2.0,
            )

        ax_opt.set_title("A) Ablación de Optimizadores (MSE Posición $\\mathcal{L}_q$)")
        ax_opt.set_xlabel("Época de Entrenamiento")
        ax_opt.set_ylabel("Error Cuadrático Medio $\\mathcal{L}_q$ (Escala Log)")
        ax_opt.grid(True, which="both", linestyle=":", alpha=0.6)
        ax_opt.legend(loc="upper right")

        # Panel B: Barras comparativas de Deriva de Energía y Momento Angular en Rollout
        names = [str(r["name"]) for r in model_ablation_records]
        e_drifts = [max(float(r["max_energy_drift"]), 1e-16) for r in model_ablation_records]
        l_drifts = [max(float(r["max_angular_drift"]), 1e-16) for r in model_ablation_records]

        x_pos = np.arange(len(names))
        width = 0.36
        ax_mod.bar(x_pos - width / 2, e_drifts, width, label=r"Deriva Máx. Energía $|\Delta E/E_0|$", color="#c0392b", alpha=0.88)
        ax_mod.bar(x_pos + width / 2, l_drifts, width, label=r"Deriva Máx. Momento Angular $|\Delta \mathbf{L}|$", color="#2980b9", alpha=0.88)
        ax_mod.set_yscale("log")
        ax_mod.set_ylim(1e-16, 1e1)
        ax_mod.set_xticks(x_pos)
        ax_mod.set_xticklabels(names, rotation=14, ha="right", fontsize=8.5)
        ax_mod.set_title("B) Ablación de Arquitecturas: Conservación de Noether")
        ax_mod.set_ylabel("Deriva Máxima Acumulada (Escala Log)")
        ax_mod.grid(True, which="both", axis="y", linestyle=":", alpha=0.6)
        ax_mod.legend(loc="upper right")

        fig.tight_layout()
        out_path = self.output_dir / "fig4_ablacion_optimizadores_y_modelos.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_fractal_basin_and_ftle(self, basin_result) -> Path:
        """
        Figura 5: Cuencas Fractales de Estabilidad/Escape en 3 Cuerpos y Mapa del Exponente
        de Lyapunov de Tiempo Finito (FTLE) computado en paralelo sobre GPU.
        """
        from matplotlib.colors import ListedColormap

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
        ax_basin, ax_ftle = axes[0], axes[1]

        extent = [
            float(basin_result.dvx_axis[0]),
            float(basin_result.dvx_axis[-1]),
            float(basin_result.dvy_axis[0]),
            float(basin_result.dvy_axis[-1]),
        ]

        # Colores discretos para cuencas: 0=Acotado (Azul oscuro), 1=Escape C1, 2=Escape C2, 3=Escape C3
        cmap_basin = ListedColormap(["#0b132b", "#e74c3c", "#2ecc71", "#f1c40f"])
        im1 = ax_basin.imshow(
            basin_result.escape_body_map,
            origin="lower",
            extent=extent,
            cmap=cmap_basin,
            vmin=-0.5,
            vmax=3.5,
            interpolation="nearest",
        )
        cbar1 = fig.colorbar(im1, ax=ax_basin, ticks=[0, 1, 2, 3], fraction=0.046, pad=0.04)
        cbar1.ax.set_yticklabels(["Acotado", "Escape $m_1$", "Escape $m_2$", "Escape $m_3$"], fontsize=8)
        ax_basin.set_title(
            f"A) Cuencas Fractales de Escape ($D_0 = {basin_result.fractal_dimension_d0:.3f}$, $R^2 = {basin_result.fractal_fit_r2:.3f}$)"
        )
        ax_basin.set_xlabel(r"Perturbación de Velocidad $\delta v_{x,3}$")
        ax_basin.set_ylabel(r"Perturbación de Velocidad $\delta v_{y,3}$")

        im2 = ax_ftle.imshow(
            basin_result.ftle_map,
            origin="lower",
            extent=extent,
            cmap="inferno",
            interpolation="bilinear",
        )
        cbar2 = fig.colorbar(im2, ax=ax_ftle, fraction=0.046, pad=0.04)
        cbar2.set_label(r"Exponente de Lyapunov $\lambda_{\mathrm{FTLE}}$")
        ax_ftle.set_title(f"B) Mapa de Caos FTLE ({basin_result.total_universes:,} Universos en GPU)")
        ax_ftle.set_xlabel(r"Perturbación de Velocidad $\delta v_{x,3}$")
        ax_ftle.set_ylabel(r"Perturbación de Velocidad $\delta v_{y,3}$")

        fig.tight_layout()
        out_path = self.output_dir / "fig5_cuencas_fractales_y_lyapunov.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_vit_chaos_attention(
        self,
        sample_images: np.ndarray,
        sample_heatmaps: np.ndarray,
        true_labels: List[str],
        pred_labels: List[str],
        confidences: List[float],
    ) -> Path:
        """
        Figura 6: Diagnóstico Visual mediante Hybrid CNN-ViT (estilo Poincaré Vision Transformer)
        mostrando retratos de fase de entrada y mapas de Attention Rollout por régimen físico.
        """
        n_cols = len(true_labels)
        fig, axes = plt.subplots(2, n_cols, figsize=(4.3 * n_cols, 7.2))

        for col in range(n_cols):
            # Imagen RGB multicanal [3, H, W] -> [H, W, 3]
            rgb = np.transpose(sample_images[col], (1, 2, 0))
            rgb = np.clip(rgb, 0.0, 1.0)
            heat = sample_heatmaps[col]

            ax_top = axes[0, col]
            ax_top.imshow(rgb, origin="lower")
            ax_top.set_title(f"Entrada Real:\n{true_labels[col]}", fontsize=9.5, fontweight="bold")
            ax_top.set_xticks([])
            ax_top.set_yticks([])

            ax_bot = axes[1, col]
            ax_bot.imshow(rgb, origin="lower", alpha=0.55)
            im = ax_bot.imshow(heat, origin="lower", cmap="jet", alpha=0.58)
            ax_bot.set_title(
                f"ViT Attention Rollout\nPred: {pred_labels[col]} ({confidences[col]*100:.1f}%)",
                fontsize=9.0,
            )
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])

        fig.suptitle(
            "Diagnóstico Visual de Estabilidad Orbital y Caos con Arquitectura Híbrida CNN–ViT",
            fontsize=12,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout()
        out_path = self.output_dir / "fig6_vision_transformer_atencion_caos.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path
