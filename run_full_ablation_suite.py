"""
Suite Completa de Experimentación, Estudios de Ablación, Caos Fractal y Visión por Computadora.
Ejecuta los 6 experimentos cuantitativos sobre GPU NVIDIA CUDA y exporta:
  - Checkpoints entrenados en 0_PROYECTO/checkpoints/ para el visualizador interactivo PySide6.
  - Caché de cuencas fractales FTLE en 0_PROYECTO/results/fractal_basin.npz.
  - 6 figuras científicas de 300 DPI en results/figures/ e informe/figures/.
  - Reporte consolidado con todas las tablas en results/REPORTE_ABLACIONES_COMPLETO.md.

Uso:
    python3 0_PROYECTO/run_full_ablation_suite.py
"""

from pathlib import Path
import shutil
import time
from typing import Dict, List
import math
import numpy as np
import torch

from src.core.config import SimulationConfig, TransformerConfig, OptimizerConfig, PipelineConfig
from src.physics.gravity_kernel import DirectGravityKernel
from src.physics.invariants import HamiltonianAuditor
from src.physics.initial_conditions import InitialConditionFactory
from src.physics.chaos_fractals import ChaosFractalAnalyzer
from src.integrators.euler import EulerCromerIntegrator
from src.integrators.runge_kutta import RK4Integrator
from src.integrators.symplectic import VelocityVerletIntegrator, Yoshida4Integrator
from src.models.baselines import MLPBaselineOperator, VanillaTransformerOperator
from src.models.transformer import SymplecticTransformerOperator, SurrogateTransformerIntegrator
from src.models.equivariant_transformer import EquivariantSymplecticTransformer
from src.optimization.losses import SelfAdaptivePhysicsLoss
from src.optimization.soap_optimizer import SurrogateTrainer
from src.pipeline.pipeline_farm import PipelineFarmEngine, SimulationResult
from src.vision.phase_vit import (
    REGIME_LABELS,
    BaselinePhaseCNN,
    HybridCNNViTChaosMonitor,
    PhaseVisionDatasetGenerator,
    train_and_evaluate_vision_model,
)
from src.visualization.plotter import ScientificPlotter
from run_benchmark_pipeline import run_gpu_scalability_sweep


def measure_so3_equivariance_error(
    model: torch.nn.Module,
    hq_sample: torch.Tensor,
    hv_sample: torch.Tensor,
    m_sample: torch.Tensor,
) -> float:
    """Cuantifica el error de equivariancia rotacional ||f(R q, R v) - R f(q, v)||_inf."""
    model.eval()
    dev, dt = hq_sample.device, hq_sample.dtype
    th, ph = 0.65, 0.45
    rz = torch.tensor(
        [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]],
        device=dev,
        dtype=dt,
    )
    rx = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ph), -math.sin(ph)], [0.0, math.sin(ph), math.cos(ph)]],
        device=dev,
        dtype=dt,
    )
    rot = rx @ rz
    with torch.no_grad():
        q1, v1 = model(hq_sample, hv_sample, m_sample, enforce_energy_manifold=False)
        hq_r = torch.einsum("ij,bsnj->bsni", rot, hq_sample)
        hv_r = torch.einsum("ij,bsnj->bsni", rot, hv_sample)
        q2, v2 = model(hq_r, hv_r, m_sample, enforce_energy_manifold=False)
        q_exp = torch.einsum("ij,bnj->bni", rot, q1)
        v_exp = torch.einsum("ij,bnj->bni", rot, v1)
        err = max(
            float(torch.max(torch.abs(q2 - q_exp)).item()),
            float(torch.max(torch.abs(v2 - v_exp)).item()),
        )
    return err


def compute_rollout_rmse(sim_res: SimulationResult, ref_res: SimulationResult) -> float:
    """Calcula el error RMSE espacial interpolando a instantes comunes de la referencia Yoshida4."""
    t_sim = sim_res.times.numpy()
    p_sim = sim_res.positions_history.numpy()  # [T, N, 3]
    t_ref = ref_res.times.numpy()
    p_ref = ref_res.positions_history.numpy()

    # Muestrear sobre 60 instantes comunes dentro del rango compartido
    t_max = min(float(t_sim[-1]), float(t_ref[-1]))
    grid_t = np.linspace(0.0, t_max, 60)
    sq_errs = []
    for n in range(p_sim.shape[1]):
        for d in range(3):
            sim_interp = np.interp(grid_t, t_sim, p_sim[:, n, d])
            ref_interp = np.interp(grid_t, t_ref, p_ref[:, n, d])
            sq_errs.append(np.mean((sim_interp - ref_interp) ** 2))
    return float(np.sqrt(np.mean(sq_errs)))


def main() -> None:
    torch.manual_seed(2026)
    np.random.seed(2026)

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = results_dir / "figures"
    informe_figs_dir = base_dir / "informe" / "figures"
    ckpt_dir = base_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    informe_figs_dir.mkdir(parents=True, exist_ok=True)

    sim_cfg = SimulationConfig(dt=0.003, num_steps=6000)
    trans_cfg = TransformerConfig(
        d_model=96,
        n_heads=4,
        n_layers=3,
        d_ff=192,
        seq_history=4,
        macro_step_jump=10,
        use_gravity_bias=True,
        use_manifold_projection=True,
    )
    pipe_cfg = PipelineConfig(num_cuda_streams=4, record_interval=20)
    macro_dt = sim_cfg.dt * trans_cfg.macro_step_jump  # 0.03

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=====================================================================")
    print(f"SUITE DE ABLACIÓN INTEGRAL EN GPU: {gpu_name}")
    print(f"=====================================================================")

    kernel = DirectGravityKernel(g_const=sim_cfg.g_const, softening=sim_cfg.softening)
    auditor = HamiltonianAuditor(force_kernel=kernel)
    engine = PipelineFarmEngine(config=pipe_cfg, auditor=auditor)

    euler_cromer = EulerCromerIntegrator(kernel)
    verlet = VelocityVerletIntegrator(kernel)
    rk4 = RK4Integrator(kernel)
    yoshida4 = Yoshida4Integrator(kernel)

    # ------------------------------------------------------------------
    # 1. GENERACIÓN DEL DATASET DE ENTRENAMIENTO EN GPU
    # ------------------------------------------------------------------
    print("[1/6] Generando dataset físico de alta precisión con Yoshida 4.º Orden...")
    train_init = InitialConditionFactory.create_perturbed_figure8_batch(
        batch_size=16, noise_scale=0.004, device=sim_cfg.device, dtype=sim_cfg.dtype, seed=42
    )
    hq, hv, tq, tv, m = engine.generate_training_dataset(
        reference_integrator=yoshida4,
        initial_batch_state=train_init,
        dt=sim_cfg.dt,
        total_fine_steps=2200,
        seq_history=trans_cfg.seq_history,
        macro_step_jump=trans_cfg.macro_step_jump,
    )
    print(f"      Dataset CUDA: {hq.shape[0]} muestras espacio-temporales.")

    # ------------------------------------------------------------------
    # 2. ABLACIÓN DE OPTIMIZADORES (AdamW vs Muon vs SOAP vs SOAP-Muon)
    # ------------------------------------------------------------------
    print("[2/6] Ejecutando Ablación de Optimizadores (AdamW, Muon, SOAP, SOAP-Muon)...")
    opt_specs = [
        ("AdamW", "adamw", 2.0e-3),
        ("Muon", "muon", 2.0e-3),
        ("SOAP", "soap", 2.0e-3),
        ("SOAP-Muon", "soap_muon", 2.0e-3),
    ]
    optimizer_curves: Dict[str, List[Dict[str, float]]] = {}
    optimizer_summary: List[Dict[str, float | str]] = []
    best_e3_model: EquivariantSymplecticTransformer | None = None

    ablation_epochs = 45
    for label, opt_key, lr_val in opt_specs:
        torch.manual_seed(2026)
        model_opt = EquivariantSymplecticTransformer(
            config=trans_cfg, force_kernel=kernel, macro_dt=macro_dt
        ).to(device=sim_cfg.device, dtype=sim_cfg.dtype)
        loss_fn = SelfAdaptivePhysicsLoss(auditor=auditor, use_self_adaptive=True).to(
            device=sim_cfg.device, dtype=sim_cfg.dtype
        )
        cfg_opt = OptimizerConfig(lr=lr_val, epochs=ablation_epochs, batch_size=64, precondition_frequency=5)
        trainer = SurrogateTrainer(model=model_opt, loss_fn=loss_fn, config=cfg_opt, optimizer_name=opt_key)

        t0 = time.perf_counter()
        logs = trainer.train_model(hq, hv, tq, tv, m)
        train_sec = time.perf_counter() - t0

        optimizer_curves[label] = logs
        optimizer_summary.append(
            {
                "optimizer": label,
                "pos_mse": logs[-1]["pos_mse"],
                "vel_mse": logs[-1]["vel_mse"],
                "hamiltonian_mse": logs[-1]["hamiltonian_mse"],
                "angular_mse": logs[-1]["angular_mse"],
                "train_time_s": train_sec,
            }
        )
        print(
            f"      {label:10s} | L_q={logs[-1]['pos_mse']:.3e} | L_H={logs[-1]['hamiltonian_mse']:.3e} | t={train_sec:.1f}s"
        )
        if opt_key == "soap_muon":
            best_e3_model = model_opt

    assert best_e3_model is not None
    # Guardar checkpoint del modelo campeón E(3)-Equivariant Symplectic Transformer
    torch.save(best_e3_model.state_dict(), ckpt_dir / "e3_symplectic_transformer.pt")

    # ------------------------------------------------------------------
    # 3. ABLACIÓN DE ARQUITECTURAS NEURONALES + INTEGRADORES CLÁSICOS
    # ------------------------------------------------------------------
    print("[3/6] Ejecutando Ablación de 4 Arquitecturas Neuronales + Integradores Clásicos...")
    fig8_state = InitialConditionFactory.create_figure8_three_body(device=sim_cfg.device, dtype=sim_cfg.dtype)
    bench_dt = 0.015
    bench_steps = 1200  # t_max = 18.0
    macro_steps = int((bench_dt * bench_steps) / macro_dt)  # 600 macro-pasos

    res_ec = engine.execute_task(euler_cromer, fig8_state, dt=bench_dt, num_steps=bench_steps, record_interval=10, stream_idx=0)
    res_vv = engine.execute_task(verlet, fig8_state, dt=bench_dt, num_steps=bench_steps, record_interval=10, stream_idx=1)
    res_rk4 = engine.execute_task(rk4, fig8_state, dt=bench_dt, num_steps=bench_steps, record_interval=10, stream_idx=2)
    res_yo4 = engine.execute_task(yoshida4, fig8_state, dt=bench_dt, num_steps=bench_steps, record_interval=10, stream_idx=3)

    # Entrenar los 3 modelos de comparación con el mismo optimizador SOAP-Muon (45 épocas)
    arch_specs = [
        ("MLP Caja Negra", MLPBaselineOperator(trans_cfg, num_bodies=3, macro_dt=macro_dt), False),
        ("Vanilla Transformer", VanillaTransformerOperator(trans_cfg, macro_dt=macro_dt), False),
        ("Symplectic Trans. v1", SymplecticTransformerOperator(trans_cfg, force_kernel=kernel, macro_dt=macro_dt), True),
        ("E(3)-Symp. Trans. (Prop.)", best_e3_model, True),
    ]

    model_ablation_records: List[Dict[str, float | str]] = []
    res_e3_trans: SimulationResult | None = None

    for arch_name, arch_model, is_symp in arch_specs:
        arch_model = arch_model.to(device=sim_cfg.device, dtype=sim_cfg.dtype)
        if arch_model is not best_e3_model:
            torch.manual_seed(2026)
            loss_fn = SelfAdaptivePhysicsLoss(auditor=auditor, use_self_adaptive=True).to(
                device=sim_cfg.device, dtype=sim_cfg.dtype
            )
            cfg_arch = OptimizerConfig(lr=2.0e-3, epochs=ablation_epochs, batch_size=64, precondition_frequency=5)
            trainer = SurrogateTrainer(model=arch_model, loss_fn=loss_fn, config=cfg_arch, optimizer_name="soap_muon")
            logs_a = trainer.train_model(hq, hv, tq, tv, m)
            final_lq = logs_a[-1]["pos_mse"]
        else:
            final_lq = optimizer_curves["SOAP-Muon"][-1]["pos_mse"]

        surrogate_wrap = SurrogateTransformerIntegrator(
            model=arch_model,
            warmup_integrator=yoshida4,
            auditor=auditor,
            macro_step_jump=trans_cfg.macro_step_jump,
            custom_name=arch_name,
            symplectic_flag=is_symp,
        )
        res_a = engine.execute_task(
            surrogate_wrap, fig8_state, dt=sim_cfg.dt, num_steps=macro_steps, record_interval=2, stream_idx=0
        )
        if arch_model is best_e3_model:
            res_e3_trans = res_a

        so3_err = measure_so3_equivariance_error(arch_model, hq[:4], hv[:4], m[:4])
        rmse_rollout = compute_rollout_rmse(res_a, res_yo4)
        max_e = float(torch.max(res_a.relative_energy_drift).item())
        max_l = float(torch.max(res_a.angular_momentum_drift).item())

        model_ablation_records.append(
            {
                "name": arch_name,
                "train_pos_mse": final_lq,
                "rollout_rmse": rmse_rollout,
                "max_energy_drift": max_e,
                "max_angular_drift": max_l,
                "so3_equiv_error": so3_err,
                "elapsed_ms": res_a.elapsed_ms,
                "params": float(sum(p.numel() for p in arch_model.parameters())),
            }
        )
        print(
            f"      {arch_name:26s} | RMSE={rmse_rollout:.3e} | |dE/E0|={max_e:.2e} | |dL|={max_l:.2e} | SO(3)={so3_err:.2e}"
        )

    assert res_e3_trans is not None
    sim_results = [res_ec, res_vv, res_rk4, res_yo4, res_e3_trans]

    # ------------------------------------------------------------------
    # 4. CAOS FRACTAL Y EXPONENTE DE LYAPUNOV FTLE EN GPU (9,216 UNIVERSOS)
    # ------------------------------------------------------------------
    print("[4/6] Calculando Mapa Fractal de Cuencas de Escape y FTLE (96x96 = 9,216 universos en GPU)...")
    basin_res = ChaosFractalAnalyzer.compute_fractal_stability_basin(
        integrator=yoshida4,
        grid_size=96,
        dv_range=0.28,
        dt=0.02,
        num_steps=320,
        escape_radius=3.2,
        chunk_size=1024,
        device=sim_cfg.device,
        dtype=torch.float32,
    )
    np.savez_compressed(
        results_dir / "fractal_basin.npz",
        ftle_map=basin_res.ftle_map,
        escape_body_map=basin_res.escape_body_map,
        escape_time_map=basin_res.escape_time_map,
        dv_range=float(basin_res.dvx_axis[-1]),
        d0=basin_res.fractal_dimension_d0,
        r2=basin_res.fractal_fit_r2,
    )
    print(
        f"      9,216 universos simulados en {basin_res.elapsed_ms:.1f} ms | "
        f"Dimensión Fractal D0 = {basin_res.fractal_dimension_d0:.3f} (R^2 = {basin_res.fractal_fit_r2:.3f})"
    )

    # ------------------------------------------------------------------
    # 5. VISIÓN POR COMPUTADORA: Baseline CNN vs Hybrid CNN-ViT Chaos Monitor
    # ------------------------------------------------------------------
    print("[5/6] Generando dataset visual de mapas de fase y comparando Baseline CNN vs Hybrid CNN-ViT...")
    x_vis, y_vis = PhaseVisionDatasetGenerator.generate(
        force_kernel=kernel,
        auditor=auditor,
        samples_per_class=120,
        img_size=64,
        device=sim_cfg.device,
        seed=2026,
    )
    split = int(0.8 * x_vis.shape[0])
    x_tr, y_tr = x_vis[:split], y_vis[:split]
    x_va, y_va = x_vis[split:], y_vis[split:]

    torch.manual_seed(2026)
    cnn_model = BaselinePhaseCNN(in_channels=3, num_classes=3).to(sim_cfg.device)
    cnn_metrics = train_and_evaluate_vision_model(cnn_model, x_tr, y_tr, x_va, y_va, epochs=35)

    torch.manual_seed(2026)
    vit_model = HybridCNNViTChaosMonitor(in_channels=3, num_classes=3, embed_dim=96, num_heads=4, depth=3).to(
        sim_cfg.device
    )
    vit_metrics = train_and_evaluate_vision_model(vit_model, x_tr, y_tr, x_va, y_va, epochs=35)
    torch.save(vit_model.state_dict(), ckpt_dir / "hybrid_cnn_vit_chaos.pt")

    print(
        f"      Baseline CNN     | Acc={cnn_metrics['accuracy']*100:.2f}% | F1={cnn_metrics['macro_f1']*100:.2f}% | {cnn_metrics['latency_ms_per_frame']:.3f} ms/img"
    )
    print(
        f"      Hybrid CNN-ViT   | Acc={vit_metrics['accuracy']*100:.2f}% | F1={vit_metrics['macro_f1']*100:.2f}% | {vit_metrics['latency_ms_per_frame']:.3f} ms/img"
    )

    # Seleccionar 1 ejemplo de validación por cada clase (0, 1, 2) para Figura 6 (Attention Rollout)
    sample_imgs, sample_heats, true_lbls, pred_lbls, confs = [], [], [], [], []
    for cls_id in range(3):
        idxs = torch.where(y_va == cls_id)[0]
        pick = int(idxs[0].item())
        x_one = x_va[pick : pick + 1]
        _, probs_one, heat_one = vit_model.predict_with_attention_map(x_one)
        pred_id = int(torch.argmax(probs_one[0]).item())
        sample_imgs.append(x_one[0].cpu().numpy())
        sample_heats.append(heat_one[0])
        true_lbls.append(REGIME_LABELS[cls_id])
        pred_lbls.append(REGIME_LABELS[pred_id])
        confs.append(float(probs_one[0, pred_id].item()))

    # ------------------------------------------------------------------
    # 6. ESCALABILIDAD HPC GPU vs CPU + GENERACIÓN DE LAS 6 FIGURAS Y REPORTE
    # ------------------------------------------------------------------
    print("[6/6] Ejecutando barrido de escalabilidad HPC (N=16..2048) y exportando 6 figuras (300 DPI)...")
    scaling_records = run_gpu_scalability_sweep(
        auditor=auditor,
        n_bodies_list=[16, 64, 128, 256, 512, 1024, 2048],
        steps_per_run=30,
        dt=0.002,
    )

    plotter = ScientificPlotter(output_dir=figures_dir)
    figs = [
        plotter.plot_orbits_and_phase_space(sim_results),
        plotter.plot_conservation_invariants(sim_results),
        plotter.plot_soap_and_gpu_scaling(optimizer_curves["SOAP-Muon"], scaling_records),
        plotter.plot_optimizer_and_model_ablation(optimizer_curves, model_ablation_records),
        plotter.plot_fractal_basin_and_ftle(basin_res),
        plotter.plot_vit_chaos_attention(np.stack(sample_imgs), np.stack(sample_heats), true_lbls, pred_lbls, confs),
    ]
    for fp in figs:
        shutil.copy2(fp, informe_figs_dir / fp.name)

    # Escribir reporte markdown consolidado con todas las tablas
    lines = [
        "# Reporte Consolidado de Ablaciones, Caos Fractal y Visión por Computadora",
        "",
        f"**GPU de Experimentación:** `{gpu_name}`  ",
        "",
        "## Tabla 1. Integradores Clásicos vs. Operador E(3)-Equivariante Simpléctico ($t \\in [0, 18.0]$)",
        "",
        "| Método / Operador | Simpléctico | Orden | Deriva Media $|\\Delta E/E_0|$ | Deriva Máx. $|\\Delta E/E_0|$ | Deriva Máx. $|\\Delta \\mathbf{L}|$ | Tiempo (ms) | Pasos |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in sim_results:
        lines.append(
            f"| **{r.integrator_name}** | {'Sí' if r.is_symplectic else 'No'} | {r.order} | "
            f"`{float(torch.mean(r.relative_energy_drift).item()):.3e}` | "
            f"`{float(torch.max(r.relative_energy_drift).item()):.3e}` | "
            f"`{float(torch.max(r.angular_momentum_drift).item()):.3e}` | "
            f"`{r.elapsed_ms:.2f}` | `{r.steps_executed}` |"
        )

    lines.extend(
        [
            "",
            "## Tabla 2. Ablación de Optimizadores (45 Épocas sobre `EquivariantSymplecticTransformer`)",
            "",
            "| Optimizador | Referencia Base | MSE Posición $\\mathcal{L}_q$ | MSE Velocidad $\\mathcal{L}_v$ | Residuo Hamiltoniano $\\mathcal{L}_H$ | Residuo Angular $\\mathcal{L}_L$ | Tiempo (s) |",
            "|---|---|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    opt_refs = {
        "AdamW": "Loshchilov & Hutter (2019)",
        "Muon": "Jordan (2024) — Newton-Schulz",
        "SOAP": "Vyas et al. (ICLR 2025)",
        "SOAP-Muon": "Harari et al. (2026) — Híbrido Propuesto",
    }
    for row in optimizer_summary:
        name = str(row["optimizer"])
        lines.append(
            f"| **{name}** | {opt_refs[name]} | `{row['pos_mse']:.3e}` | `{row['vel_mse']:.3e}` | "
            f"`{row['hamiltonian_mse']:.3e}` | `{row['angular_mse']:.3e}` | `{row['train_time_s']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## Tabla 3. Ablación de Arquitecturas Neuronales (Rollout 600 Macro-Pasos, $t \\in [0, 18.0]$)",
            "",
            "| Arquitectura | Parámetros | MSE Entren. $\\mathcal{L}_q$ | RMSE Rollout vs Yoshida4 | Deriva Máx. $|\\Delta E/E_0|$ | Deriva Máx. $|\\Delta \\mathbf{L}|$ | Error Equiv. $SO(3)$ |",
            "|---|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    for row in model_ablation_records:
        lines.append(
            f"| **{row['name']}** | `{int(row['params']):,}` | `{row['train_pos_mse']:.3e}` | "
            f"`{row['rollout_rmse']:.3e}` | `{row['max_energy_drift']:.3e}` | "
            f"`{row['max_angular_drift']:.3e}` | `{row['so3_equiv_error']:.3e}` |"
        )

    lines.extend(
        [
            "",
            "## Tabla 4. Análisis de Caos Determinista y Geometría Fractal en GPU (3 Cuerpos)",
            "",
            f"- **Universos simulados en paralelo (GPU):** `{basin_res.total_universes:,}` ($96 \\times 96$)",
            f"- **Tiempo total de simulación GPU:** `{basin_res.elapsed_ms:.2f} ms`",
            f"- **Dimensión Fractal de Frontera (Box-Counting $D_0$):** `{basin_res.fractal_dimension_d0:.4f}` ($R^2 = {basin_res.fractal_fit_r2:.4f}$)",
            f"- **FTLE medio / máximo:** `{float(np.mean(basin_res.ftle_map)):.4f}` / `{float(np.max(basin_res.ftle_map)):.4f}`",
            f"- **Fracción de órbitas acotadas vs. escape:** `{float(np.mean(basin_res.escape_body_map == 0)*100):.2f}%` acotadas / `{float(np.mean(basin_res.escape_body_map > 0)*100):.2f}%` escape",
            "",
            "## Tabla 5. Diagnóstico Visual de Regímenes Físicos: Baseline CNN vs. Hybrid CNN-ViT",
            "",
            "| Modelo de Visión | Parámetros | Accuracy (%) | Macro-F1 (%) | Latencia GPU (ms/frame) | Interpretabilidad |",
            "|---|:---:|:---:|:---:|:---:|:---:|",
            f"| **Baseline Phase CNN** | `{int(cnn_metrics['num_params']):,}` | `{cnn_metrics['accuracy']*100:.2f}%` | `{cnn_metrics['macro_f1']*100:.2f}%` | `{cnn_metrics['latency_ms_per_frame']:.4f}` | Ninguna (caja negra) |",
            f"| **Hybrid CNN-ViT (Propuesto)** | `{int(vit_metrics['num_params']):,}` | `{vit_metrics['accuracy']*100:.2f}%` | `{vit_metrics['macro_f1']*100:.2f}%` | `{vit_metrics['latency_ms_per_frame']:.4f}` | Attention Rollout 2D |",
            "",
            "## Tabla 6. Escalabilidad HPC en GPU (Cúmulo de Plummer $O(N^2)$, Lote $B=4$)",
            "",
            "| Cuerpos ($N$) | Interacciones ($B\\cdot N^2$) | CPU (ms) | GPU RTX 4050 (ms) | Speedup | GFLOPS |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    for rec in scaling_records:
        n_int = int(rec["num_bodies"])
        lines.append(
            f"| **{n_int}** | `{4*(n_int**2):,}` | `{rec['cpu_ms']:.2f}` | `{rec['gpu_ms']:.2f}` | "
            f"**`{rec['speedup_gpu_vs_cpu']:.2f}x`** | **`{rec['gpu_gflops']:.2f}`** |"
        )

    rep_path = results_dir / "REPORTE_ABLACIONES_COMPLETO.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nREPORTE COMPLETO GUARDADO EN: {rep_path}")


if __name__ == "__main__":
    main()
