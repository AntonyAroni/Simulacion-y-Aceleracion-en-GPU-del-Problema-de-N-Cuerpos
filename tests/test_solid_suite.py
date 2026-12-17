"""
Suite de Pruebas Unitarias y Verificación Física-Matemática (SOLID, Equivariancia E(3),
Optimizadores Matriciales SOAP-Muon, Geometría Fractal y Visión por Computadora CNN-ViT).

Ejecutar con:
    PYTHONPATH=0_PROYECTO python3 -m unittest discover -s 0_PROYECTO/tests -p "test_*.py" -v
"""

import math
import unittest
import numpy as np
import torch

from src.core.config import TransformerConfig, OptimizerConfig, PipelineConfig
from src.physics.gravity_kernel import DirectGravityKernel
from src.physics.invariants import HamiltonianAuditor
from src.physics.initial_conditions import InitialConditionFactory
from src.physics.chaos_fractals import ChaosFractalAnalyzer
from src.integrators.euler import EulerCromerIntegrator
from src.integrators.runge_kutta import RK4Integrator
from src.integrators.symplectic import Yoshida4Integrator
from src.models.transformer import SymplecticTransformerOperator, SurrogateTransformerIntegrator
from src.models.equivariant_transformer import EquivariantSymplecticTransformer
from src.optimization.losses import SelfAdaptivePhysicsLoss
from src.optimization.soap_optimizer import SurrogateTrainer
from src.optimization.muon_optimizer import newton_schulz_orthogonalize
from src.pipeline.pipeline_farm import PipelineFarmEngine
from src.vision.phase_vit import HybridCNNViTChaosMonitor, BaselinePhaseCNN


class TestPhysicsAndArchitectureSOLID(unittest.TestCase):
    """Pruebas de regresión física, contratos SOLID, equivariancia E(3) y aceleración CUDA."""

    def setUp(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float64
        self.kernel = DirectGravityKernel(g_const=1.0, softening=1e-4)
        self.auditor = HamiltonianAuditor(force_kernel=self.kernel)

    def test_newton_third_law_momentum_conservation(self) -> None:
        """Verifica que la suma neta de fuerzas internas es exactamente cero (3.ª Ley de Newton)."""
        state = InitialConditionFactory.create_figure8_three_body(device=self.device, dtype=self.dtype)
        acc = self.kernel.compute_acceleration(state.positions, state.masses)
        total_force = torch.sum(state.masses * acc, dim=1)
        self.assertLess(float(torch.max(torch.abs(total_force)).item()), 1e-13)

    def test_yoshida4_vs_euler_energy_conservation(self) -> None:
        """Verifica que el integrador simpléctico de Yoshida de 4.º orden conserva el Hamiltoniano."""
        state = InitialConditionFactory.create_figure8_three_body(device=self.device, dtype=self.dtype)
        euler_c = EulerCromerIntegrator(self.kernel)
        yoshida = Yoshida4Integrator(self.kernel)

        e0 = self.auditor.evaluate_invariants(state)["total_energy"]

        s_ec = state.clone()
        s_yo = state.clone()
        for _ in range(200):
            s_ec = euler_c.step(s_ec, dt=0.005)
            s_yo = yoshida.step(s_yo, dt=0.005)

        drift_ec = HamiltonianAuditor.compute_relative_drift(
            self.auditor.evaluate_invariants(s_ec)["total_energy"], e0
        )
        drift_yo = HamiltonianAuditor.compute_relative_drift(
            self.auditor.evaluate_invariants(s_yo)["total_energy"], e0
        )
        self.assertLess(float(drift_yo.item()), float(drift_ec.item()) * 1e-4)
        self.assertLess(float(drift_yo.item()), 1e-7)

    def test_e3_rotational_equivariance_and_exact_noether_invariants(self) -> None:
        """
        Verifica dos propiedades fundamentales de EquivariantSymplecticTransformer:
          1. Equivariancia exacta SO(3): f(R q, R v) = (R q', R v').
          2. Conservación simultánea de E_0 y L_0 en 3D a precisión de máquina (< 1e-12).
        """
        t_cfg = TransformerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, seq_history=4, macro_step_jump=5)
        model = EquivariantSymplecticTransformer(config=t_cfg, force_kernel=self.kernel, macro_dt=0.01).to(
            device=self.device, dtype=self.dtype
        )
        model.eval()

        yoshida = Yoshida4Integrator(self.kernel)
        fig8 = InitialConditionFactory.create_figure8_three_body(device=self.device, dtype=self.dtype)
        pos_list, vel_list = [fig8.positions], [fig8.velocities]
        cur = fig8
        for _ in range(3):
            cur = yoshida.step(cur, 0.01)
            pos_list.append(cur.positions)
            vel_list.append(cur.velocities)

        hq = torch.stack(pos_list, dim=1)  # [1, 4, 3, 3]
        hv = torch.stack(vel_list, dim=1)
        m = fig8.masses

        # Matriz de rotación arbitraria R in SO(3) (ejes Z y X combinados)
        th, ph = 0.73, 0.41
        rz = torch.tensor(
            [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]],
            device=self.device,
            dtype=self.dtype,
        )
        rx = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, math.cos(ph), -math.sin(ph)], [0.0, math.sin(ph), math.cos(ph)]],
            device=self.device,
            dtype=self.dtype,
        )
        rot = rx @ rz

        inv0 = self.auditor.evaluate_invariants(fig8)
        e0 = inv0["total_energy"]
        l0 = inv0["angular_momentum"]

        with torch.no_grad():
            q_out, v_out = model(hq, hv, m, reference_energy=e0, reference_angular_momentum=l0, enforce_energy_manifold=True)
            hq_rot = torch.einsum("ij,bsnj->bsni", rot, hq)
            hv_rot = torch.einsum("ij,bsnj->bsni", rot, hv)
            l0_rot = torch.einsum("ij,bj->bi", rot, l0)
            q_rot_out, v_rot_out = model(
                hq_rot, hv_rot, m, reference_energy=e0, reference_angular_momentum=l0_rot, enforce_energy_manifold=True
            )

        q_expected = torch.einsum("ij,bnj->bni", rot, q_out)
        v_expected = torch.einsum("ij,bnj->bni", rot, v_out)

        self.assertLess(float(torch.max(torch.abs(q_rot_out - q_expected)).item()), 1e-11)
        self.assertLess(float(torch.max(torch.abs(v_rot_out - v_expected)).item()), 1e-11)

        # Verificar conservación simultánea exacta de Energía y Momento Angular 3D
        out_state = fig8.clone()
        out_state.positions = q_rot_out
        out_state.velocities = v_rot_out
        inv_out = self.auditor.evaluate_invariants(out_state)
        self.assertLess(float(HamiltonianAuditor.compute_relative_drift(inv_out["total_energy"], e0).item()), 1e-13)
        self.assertLess(float(torch.linalg.norm(inv_out["angular_momentum"] - l0_rot).item()), 1e-13)

    def test_soap_muon_optimizer_and_newton_schulz(self) -> None:
        """Verifica la ortogonalización Newton-Schulz y la convergencia del optimizador SOAP-Muon."""
        g = torch.randn(32, 32, device=self.device, dtype=torch.float32)
        orth = newton_schulz_orthogonalize(g, steps=5)
        gram = orth @ orth.T
        eye = torch.eye(32, device=self.device, dtype=torch.float32)
        # Los valores singulares de la matriz ortogonalizada deben concentrarse alrededor de 1
        svals = torch.linalg.svdvals(orth)
        self.assertGreater(float(svals.min().item()), 0.5)
        self.assertLess(float(svals.max().item()), 1.4)
        self.assertLess(float(torch.mean(torch.abs(gram - eye)).item()), 0.2)

        t_cfg = TransformerConfig(d_model=48, n_heads=4, n_layers=2, d_ff=96, seq_history=4, macro_step_jump=5)
        model = EquivariantSymplecticTransformer(config=t_cfg, force_kernel=self.kernel, macro_dt=0.01).to(
            device=self.device, dtype=self.dtype
        )
        batch_state = InitialConditionFactory.create_perturbed_figure8_batch(
            batch_size=8, device=self.device, dtype=self.dtype
        )
        pipe_engine = PipelineFarmEngine(PipelineConfig(), self.auditor)
        rk4 = RK4Integrator(self.kernel)

        hq, hv, tq, tv, m = pipe_engine.generate_training_dataset(
            reference_integrator=rk4,
            initial_batch_state=batch_state,
            dt=0.002,
            total_fine_steps=40,
            seq_history=4,
            macro_step_jump=5,
        )

        loss_fn = SelfAdaptivePhysicsLoss(self.auditor, use_self_adaptive=True).to(
            device=self.device, dtype=self.dtype
        )
        opt_cfg = OptimizerConfig(lr=2e-3, epochs=6, batch_size=16)
        trainer = SurrogateTrainer(model, loss_fn, opt_cfg, optimizer_name="soap_muon")
        logs = trainer.train_model(hq, hv, tq, tv, m)
        self.assertLess(logs[-1]["pos_mse"], logs[0]["pos_mse"])

    def test_fractal_box_counting_and_hybrid_cnn_vit(self) -> None:
        """Verifica la dimensión fractal de Box-Counting y la inferencia con Attention Rollout del CNN-ViT."""
        # Línea recta 1D en rejilla 64x64 debe tener dimensión fractal D_0 cercana a 1.0
        line_mask = np.zeros((64, 64), dtype=bool)
        line_mask[32, :] = True
        d0_line, r2_line = ChaosFractalAnalyzer.compute_box_counting_dimension(line_mask)
        self.assertGreaterEqual(d0_line, 0.95)
        self.assertLessEqual(d0_line, 1.15)
        self.assertGreater(r2_line, 0.98)

        # Verificar salida y mapa de atención de HybridCNNViTChaosMonitor y BaselinePhaseCNN
        x_dummy = torch.rand(2, 3, 64, 64, device=self.device)
        vit = HybridCNNViTChaosMonitor(in_channels=3, num_classes=3).to(self.device)
        cnn = BaselinePhaseCNN(in_channels=3, num_classes=3).to(self.device)

        logits_v, probs_v, heat_v = vit.predict_with_attention_map(x_dummy)
        logits_c = cnn(x_dummy)
        self.assertEqual(tuple(logits_v.shape), (2, 3))
        self.assertEqual(tuple(logits_c.shape), (2, 3))
        self.assertEqual(heat_v.shape, (2, 64, 64))
        self.assertAlmostEqual(float(probs_v[0].sum().item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
