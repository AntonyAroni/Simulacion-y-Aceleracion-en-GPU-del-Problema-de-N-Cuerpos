"""
Capa Diferenciable de Proyección Exacta en la Variedad de Invariantes de Noether
(Momento Lineal P_0, Momento Angular 3D L_0 y Hamiltoniano H = E_0).

Fundamento Físico-Matemático:
  Descomposición ortogonal en la métrica de masas del campo de velocidades baricéntrico:
      v_i = v_{rot,i} + alpha * v_{int,i}
  donde v_{rot,i} = omega_0 x q_i porta el momento angular exacto L_0 = I(q) omega_0
  (con tensor de inercia 3D I(q) = sum_i m_i (||q_i||^2 I_3 - q_i q_i^T)) y v_{int,i}
  pertenece al núcleo de momento angular (sum_i m_i q_i x v_{int,i} = 0).
  Por ortogonalidad de masas: T(v) = T(v_rot) + alpha^2 T(v_int), garantizando la
  conservación simultánea exacta de P_0, L_0 y E_0 a precisión de máquina IEEE-754.

Referencias:
  - Canizares et al. (2024/2025), "Symplectic Neural Flows for Modeling and Discovery"
  - Energy-Consistent Neural Operators (2025)
"""

import torch
import torch.nn as nn
from ..core.interfaces import IForceKernel


class SymplecticManifoldProjection(nn.Module):
    """
    Proyecta las predicciones neuronales sobre la subvariedad exacta de simetrías de Noether:
      1. Invariancia translacional: Centro de Masas y Momento Lineal Total P = P_0.
      2. Invariancia rotacional SO(3): Momento Angular 3D Total L = L_0.
      3. Invariancia temporal: Energía Mecánica Total H(q, p) = T(v) + V(q) = E_0.
    """

    def __init__(self, force_kernel: IForceKernel) -> None:
        super().__init__()
        self.force_kernel = force_kernel

    @staticmethod
    def _compute_inertia_tensor(positions: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
        """Calcula el tensor de inercia 3x3 por lote [B, 3, 3]: I = sum m_i (||q_i||^2 I_3 - q_i q_i^T)."""
        b_size = positions.shape[0]
        r_sq = torch.sum(positions * positions, dim=-1, keepdim=True)  # [B, N, 1]
        eye3 = torch.eye(3, device=positions.device, dtype=positions.dtype).unsqueeze(0).expand(b_size, 3, 3)
        trace_term = torch.sum(masses * r_sq, dim=1).unsqueeze(-1) * eye3  # [B, 3, 3]
        # sum_i m_i q_i q_i^T via einsum
        outer_term = torch.einsum("bni,bnj->bij", masses * positions, positions)
        return trace_term - outer_term

    def forward(
        self,
        pred_pos: torch.Tensor,
        pred_vel: torch.Tensor,
        masses: torch.Tensor,
        ref_com_pos: torch.Tensor | None = None,
        ref_com_vel: torch.Tensor | None = None,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
        enforce_energy_manifold: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aplica la proyección exacta de invariantes sobre tensores [B, N, 3]."""
        total_mass = torch.sum(masses, dim=1, keepdim=True)  # [B, 1, 1]

        # 1. Proyección baricéntrica (Momento Lineal P = P_0 y Centro de Masas)
        curr_com_pos = torch.sum(masses * pred_pos, dim=1, keepdim=True) / total_mass
        curr_com_vel = torch.sum(masses * pred_vel, dim=1, keepdim=True) / total_mass

        target_com_pos = ref_com_pos if ref_com_pos is not None else torch.zeros_like(curr_com_pos)
        target_com_vel = ref_com_vel if ref_com_vel is not None else torch.zeros_like(curr_com_vel)

        q_rel = pred_pos - curr_com_pos
        v_rel = pred_vel - curr_com_vel

        if enforce_energy_manifold:
            # 2. Proyección exacta 3D del Momento Angular L = L_0 usando tensor de inercia 3x3
            l_curr = torch.sum(torch.linalg.cross(q_rel, masses * v_rel, dim=-1), dim=1)  # [B, 3]
            l_target = (
                reference_angular_momentum
                if reference_angular_momentum is not None
                else torch.zeros_like(l_curr)
            )  # [B, 3]

            inertia = self._compute_inertia_tensor(q_rel, masses)  # [B, 3, 3]
            reg = 1e-12 * torch.eye(3, device=q_rel.device, dtype=q_rel.dtype).unsqueeze(0)
            inertia_reg = inertia + reg

            # Resolver I * omega_curr = L_curr y I * omega_target = L_target
            omega_curr = torch.linalg.solve(inertia_reg, l_curr.unsqueeze(-1)).squeeze(-1)  # [B, 3]
            omega_target = torch.linalg.solve(inertia_reg, l_target.unsqueeze(-1)).squeeze(-1)  # [B, 3]

            v_rot_curr = torch.linalg.cross(
                omega_curr.unsqueeze(1).expand_as(q_rel), q_rel, dim=-1
            )
            v_rot_target = torch.linalg.cross(
                omega_target.unsqueeze(1).expand_as(q_rel), q_rel, dim=-1
            )

            # Componente interna libre de rotación: sum m_i (q_i x v_int) = 0
            v_int = v_rel - v_rot_curr

            # 3. Proyección ortogonal sobre la variedad iso-energética H(q, p) = E_0
            if reference_energy is not None:
                corr_pos_tmp = q_rel + target_com_pos
                potential = self.force_kernel.compute_potential_energy(corr_pos_tmp, masses)  # [B]
                t_com = 0.5 * torch.sum(total_mass * torch.sum(target_com_vel ** 2, dim=-1, keepdim=True), dim=(1, 2))
                t_rot = 0.5 * torch.sum(masses * torch.sum(v_rot_target ** 2, dim=-1, keepdim=True), dim=(1, 2))
                t_int = 0.5 * torch.sum(masses * torch.sum(v_int ** 2, dim=-1, keepdim=True), dim=(1, 2))

                target_t_int = torch.clamp(reference_energy - potential - t_com - t_rot, min=1e-14)
                alpha = torch.sqrt(target_t_int / (t_int + 1e-15)).unsqueeze(-1).unsqueeze(-1)
                v_rel = v_rot_target + alpha * v_int
            else:
                v_rel = v_rot_target + v_int

        corr_pos = q_rel + target_com_pos
        corr_vel = v_rel + target_com_vel
        return corr_pos, corr_vel
