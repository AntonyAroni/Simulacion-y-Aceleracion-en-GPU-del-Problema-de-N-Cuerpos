"""
Arquitectura Propuesta v2: E(3)-Equivariant Symplectic Transformer Operator.

Combina contribuciones de cuatro líneas de investigación de frontera (2024–2026):
  1. Equivariancia E(3) Espacio-Temporal (Varghese et al., SympGNNs 2024; Spacetime E(n)-Transformers):
     Todas las representaciones escalares dependen exclusivamente de invariantes geométricos
     (||q_ij||, ||v_ij||, q_ij · v_ij) y las correcciones vectoriales se construyen como
     combinaciones lineales de vectores base equivariantes (q_j - q_i, v_j - v_i, a_i),
     respetando simetrías de rotación SO(3), traslación y permutación.
  2. Activación Espectral Wavelet-Fourier (Zhao et al., PINNsFormer 2023).
  3. Esqueleto Integrador Velocity-Verlet + Corrección Neuronal de Orden Superior (BCH).
  4. Proyección Diferenciable Exacta en la Variedad de Noether (P_0, L_0 en 3D y E_0).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..core.config import TransformerConfig
from ..core.interfaces import IForceKernel, ISurrogateModel
from .embeddings import WaveletFourierActivation
from .projection import SymplecticManifoldProjection


class EquivariantAttentionBlock(nn.Module):
    """
    Bloque de autoatención E(3)-invariante sobre escalares latentes h_i [B, N, D]
    con actualización equivariante de canales vectoriales.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, edge_dim: int = 6) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            WaveletFourierActivation(d_ff),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, h: torch.Tensor, edge_inv: torch.Tensor) -> torch.Tensor:
        b_size, n_bodies, _ = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).reshape(b_size, n_bodies, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.edge_bias(edge_inv).permute(0, 3, 1, 2)  # [B, H, N, N]
        attn = F.softmax(scores + bias, dim=-1)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(b_size, n_bodies, self.d_model)
        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h


class EquivariantSymplecticTransformer(nn.Module, ISurrogateModel):
    """
    Operador Neural E(3)-Equivariante Simpléctico para saltos macro-temporales Delta_T = M * dt.
    Garantiza equivariancia exacta bajo rotaciones R in SO(3):
        f(R q, R v) = (R q', R v')
    y conservación exacta de (P_0, L_0, E_0) mediante SymplecticManifoldProjection.
    """

    def __init__(
        self,
        config: TransformerConfig,
        force_kernel: IForceKernel,
        macro_dt: float = 0.03,
        softening: float = 1e-4,
    ) -> None:
        super().__init__()
        self.config = config
        self.force_kernel = force_kernel
        self.macro_dt = float(macro_dt)
        self.softening_sq = float(softening) ** 2

        # Características nodales invariantes a E(3) por cada paso histórico s in [1..S]:
        # ||q_rel||, ||v_rel||, q_rel·v_rel, ||q_rel x v_rel|| -> 4*S + masa + ||a_0|| = 4*S + 2
        node_in_dim = 4 * config.seq_history + 2
        edge_dim = 6  # r_ij, 1/r_ij, 1/r_ij^3, ||v_ij||, q_ij·v_ij, m_i*m_j

        self.node_embed = nn.Sequential(
            nn.Linear(node_in_dim, config.d_model),
            WaveletFourierActivation(config.d_model),
            nn.LayerNorm(config.d_model),
        )

        self.blocks = nn.ModuleList(
            [
                EquivariantAttentionBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    edge_dim=edge_dim,
                )
                for _ in range(config.n_layers)
            ]
        )

        # Decodificadores escalares que ponderan las direcciones vectoriales equivariantes (q_j - q_i, v_j - v_i)
        pair_dec_in = 2 * config.d_model + edge_dim
        self.pair_force_coeff = nn.Sequential(
            nn.Linear(pair_dec_in, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 2),  # [c_q_vel, c_v_vel]
        )
        self.pair_pos_coeff = nn.Sequential(
            nn.Linear(pair_dec_in, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 2),  # [c_q_pos, c_v_pos]
        )
        self.self_vel_coeff = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 2),  # [alpha_v, alpha_a]
        )
        self.self_pos_coeff = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 2),  # [beta_v, beta_a]
        )

        # Inicialización cercana a cero para arrancar exactamente sobre el esqueleto Velocity-Verlet
        for head in (self.pair_force_coeff, self.pair_pos_coeff, self.self_vel_coeff, self.self_pos_coeff):
            nn.init.normal_(head[-1].weight, mean=0.0, std=5e-3)
            nn.init.zeros_(head[-1].bias)

        self.manifold_proj = SymplecticManifoldProjection(force_kernel=force_kernel)

    def _build_invariants(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        acc_last: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construye características escalares estrictamente E(3)-invariantes (nodos y aristas)."""
        b_size, seq_len, n_bodies, _ = history_positions.shape
        total_mass = torch.sum(masses, dim=1, keepdim=True)  # [B, 1, 1]

        # Coordenadas relativas al Centro de Masas en cada instante s (invariancia translacional)
        m_exp = masses.unsqueeze(1)  # [B, 1, N, 1]
        com_q = torch.sum(m_exp * history_positions, dim=2, keepdim=True) / total_mass.unsqueeze(1)
        com_v = torch.sum(m_exp * history_velocities, dim=2, keepdim=True) / total_mass.unsqueeze(1)
        q_rel_hist = history_positions - com_q  # [B, S, N, 3]
        v_rel_hist = history_velocities - com_v

        q_norm = torch.sqrt(torch.sum(q_rel_hist ** 2, dim=-1, keepdim=True) + 1e-12)
        v_norm = torch.sqrt(torch.sum(v_rel_hist ** 2, dim=-1, keepdim=True) + 1e-12)
        qv_dot = torch.sum(q_rel_hist * v_rel_hist, dim=-1, keepdim=True)
        ang_norm = torch.sqrt(
            torch.sum(torch.linalg.cross(q_rel_hist, v_rel_hist, dim=-1) ** 2, dim=-1, keepdim=True) + 1e-12
        )

        # [B, N, 4*S]
        hist_scalars = torch.cat([q_norm, v_norm, qv_dot, ang_norm], dim=-1)
        hist_scalars = hist_scalars.permute(0, 2, 1, 3).reshape(b_size, n_bodies, 4 * seq_len)

        acc_norm = torch.sqrt(torch.sum(acc_last ** 2, dim=-1, keepdim=True) + 1e-12)
        node_inv = torch.cat([hist_scalars, masses, acc_norm], dim=-1)  # [B, N, 4*S + 2]

        # Aristas par-a-par en el estado más reciente
        q_last = history_positions[:, -1]
        v_last = history_velocities[:, -1]
        dq = q_last.unsqueeze(1) - q_last.unsqueeze(2)  # dq[b, i, j] = q_j - q_i
        dv = v_last.unsqueeze(1) - v_last.unsqueeze(2)  # dv[b, i, j] = v_j - v_i

        dist_sq = torch.sum(dq * dq, dim=-1, keepdim=True) + self.softening_sq
        dist = torch.sqrt(dist_sq)
        inv_dist = torch.rsqrt(dist_sq)
        inv_dist3 = inv_dist / dist_sq
        dv_norm = torch.sqrt(torch.sum(dv * dv, dim=-1, keepdim=True) + 1e-12)
        dq_dv = torch.sum(dq * dv, dim=-1, keepdim=True)
        mass_prod = torch.bmm(masses, masses.transpose(1, 2)).unsqueeze(-1)

        diag_mask = (~torch.eye(n_bodies, dtype=torch.bool, device=q_last.device)).unsqueeze(0).unsqueeze(-1)
        edge_inv = torch.cat([dist, inv_dist, inv_dist3, dv_norm, dq_dv, mass_prod], dim=-1)
        edge_inv = torch.where(diag_mask, edge_inv, torch.zeros_like(edge_inv))
        return node_inv, edge_inv, dq, dv

    def forward(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
        enforce_energy_manifold: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_last = history_positions[:, -1]
        v_last = history_velocities[:, -1]
        n_bodies = q_last.shape[1]

        # Esqueleto base Velocity-Verlet exacto de 2.º orden sobre el macro-paso Delta_T
        acc_0 = self.force_kernel.compute_acceleration(q_last, masses)
        v_half = v_last + 0.5 * self.macro_dt * acc_0
        q_verlet = q_last + self.macro_dt * v_half
        acc_1 = self.force_kernel.compute_acceleration(q_verlet, masses)
        v_verlet = v_half + 0.5 * self.macro_dt * acc_1

        # Características estrictamente E(3)-invariantes
        node_inv, edge_inv, dq, dv = self._build_invariants(
            history_positions, history_velocities, masses, acc_0
        )

        h = self.node_embed(node_inv)  # [B, N, D]
        for block in self.blocks:
            h = block(h, edge_inv)

        # Tensores de pares [B, N, N, 2D + edge_dim]
        h_i = h.unsqueeze(2).expand(-1, n_bodies, n_bodies, -1)
        h_j = h.unsqueeze(1).expand(-1, n_bodies, n_bodies, -1)
        pair_in = torch.cat([h_i, h_j, edge_inv], dim=-1)

        diag_mask = (~torch.eye(n_bodies, dtype=torch.bool, device=q_last.device)).unsqueeze(0).unsqueeze(-1)

        # Correcciones vectoriales equivariantes (combinaciones lineales de dq, dv, v_rel, acc_0)
        f_coeffs = self.pair_force_coeff(pair_in) * diag_mask  # [B, N, N, 2]
        p_coeffs = self.pair_pos_coeff(pair_in) * diag_mask

        m_j = masses.transpose(1, 2).unsqueeze(-1)  # [B, 1, N, 1]
        delta_v_pair = torch.sum(
            m_j * (f_coeffs[..., 0:1] * dq + f_coeffs[..., 1:2] * dv), dim=2
        )
        delta_q_pair = torch.sum(
            m_j * (p_coeffs[..., 0:1] * dq + p_coeffs[..., 1:2] * dv), dim=2
        )

        # Componente local equivariante en la base (v_rel, acc_0 + acc_1)
        total_mass = torch.sum(masses, dim=1, keepdim=True)
        v_com = torch.sum(masses * v_last, dim=1, keepdim=True) / total_mass
        v_rel = v_last - v_com
        acc_avg = 0.5 * (acc_0 + acc_1)

        sv = self.self_vel_coeff(h)
        sp = self.self_pos_coeff(h)
        delta_v_self = sv[..., 0:1] * v_rel + sv[..., 1:2] * acc_avg
        delta_q_self = sp[..., 0:1] * v_rel + sp[..., 1:2] * acc_avg

        # Integración híbrida Verlet + corrección BCH equivariante O(Delta_T^3)
        dt2 = self.macro_dt ** 2
        q_pred = q_verlet + dt2 * (delta_q_pair + delta_q_self)
        v_pred = v_verlet + dt2 * (delta_v_pair + delta_v_self)

        if self.config.use_manifold_projection:
            q_com_ref = torch.sum(masses * q_last, dim=1, keepdim=True) / total_mass
            v_com_ref = v_com
            q_pred, v_pred = self.manifold_proj(
                pred_pos=q_pred,
                pred_vel=v_pred,
                masses=masses,
                ref_com_pos=q_com_ref + self.macro_dt * v_com_ref,
                ref_com_vel=v_com_ref,
                reference_energy=reference_energy,
                reference_angular_momentum=reference_angular_momentum,
                enforce_energy_manifold=enforce_energy_manifold,
            )

        return q_pred, v_pred

    def predict_macro_step(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(
            history_positions=history_positions,
            history_velocities=history_velocities,
            masses=masses,
            reference_energy=reference_energy,
            reference_angular_momentum=reference_angular_momentum,
            enforce_energy_manifold=reference_energy is not None,
        )
