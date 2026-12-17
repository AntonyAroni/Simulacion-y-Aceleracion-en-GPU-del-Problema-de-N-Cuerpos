"""
Modelos Línea Base (Baselines) para Estudio Comparativo de Arquitecturas:
  1. MLPBaselineOperator: Red Perceptrón Multicapa "Caja Negra" estándar (sin sesgos físicos).
  2. VanillaTransformerOperator: Transformer convencional con activación GELU sin sesgo
     gravitatorio ni proyección simpléctica de invariantes.

Propósito Científico:
  Demostrar experimentalmente por qué las redes neuronales convencionales acumulan deriva
  energética y degradan la estabilidad orbital frente a nuestra arquitectura E(3)-Equivariante
  Simpléctica con optimización SOAP-Muon.
"""

import torch
import torch.nn as nn
from ..core.config import TransformerConfig
from ..core.interfaces import ISurrogateModel


class MLPBaselineOperator(nn.Module, ISurrogateModel):
    """
    Línea base MLP estándar ("caja negra").
    Recibe la ventana histórica aplanada del espacio de fases y predice el residuo
    (delta_q, delta_v) sin conocimiento explícito de gravitación ni conservación.
    """

    def __init__(self, config: TransformerConfig, num_bodies: int = 3, macro_dt: float = 0.03) -> None:
        super().__init__()
        self.config = config
        self.num_bodies = num_bodies
        self.macro_dt = float(macro_dt)

        in_dim = num_bodies * (6 * config.seq_history + 1)
        hidden = config.d_model * 2
        out_dim = num_bodies * 6

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
        enforce_energy_manifold: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, _, n_bodies, _ = history_positions.shape
        q_last = history_positions[:, -1]
        v_last = history_velocities[:, -1]

        pos_flat = history_positions.permute(0, 2, 1, 3).reshape(b_size, n_bodies, -1)
        vel_flat = history_velocities.permute(0, 2, 1, 3).reshape(b_size, n_bodies, -1)
        x = torch.cat([pos_flat, vel_flat, masses], dim=-1).reshape(b_size, -1)

        out = self.net(x).reshape(b_size, n_bodies, 6)
        q_pred = q_last + self.macro_dt * out[..., :3]
        v_pred = v_last + self.macro_dt * out[..., 3:]
        return q_pred, v_pred

    def predict_macro_step(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(history_positions, history_velocities, masses)


class VanillaTransformerOperator(nn.Module, ISurrogateModel):
    """
    Línea base Transformer estándar (Vaswani et al., 2017) sin sesgos inductivos físicos:
      - Sin activación Wavelet-Fourier (usa GELU).
      - Sin sesgo de potencial gravitacional r_ij^{-1} en los logits de atención.
      - Sin ancla física de aceleración ni proyección sobre la variedad de Noether.
    """

    def __init__(self, config: TransformerConfig, macro_dt: float = 0.03) -> None:
        super().__init__()
        self.config = config
        self.macro_dt = float(macro_dt)

        in_dim = 6 * config.seq_history + 1
        self.input_proj = nn.Linear(in_dim, config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.n_layers, enable_nested_tensor=False
        )
        self.head = nn.Linear(config.d_model, 6)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
        enforce_energy_manifold: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, _, n_bodies, _ = history_positions.shape
        q_last = history_positions[:, -1]
        v_last = history_velocities[:, -1]

        pos_flat = history_positions.permute(0, 2, 1, 3).reshape(b_size, n_bodies, -1)
        vel_flat = history_velocities.permute(0, 2, 1, 3).reshape(b_size, n_bodies, -1)
        x = torch.cat([pos_flat, vel_flat, masses], dim=-1)

        tokens = self.encoder(self.input_proj(x))
        delta = self.head(tokens)
        q_pred = q_last + self.macro_dt * delta[..., :3]
        v_pred = v_last + self.macro_dt * delta[..., 3:]
        return q_pred, v_pred

    def predict_macro_step(
        self,
        history_positions: torch.Tensor,
        history_velocities: torch.Tensor,
        masses: torch.Tensor,
        reference_energy: torch.Tensor | None = None,
        reference_angular_momentum: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(history_positions, history_velocities, masses)
