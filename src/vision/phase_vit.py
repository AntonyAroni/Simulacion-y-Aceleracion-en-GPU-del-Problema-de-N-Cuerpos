"""
Arquitecturas de Visión por Computadora para Diagnóstico de Regímenes Dinámicos:
  1. BaselinePhaseCNN: Red convolucional pura (línea base de comparación).
  2. HybridCNNViTChaosMonitor: Arquitectura Híbrida CNN-ViT con extracción de mapas de
     atención (Attention Rollout) sobre retratos del espacio de fases y mapas orbitales.

Referencias:
  - V. Peano (2026), "Poincaré Vision Transformer, a foundational model to analyze Poincaré maps",
    arXiv:2611.36115
  - Hybrid Lyapunov-Vision Framework for Chaos Identification (MDPI Fractal and Fractional, 2026)
  - A. Aroni Jarata (IEEE SCCC 2025), "Optimizing Vision Transformers for Object Detection
    through Skeleton-Based Parallelism"
"""

import math
import time
from typing import Dict, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.interfaces import IForceKernel
from ..core.state import PhaseSpaceState
from ..integrators.euler import EulerIntegrator
from ..integrators.runge_kutta import RK4Integrator
from ..integrators.symplectic import Yoshida4Integrator
from ..physics.initial_conditions import InitialConditionFactory
from ..physics.invariants import HamiltonianAuditor
from ..physics.chaos_fractals import ChaosFractalAnalyzer


REGIME_LABELS: Dict[int, str] = {
    0: "Órbita Regular / Estable",
    1: "Deriva Numérica (Colapso Integrador)",
    2: "Régimen Caótico / Escape",
}


class BaselinePhaseCNN(nn.Module):
    """Línea base convolucional pura para clasificación de retratos del espacio de fases."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ViTAttentionBlock(nn.Module):
    """Bloque Transformer Encoder explícito con retorno opcional de matriz de autoatención."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, torch.Tensor | None]:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(self.drop(attn_weights), v).transpose(1, 2).reshape(b, n, c)

        x = x + self.drop(self.proj(out))
        x = x + self.mlp(self.norm2(x))
        return (x, attn_weights) if return_attn else (x, None)


class HybridCNNViTChaosMonitor(nn.Module):
    """
    Arquitectura Híbrida CNN–ViT inspirada en Poincaré Vision Transformer (Peano, 2026) y
    Hybrid CNN-ViT (Aroni Jarata, IEEE SCCC 2025).
      - Stem CNN ligero: captura filamentos finos y curvas cerradas en el espacio de fases [64x64 -> 8x8].
      - Codificador ViT global: modela correlaciones no locales entre ramas simétricas del espacio de fases.
      - Attention Rollout: genera un mapa de saliencia [64x64] que revela las regiones inestables/caóticas.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 3,
        embed_dim: int = 96,
        num_heads: int = 4,
        depth: int = 3,
        img_size: int = 64,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.grid_hw = img_size // 8  # 64 -> 8x8 = 64 tokens espaciales
        num_tokens = self.grid_hw * self.grid_hw

        # Stem convolucional multiescala (extrae bordes finos y curvatura orbital)
        self.cnn_stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens + 1, embed_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [ViTAttentionBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=2.0) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        b = x.shape[0]
        feat = self.cnn_stem(x)  # [B, D, 8, 8]
        tokens = feat.flatten(2).transpose(1, 2)  # [B, 64, D]
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed

        attn_list: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, attn = blk(tokens, return_attn=return_attention)
            if return_attention and attn is not None:
                attn_list.append(attn)

        cls_out = self.norm(tokens[:, 0])
        logits = self.head(cls_out)
        if return_attention:
            return logits, attn_list
        return logits

    @torch.no_grad()
    def predict_with_attention_map(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """
        Realiza inferencia y calcula el mapa de saliencia visual mediante Attention Rollout
        interpolado bilinealmente al tamaño original [H, W].
        """
        self.eval()
        logits, attn_list = self.forward(x, return_attention=True)
        probs = F.softmax(logits, dim=-1)

        # Attention Rollout (Abnar & Zuidema, 2020)
        b = x.shape[0]
        n_tok = attn_list[0].shape[-1]
        eye = torch.eye(n_tok, device=x.device).unsqueeze(0).expand(b, -1, -1)
        rollout = eye.clone()
        for attn in attn_list:
            # Promedio entre cabezas + conexión residual
            attn_mean = attn.mean(dim=1)  # [B, N, N]
            aug = 0.5 * attn_mean + 0.5 * eye
            aug = aug / (aug.sum(dim=-1, keepdim=True) + 1e-8)
            rollout = torch.bmm(aug, rollout)

        # Atención desde el token [CLS] hacia los 64 parches espaciales del mapa de fase
        cls_attn = rollout[:, 0, 1:].reshape(b, 1, self.grid_hw, self.grid_hw)
        heatmap = F.interpolate(cls_attn, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        heatmap_np = heatmap[:, 0].cpu().numpy()
        for i in range(b):
            h_min, h_max = float(heatmap_np[i].min()), float(heatmap_np[i].max())
            if h_max > h_min + 1e-8:
                heatmap_np[i] = (heatmap_np[i] - h_min) / (h_max - h_min)
        return logits, probs, heatmap_np


class PhaseVisionDatasetGenerator:
    """
    Genera en GPU un conjunto de datos sintético físicamente fundamentado de retratos
    del espacio de fases [N, 3, 64, 64] cubriendo los 3 regímenes físicos reales:
      - Clase 0 (Regular / Estable): Órbita Figura-8 con pequeñas perturbaciones (Yoshida 4).
      - Clase 1 (Deriva Numérica): Integración no conservativa con paso grande (Euler/RK4 degradado).
      - Clase 2 (Caótico / Escape): Perturbaciones intensas en la frontera fractal de 3 cuerpos.
    """

    @staticmethod
    @torch.no_grad()
    def generate(
        force_kernel: IForceKernel,
        auditor: HamiltonianAuditor,
        samples_per_class: int = 120,
        img_size: int = 64,
        device: str = "cuda",
        seed: int = 2026,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        yoshida = Yoshida4Integrator(force_kernel)
        euler = EulerIntegrator(force_kernel)
        rk4 = RK4Integrator(force_kernel)

        base = InitialConditionFactory.create_figure8_three_body(device=dev, dtype=dtype)
        all_images: List[np.ndarray] = []
        all_labels: List[int] = []

        def simulate_batch_and_rasterize(
            init_state: PhaseSpaceState,
            integrator,
            dt: float,
            n_steps: int,
            label: int,
            stride: int = 2,
        ) -> None:
            b = init_state.batch_size
            state = init_state.clone()
            e0 = auditor.evaluate_invariants(state)["total_energy"]
            pos_rec = [state.positions.cpu().numpy()]
            vel_rec = [state.velocities.cpu().numpy()]
            drift_rec = [np.zeros(b, dtype=np.float32)]

            for st in range(1, n_steps + 1):
                state = integrator.step(state, dt)
                if st % stride == 0:
                    pos_rec.append(state.positions.cpu().numpy())
                    vel_rec.append(state.velocities.cpu().numpy())
                    e_cur = auditor.evaluate_invariants(state)["total_energy"]
                    d_rel = (torch.abs(e_cur - e0) / (torch.abs(e0) + 1e-12)).cpu().numpy()
                    drift_rec.append(d_rel)

            pos_arr = np.stack(pos_rec, axis=0)  # [T, B, N, 3]
            vel_arr = np.stack(vel_rec, axis=0)
            drift_arr = np.stack(drift_rec, axis=0)  # [T, B]

            for i in range(b):
                img = ChaosFractalAnalyzer.render_phase_portrait_tensor(
                    pos_arr[:, i], vel_arr[:, i], drift_arr[:, i], img_size=img_size
                )
                all_images.append(img)
                all_labels.append(label)

        def make_perturbed(n: int, v_min: float, v_max: float) -> PhaseSpaceState:
            pos = base.positions.repeat(n, 1, 1).clone()
            vel = base.velocities.repeat(n, 1, 1).clone()
            masses = base.masses.repeat(n, 1, 1).clone()
            angles = torch.rand((n, 1), generator=gen, device=dev, dtype=dtype) * (2.0 * math.pi)
            mags = torch.rand((n, 1), generator=gen, device=dev, dtype=dtype) * (v_max - v_min) + v_min
            vel[:, 2, 0] += (mags * torch.cos(angles)).squeeze(-1)
            vel[:, 2, 1] += (mags * torch.sin(angles)).squeeze(-1)
            # Re-centrar momento lineal
            com_v = torch.sum(masses * vel, dim=1, keepdim=True) / torch.sum(masses, dim=1, keepdim=True)
            vel = vel - com_v
            return PhaseSpaceState(positions=pos, velocities=vel, masses=masses, time=0.0)

        # Clase 0: Órbitas Regulares / Estables (Yoshida 4, perturbación pequeña)
        s0 = make_perturbed(samples_per_class, 0.0, 0.025)
        simulate_batch_and_rasterize(s0, yoshida, dt=0.02, n_steps=320, label=0, stride=2)

        # Clase 1: Deriva Numérica (mitad Euler con dt moderado, mitad RK4 con dt grueso)
        half = samples_per_class // 2
        s1_a = make_perturbed(half, 0.0, 0.02)
        simulate_batch_and_rasterize(s1_a, euler, dt=0.014, n_steps=360, label=1, stride=2)
        s1_b = make_perturbed(samples_per_class - half, 0.0, 0.02)
        simulate_batch_and_rasterize(s1_b, rk4, dt=0.095, n_steps=160, label=1, stride=1)

        # Clase 2: Régimen Caótico / Escape (Yoshida 4 conservativo pero condición inicial caótica)
        s2 = make_perturbed(samples_per_class, 0.12, 0.34)
        simulate_batch_and_rasterize(s2, yoshida, dt=0.02, n_steps=320, label=2, stride=2)

        x_tensor = torch.tensor(np.stack(all_images, axis=0), dtype=torch.float32, device=dev)
        y_tensor = torch.tensor(all_labels, dtype=torch.long, device=dev)

        # Mezclar determinísticamente
        perm = torch.randperm(x_tensor.shape[0], generator=gen, device=dev)
        return x_tensor[perm], y_tensor[perm]


def train_and_evaluate_vision_model(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.5e-3,
) -> Dict[str, float]:
    """Entrena y evalúa un modelo de Visión (CNN o Hybrid CNN-ViT) retornando métricas clave."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    criterion = nn.CrossEntropyLoss()

    model.train()
    n_train = x_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=x_train.device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            logits = model(x_train[idx])
            loss = criterion(logits, y_train[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        # Warmup y medición de latencia en GPU
        _ = model(x_val[:1])
        if x_val.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_val = model(x_val)
        if x_val.device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0 / max(x_val.shape[0], 1)

        preds = torch.argmax(logits_val, dim=-1)
        acc = float((preds == y_val).float().mean().item())

        # Macro-F1 sobre las 3 clases
        f1_scores = []
        for cls_id in range(3):
            tp = float(((preds == cls_id) & (y_val == cls_id)).sum().item())
            fp = float(((preds == cls_id) & (y_val != cls_id)).sum().item())
            fn = float(((preds != cls_id) & (y_val == cls_id)).sum().item())
            prec = tp / (tp + fp + 1e-9)
            rec = tp / (tp + fn + 1e-9)
            f1_scores.append(2.0 * prec * rec / (prec + rec + 1e-9))
        macro_f1 = float(np.mean(f1_scores))

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "latency_ms_per_frame": infer_ms,
        "num_params": float(n_params),
    }
