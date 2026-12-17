"""
Módulo de Visión por Computadora para Diagnóstico Visual de Dinámica Orbital y Caos.
Referencias:
  - V. Peano (2026), "Poincaré Vision Transformer", arXiv:2611.36115
  - Hybrid Lyapunov-Vision Framework for Chaos Identification (MDPI Fractal and Fractional, 2026)
  - A. Aroni Jarata (IEEE SCCC 2025), "Optimizing Vision Transformers through Skeleton-Based Parallelism"
"""

from .phase_vit import (
    REGIME_LABELS,
    BaselinePhaseCNN,
    HybridCNNViTChaosMonitor,
    PhaseVisionDatasetGenerator,
    train_and_evaluate_vision_model,
)

__all__ = [
    "REGIME_LABELS",
    "BaselinePhaseCNN",
    "HybridCNNViTChaosMonitor",
    "PhaseVisionDatasetGenerator",
    "train_and_evaluate_vision_model",
]
