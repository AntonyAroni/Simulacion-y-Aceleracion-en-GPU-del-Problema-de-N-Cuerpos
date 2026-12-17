"""
Módulo de Interfaz Gráfica Interactiva en Tiempo Real (PySide6 + PyTorch/CUDA).
Consume únicamente contratos SOLID (IIntegrator, IPhysicsAuditor, HybridCNNViTChaosMonitor).
"""

from .visualizer_app import NBodyVisualizerWindow, run_visualizer_app

__all__ = ["NBodyVisualizerWindow", "run_visualizer_app"]
