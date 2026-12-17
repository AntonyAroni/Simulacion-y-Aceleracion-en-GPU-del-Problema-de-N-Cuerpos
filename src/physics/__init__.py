"""
Módulo de Física Gravitacional: Kernels GPU O(N^2), Invariantes de Conservación,
Condiciones Iniciales y Análisis de Caos / Cuencas Fractales de Escape (FTLE & Box-Counting).
"""

from .gravity_kernel import DirectGravityKernel
from .invariants import HamiltonianAuditor
from .initial_conditions import InitialConditionFactory
from .chaos_fractals import ChaosFractalAnalyzer, FractalBasinResult

__all__ = [
    "DirectGravityKernel",
    "HamiltonianAuditor",
    "InitialConditionFactory",
    "ChaosFractalAnalyzer",
    "FractalBasinResult",
]
