"""
Módulo de Optimización Científica de Segundo Orden y Matricial (AdamW, Muon, SOAP, SOAP-Muon)
y Funciones de Pérdida Auto-Adaptativas.
"""

from .losses import SelfAdaptivePhysicsLoss
from .soap_optimizer import SOAPOptimizer, SurrogateTrainer
from .muon_optimizer import MuonOptimizer, SOAPMuonOptimizer, newton_schulz_orthogonalize

__all__ = [
    "SelfAdaptivePhysicsLoss",
    "SOAPOptimizer",
    "MuonOptimizer",
    "SOAPMuonOptimizer",
    "newton_schulz_orthogonalize",
    "SurrogateTrainer",
]
