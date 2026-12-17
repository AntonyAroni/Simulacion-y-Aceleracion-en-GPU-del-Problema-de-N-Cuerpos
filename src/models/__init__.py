"""
Módulo de Arquitecturas Neuronales Basadas en Transformers, Baselines y Operadores E(3)-Equivariantes.
"""

from .embeddings import PhaseSpaceTokenizer, WaveletFourierActivation
from .attention import PhysicsGuidedAttentionBlock
from .projection import SymplecticManifoldProjection
from .transformer import SymplecticTransformerOperator, SurrogateTransformerIntegrator
from .baselines import MLPBaselineOperator, VanillaTransformerOperator
from .equivariant_transformer import EquivariantSymplecticTransformer

__all__ = [
    "PhaseSpaceTokenizer",
    "WaveletFourierActivation",
    "PhysicsGuidedAttentionBlock",
    "SymplecticManifoldProjection",
    "SymplecticTransformerOperator",
    "SurrogateTransformerIntegrator",
    "MLPBaselineOperator",
    "VanillaTransformerOperator",
    "EquivariantSymplecticTransformer",
]
