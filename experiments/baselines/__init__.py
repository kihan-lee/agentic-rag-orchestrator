"""
Baselines for experiments
"""

from .naive_baselines import (
    AlwaysDirectBaseline,
    AlwaysParallelBaseline,
    AlwaysSequentialBaseline,
    RandomRoutingBaseline
)

from .ablation_variants import (
    BaseModelVariant,
    SmallDataVariant,
    SmallerModelVariant,
    FullFineTuningVariant,
    AdaptiveRAGFullVariant
)

__all__ = [
    # Naive baselines
    "AlwaysDirectBaseline",
    "AlwaysParallelBaseline",
    "AlwaysSequentialBaseline",
    "RandomRoutingBaseline",
    # Ablation variants
    "BaseModelVariant",
    "SmallDataVariant",
    "SmallerModelVariant",
    "FullFineTuningVariant",
    "AdaptiveRAGFullVariant"
]
