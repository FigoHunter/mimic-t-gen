"""The terrain sculptor, the objective it is scored on, and the guard around it.

Needs only PyTorch: nothing here touches the simulator, so the sculptor can be driven and
tested from synthetic outcomes.
"""

from __future__ import annotations

from .blur import gaussian_blur
from .guard import GuardedSculptor
from .objective import Objective, TerrainOptimizer, clamp_proposal, finite, step_if_finite
from .sculptor import FieldActor, FieldCritic, TerrainSculptor

__all__ = [
    "FieldActor",
    "FieldCritic",
    "GuardedSculptor",
    "Objective",
    "TerrainOptimizer",
    "TerrainSculptor",
    "clamp_proposal",
    "finite",
    "gaussian_blur",
    "step_if_finite",
]
