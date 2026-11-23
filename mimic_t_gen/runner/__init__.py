"""Training loop pieces: the terrain cycle, its phase schedule, and the hooked PPO runner.

``cycle`` and ``schedule`` need only PyTorch. ``on_policy`` imports rsl-rl and
``finite_obs`` imports Isaac Lab; import them from their modules, after ``AppLauncher``
has started the app.
"""

from __future__ import annotations

from .cycle import CycleCfg, TerrainCycle, episodes_per_cycle
from .schedule import PhasePlan

__all__ = ["CycleCfg", "PhasePlan", "TerrainCycle", "episodes_per_cycle"]
