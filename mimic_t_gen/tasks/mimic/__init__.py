"""The mimic task, registered once.

One environment, one id. Variants that differ only in a value -- how many terrain
tiles, which motion, how many environments -- are settings on the configuration, not
separate registrations, so there is no set of ids to keep in step with each other.
"""

from __future__ import annotations

import gymnasium as gym

from .agents.rsl_rl_cfg import MimicPPORunnerCfg
from .env import MimicEnv
from .mdp.motion_command import MimicMotionCommand
from .mimic_env_cfg import TERRAIN_SHAPE_EXPR, G1MimicEnvCfg, apply_tile_layout

GYM_ID = "MimicTGen-G1-Terrain-v0"

gym.register(
    id=GYM_ID,
    entry_point="mimic_t_gen.tasks.mimic.env:MimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": G1MimicEnvCfg,
        "rsl_rl_cfg_entry_point": MimicPPORunnerCfg,
    },
)

__all__ = [
    "GYM_ID",
    "TERRAIN_SHAPE_EXPR",
    "G1MimicEnvCfg",
    "MimicEnv",
    "MimicMotionCommand",
    "MimicPPORunnerCfg",
    "apply_tile_layout",
]
