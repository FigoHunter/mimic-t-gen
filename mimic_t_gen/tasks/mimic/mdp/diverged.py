"""A state the simulator can no longer describe.

Nothing in the task's other terminations catches this. They all compare against a
threshold -- ``abs(anchor_z_error) > 0.25`` and its siblings -- and every comparison
against nan is false, so an environment whose state has gone is the one environment
they all agree is fine. It then keeps that state, keeps producing nan rewards, and
takes the batch with it.

This has to be a termination rather than a check anywhere else because of where the
step puts it. ``ManagerBasedRLEnv.step`` computes terminations, then rewards, then
resets, then observations, so a termination is the only hook that runs while the
state is still bad and still has a reset behind it: the transition is marked done, so
the trajectory is cut there instead of continuing through a fabricated reward, and
the reset writes finite state back before anything is observed.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def diverged(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """True for environments whose articulation state is no longer finite."""
    data = env.scene[asset_cfg.name].data
    # Body rather than root: under Newton the root accessors hand back warp proxies,
    # and the body views are the torch tensors the rest of the task already reads.
    bad = ~torch.isfinite(data.joint_pos).all(dim=-1)
    bad |= ~torch.isfinite(data.joint_vel).all(dim=-1)
    bad |= ~torch.isfinite(data.body_pos_w).all(dim=-1).all(dim=-1)
    bad |= ~torch.isfinite(data.body_lin_vel_w).all(dim=-1).all(dim=-1)
    return bad
