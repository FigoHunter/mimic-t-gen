"""Keeping a robot on top of ground that just moved under it.

A proposal is bounded by the ceiling the run started from, not by the surface that is
currently installed, so a cell can come back up as easily as it can go down -- by a
measured 5.3 cm at the most-moved cell. Nothing is reset at a terrain boundary, so a
robot standing on that cell simply finds itself inside the new surface, and the next
physics step is the one that has to solve the penetration.

Lifting by the rise under the robot's own bodies leaves its clearance exactly as it
was, which is the one thing that makes the step it is about to take unremarkable. It
is only ever upward: ground that dropped away leaves the robot briefly airborne, which
costs a few centimetres of fall and nothing else.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from ....runtime.newton_hfield import active_tiles

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def rise_under_robots(env: ManagerBasedRLEnv, member: int, rise_m: torch.Tensor) -> torch.Tensor:
    """The largest rise under any body of each robot on ``member``. Shape ``(envs,)``.

    Zero for environments on other tiles, so the result can be added to every root
    without masking.
    """
    tiles = active_tiles()
    grid = tiles.handles[member].grid
    robot = env.scene["robot"]
    device = env.device

    on_tile = env.scene.terrain.member_index.to(device) == member
    if not bool(on_tile.any()):
        return torch.zeros(env.num_envs, device=device)

    bodies = robot.data.body_pos_w[on_tile]
    col = ((bodies[..., 0] - grid.x_min) / grid.dx).round().long().clamp(0, grid.ncol - 1)
    row = ((bodies[..., 1] - grid.y_min) / grid.dy).round().long().clamp(0, grid.nrow - 1)
    lift = rise_m.to(device)[row, col].amax(dim=-1)

    out = torch.zeros(env.num_envs, device=device)
    out[on_tile] = lift
    return out


def lift_robots(env: ManagerBasedRLEnv, lift_m: torch.Tensor) -> None:
    """Raise each root by ``lift_m``, leaving orientation and velocity alone."""
    moving = lift_m > 0.0
    if not bool(moving.any()):
        return
    robot = env.scene["robot"]
    ids = torch.nonzero(moving).flatten()
    # Read through the body view rather than the root accessors: under Newton those
    # hand back warp proxies whose quaternion order is not the one the rest of the
    # task uses.
    state = torch.cat(
        [
            robot.data.body_pos_w[ids, 0],
            robot.data.body_quat_w[ids, 0],
            robot.data.body_lin_vel_w[ids, 0],
            robot.data.body_ang_vel_w[ids, 0],
        ],
        dim=-1,
    ).clone()
    state[:, 2] += lift_m[ids]
    robot.write_root_state_to_sim(state, env_ids=ids)
