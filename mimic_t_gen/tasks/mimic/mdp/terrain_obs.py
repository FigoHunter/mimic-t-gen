"""What the policy and the critic are allowed to know about the ground.

Upstream's actor is blind, which is right for a flat floor: there is nothing to see.
Here the ground is what the run is solving for. It differs between tiles at the same
moment, a clip's terrain can span more than a metre, and a policy that cannot see
where the tread is has to discover it by standing on it. The price is that deployment
needs an elevation estimate with this geometry rather than nothing at all.

The critic needs it for a separate reason. Without terrain it is estimating

    V(s) ~= E_terrain[ V(s, terrain) ]

which is wrong here in two ways at once. Several tiles carry different terrain at
the same moment, so even a converged critic returns their average and the spread
lands in the advantage as noise. And every terrain edit moves the distribution it
was fitted to, so the estimate is stale from the moment the write happens.

Giving the critic the ground under the robot removes both. The tiles stop being
indistinguishable, and an edited terrain is a different input rather than a shifted
distribution.

The reading is a height *scan*, not a raycast: terrain here is a Newton heightfield,
so the surface under a point is a lookup rather than an intersection. It is reported
relative to the robot's own height, which is what makes it independent of where in
the tile the robot happens to be -- absolute heights would be a large, drifting input
for a quantity whose useful content is the few centimetres under the feet.
"""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, yaw_quat

from ....runtime.newton_hfield import TerrainTiles, active_tiles
from ....terrain.grid import HeightGrid

SCAN_HALF_X_M = 0.8
SCAN_HALF_Y_M = 0.5
SCAN_SPACING_M = 0.1
"""A patch a stride long and a stance wide: 1.6 x 1.0 m at 0.1 m, so 17 x 11 = 187
points.

This is Isaac Lab's locomotion scanner exactly -- ``GridPatternCfg(resolution=0.1,
size=[1.6, 1.0])`` in ``velocity_env_cfg.py``, which the G1 and ANYmal rough-terrain
tasks both use, and legged_gym's ``measured_points_x/y`` before it.

It is finer than this robot can act on: the sole spans 0.206 m, so two neighbouring
samples are not two places a foot can go, and the terrain is stored at 0.08 m, so
the reading is close to interpolation. Kept anyway, because the resolution everyone
else trains against is the one worth being able to compare with.

Changing it changes both observation widths, so a checkpoint only loads under the
spacing it was trained at.
"""

CLIP_M = 1.0
"""How far above and below the robot a reading is allowed to say. Terrain further
away than this is not information about where to put a foot, and leaving it
unbounded lets one tile's mesa dominate the input's scale."""


def _pattern(device: torch.device | str, spacing_m: float) -> torch.Tensor:
    """Scan points in the robot's yaw frame. Shape ``(points, 2)``."""
    # linspace rather than arange: the count is stated rather than inferred from a
    # float step, so the observation's width cannot change by one under rounding.
    nx = round(2.0 * SCAN_HALF_X_M / spacing_m) + 1
    ny = round(2.0 * SCAN_HALF_Y_M / spacing_m) + 1
    xs = torch.linspace(-SCAN_HALF_X_M, SCAN_HALF_X_M, nx, dtype=torch.float32, device=device)
    ys = torch.linspace(-SCAN_HALF_Y_M, SCAN_HALF_Y_M, ny, dtype=torch.float32, device=device)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


_LAYOUT: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
"""Per-tile ``(x_min, y_min, newton_offset)``, built once.

Geometry and memory layout are fixed once the tiles are bound; only the heights
move. Rebuilding these three small tensors every step would put a host-to-device
copy in the observation's inner loop for numbers that never change.
"""


def _layout(tiles: TerrainTiles, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _LAYOUT.get(id(tiles))
    if cached is None:
        cached = (
            torch.tensor([h.grid.x_min for h in tiles.handles], device=device),
            torch.tensor([h.grid.y_min for h in tiles.handles], device=device),
            torch.tensor([h.newton_offset for h in tiles.handles], device=device, dtype=torch.long),
        )
        _LAYOUT[id(tiles)] = cached
    return cached


def terrain_height_scan(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    spacing_m: float = SCAN_SPACING_M,
) -> torch.Tensor:
    """Ground height under a patch around the robot, relative to the robot.

    Shape ``(num_envs, points)``. Positive means the robot is above that point.

    Read out of Newton's live elevation array rather than from a copy, so it is the
    same numbers the solver is colliding against, including any edit made this
    cycle.
    """
    tiles = active_tiles()
    robot: Articulation = env.scene[asset_cfg.name]
    # env.device, not the asset's: under Newton an asset reports a warp device,
    # which torch's factory functions will not accept.
    device = env.device

    pattern = _pattern(device, spacing_m)
    points = pattern.shape[0]
    # body_*_w rather than root_*_w: under Newton the root accessors hand back warp
    # proxies whose quaternions are xyzw, and the body views are the torch tensors
    # in Isaac Lab's own wxyz convention that the rest of the task already uses.
    base_pos = robot.data.body_pos_w[:, 0]
    base_quat = robot.data.body_quat_w[:, 0]

    # Yaw only: rolling the scan with the body would report the ground somewhere
    # the robot is not about to step.
    offset = torch.zeros((env.num_envs, points, 3), device=device)
    offset[..., :2] = pattern
    world = base_pos[:, None, :] + quat_apply(
        yaw_quat(base_quat)[:, None, :].expand(-1, points, -1), offset
    )

    elevations = tiles.newton_elevations()
    flat = elevations if isinstance(elevations, torch.Tensor) else _as_torch(elevations)
    member = env.scene.terrain.member_index.to(device, torch.long)

    grid = tiles.handles[0].grid
    origin_x, origin_y, offsets = _layout(tiles, device)

    col = ((world[..., 0] - origin_x[member][:, None]) / grid.dx).round().long().clamp(0, grid.ncol - 1)
    row = ((world[..., 1] - origin_y[member][:, None]) / grid.dy).round().long().clamp(0, grid.nrow - 1)
    index = offsets[member][:, None] + row * grid.ncol + col

    ground = grid.min_z + flat[index] * grid.window
    scan = (base_pos[:, 2, None] - ground).clamp(-CLIP_M, CLIP_M)
    _receipt(env, scan, world, grid, origin_x[member], origin_y[member])
    return scan


_REPORTED = False


def _receipt(
    env: ManagerBasedEnv,
    scan: torch.Tensor,
    world: torch.Tensor,
    grid: HeightGrid,
    x_min: torch.Tensor,
    y_min: torch.Tensor,
) -> None:
    """Print once what a reading looks like, after terrain has been installed.

    A lookup that lands on the wrong tile or transposes the axes still returns a
    plausibly shaped tensor of plausible numbers, and would stay invisible until it
    had quietly cost a training run. Two things are checkable from outside: the
    height under the robot should be about its standing height, and the scan should
    not be running off the edge of the tile it belongs to.

    Held until the environment has stepped, because at the moment the observation
    manager measures term widths the terrain is still the flat field it was built
    with, and every wrong lookup reads the same value on a flat field.
    """
    global _REPORTED
    if _REPORTED or getattr(env, "common_step_counter", 0) < 1:
        return
    _REPORTED = True
    span_x, span_y = 2.0 * grid.hx, 2.0 * grid.hy
    u = (world[..., 0] - x_min[:, None]) / span_x
    v = (world[..., 1] - y_min[:, None]) / span_y
    off = (u < 0.0) | (u > 1.0) | (v < 0.0) | (v > 1.0)
    print(
        "[scan]",
        {
            "points": int(scan.shape[1]),
            "under_base_m": round(float(scan[:, scan.shape[1] // 2].median()), 4),
            "min_m": round(float(scan.min()), 4),
            "max_m": round(float(scan.max()), 4),
            "spread_m": round(float(scan.std()), 4),
            "off_tile_fraction": round(float(off.float().mean()), 4),
        },
        flush=True,
    )


def _as_torch(array) -> torch.Tensor:
    import warp as wp

    return wp.to_torch(array)
