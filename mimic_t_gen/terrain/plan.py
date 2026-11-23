"""Placing a fixed square tile under a motion.

The grid's sample count, extent and normalization window enter the Newton model when the
heightfields are registered, before the simulation exists, so they are settled here from
the motion alone. The tile is the same square for every motion, which keeps the
sculptor's lattice and networks the same shape; the motion decides only where the square
is centred and which heights the window has to encode.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass

from ..motion.archive import MotionArchive
from .grid import HeightGrid


@dataclass(frozen=True)
class TilePlan:
    """Everything about a tile that has to be settled before the model is built."""

    grid: HeightGrid
    ground_m: float
    """The floor the motion was recorded on, which cells it never passes over keep."""


@dataclass(frozen=True)
class TileCfg:
    """How a tile is placed under a motion."""

    spacing: float = 0.08
    """Terrain sample spacing, metres.

    MuJoCo's heightfield collider keeps at most 50 contacts per geom-heightfield pair and
    tests two triangles per covered cell. The G1's knee cylinders span 0.224 m, which at
    0.05 m covers 72 triangles; at 0.08 m the worst geom covers 32.
    """
    size_m: float = 10.0
    """Side of the square tile, metres. Must be a whole number of cells."""
    body_reach: float = 0.5
    """How far collision geometry can sit from its body's origin, metres; only pads."""
    depth_below_m: float = 0.5
    """How far below the motion the window reaches, metres: the lowest height that can
    be encoded."""
    ground_m: float = 0.0
    """The floor the motion was recorded on; zero for a ground-aligned archive."""


def plan_tile(archive: MotionArchive, cfg: TileCfg = TileCfg()) -> TilePlan:
    """Centre the fixed tile on a motion archive's footprint."""
    positions = archive.body_pos_w
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"expected body positions shaped (frames, bodies, 3), got {tuple(positions.shape)}")
    low = torch.amin(positions, dim=(0, 1))
    high = torch.amax(positions, dim=(0, 1))
    reach = cfg.body_reach
    need_x = float(high[0] - low[0]) + 2.0 * reach
    need_y = float(high[1] - low[1]) + 2.0 * reach
    if need_x > cfg.size_m or need_y > cfg.size_m:
        raise ValueError(
            f"motion needs {need_x:.2f} m x {need_y:.2f} m of terrain, counting {reach} m of body"
            f" reach on every side; the tile is {cfg.size_m} m x {cfg.size_m} m"
        )
    cells = round(cfg.size_m / cfg.spacing)
    if abs(cells * cfg.spacing - cfg.size_m) > 1e-6:
        raise ValueError(f"tile side {cfg.size_m} m is not a whole number of {cfg.spacing} m cells")
    grid = HeightGrid(
        nrow=cells + 1,
        ncol=cells + 1,
        hx=0.5 * cfg.size_m,
        hy=0.5 * cfg.size_m,
        center_x=0.5 * (float(low[0]) + float(high[0])),
        center_y=0.5 * (float(low[1]) + float(high[1])),
        min_z=float(low[2]) - reach - cfg.depth_below_m,
        max_z=float(high[2]) + reach,
    )
    return TilePlan(grid=grid, ground_m=min(max(cfg.ground_m, grid.min_z), grid.max_z))
