"""Where the terrain tiles sit, and where the environments sit on them.

The tiles are registered as global Newton shapes at fixed world positions, and the
environment origins decide where each robot's reference motion is placed; both are
derived here so they agree. Tile 0 sits at the motion's own frame and every other tile
is a pure XY translation of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .grid import HeightGrid


@dataclass(frozen=True)
class TileLayout:
    """Tiles and the environment origin that goes with each."""

    grids: tuple[HeightGrid, ...]
    origins: tuple[tuple[float, float, float], ...]
    gap: float

    @property
    def num_members(self) -> int:
        return len(self.grids)

    def describe(self) -> dict[str, object]:
        return {
            "num_members": self.num_members,
            "gap": self.gap,
            "pitch_x": 2.0 * self.grids[0].hx + self.gap,
            "pitch_y": 2.0 * self.grids[0].hy + self.gap,
        }


def tile_layout(base: HeightGrid, count: int, *, gap: float = 2.0) -> TileLayout:
    """Lay ``count`` copies of ``base`` out on a near-square grid, ``gap`` metres apart.

    Global shapes collide with every world, so the gap is what keeps a robot on its own
    tile.
    """
    if count < 1:
        raise ValueError(f"need at least one tile, got {count}")
    if gap < 0.0:
        raise ValueError(f"gap must not be negative, got {gap}")

    columns = math.ceil(math.sqrt(count))
    pitch_x = 2.0 * base.hx + gap
    pitch_y = 2.0 * base.hy + gap

    grids: list[HeightGrid] = []
    origins: list[tuple[float, float, float]] = []
    for member in range(count):
        row, column = divmod(member, columns)
        offset_x = column * pitch_x
        offset_y = row * pitch_y
        grids.append(base.translated(center_x=base.center_x + offset_x, center_y=base.center_y + offset_y))
        origins.append((offset_x, offset_y, 0.0))
    return TileLayout(grids=tuple(grids), origins=tuple(origins), gap=gap)
