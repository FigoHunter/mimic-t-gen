"""Terrain geometry, tile planning, the geometric ceiling and per-cell evidence.

``hfield`` writes heights into the simulator and is imported separately, after the app
has started.
"""

from __future__ import annotations

from .grid import HeightGrid
from .layout import TileLayout, tile_layout
from .plan import TileCfg, TilePlan, plan_tile

__all__ = ["HeightGrid", "TileCfg", "TileLayout", "TilePlan", "plan_tile", "tile_layout"]
