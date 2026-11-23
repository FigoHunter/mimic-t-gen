"""Environment origins for a population of terrain tiles.

The terrain itself is not a scene entity: it is a set of global Newton heightfield
shapes injected at model build time. What the scene still has to provide is the
per-environment origin that decides which tile each robot's reference motion lands
on, and there is no way to supply custom origins to ``InteractiveScene`` other
than through a terrain importer -- ``env_origins`` is read-only and otherwise comes
from a fixed grid.

So this is a terrain importer that imports no terrain. It exists purely to hand the
scene a ``(1, M, 3)`` origin table, which the base class turns into contiguous
environment groups, one per tile of ``num_envs // M`` environments each. The origins
themselves come from :func:`mimic_t_gen.terrain.layout.tile_layout`.

Environments within a group share an origin, which is safe because they are
separate Newton worlds and cannot collide with each other; the tiles they do share
are global shapes and collide with all worlds alike. Set ``env_spacing`` to zero so
the clone transforms collapse onto the same origins, since cloning uses the grid
pose rather than ``env_origins``. Nothing in this task has per-environment static
geometry, and the robot root is rewritten from ``env_origins`` on every reset.
"""

from __future__ import annotations

import torch
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass


class TileOrigins(TerrainImporter):
    """A terrain importer that only assigns origins."""

    cfg: TileOriginsCfg

    def __init__(self, cfg: TileOriginsCfg) -> None:
        if not cfg.tile_origins:
            raise ValueError("TileOriginsCfg.tile_origins must list at least one origin")
        if cfg.num_envs % len(cfg.tile_origins) != 0:
            raise ValueError(
                f"num_envs ({cfg.num_envs}) must divide evenly among {len(cfg.tile_origins)} terrain tiles so that"
                " members are compared on equal sample counts"
            )
        # Deliberately does not call super().__init__: that would import a mesh,
        # a plane or a USD stage. The base class state it does establish is only
        # these five attributes plus the origin table.
        self.cfg = cfg
        self.device = sim_utils.SimulationContext.instance().device  # type: ignore[union-attr]
        self.terrain_prim_paths = []
        self.terrain_origins = None
        self.env_origins = None
        self._terrain_flat_patches = {}

        origins = torch.tensor(cfg.tile_origins, dtype=torch.float, device=self.device)
        self.configure_env_origins(origins.reshape(1, len(cfg.tile_origins), 3))
        self.set_debug_vis(cfg.debug_vis)

    @property
    def num_members(self) -> int:
        return len(self.cfg.tile_origins)

    @property
    def member_index(self) -> torch.Tensor:
        """Which tile each environment is on. Shape ``(num_envs,)``.

        The base class computes this as ``terrain_types`` when given a curriculum
        origin table; naming it here is what the rest of the package reads.
        """
        return self.terrain_types


@configclass
class TileOriginsCfg(TerrainImporterCfg):
    """Configuration for :class:`TileOrigins`."""

    class_type: type = TileOrigins

    terrain_type: str = "plane"
    """Unused. Kept only because the base configuration validates it."""

    tile_origins: list[tuple[float, float, float]] = MISSING
    """One origin per terrain tile, in world coordinates."""
