"""Register terrain tiles with Newton and locate their elevation storage.

Terrain is a set of global Newton heightfield shapes (``body == -1``, world ``-1``).
MuJoCo-Warp's ``hfield_data`` has no world dimension, so one tile cannot hold different
heights per world, but distinct tiles are fine; and a shape in world ``-1`` collides
with every world. A handful of tiles laid out on an XY grid, with many environments on
each, therefore gives a population of terrains without copying the terrain per
environment.

Lifecycle, in the order Newton drives it during ``sim.reset()``:

1. ``MODEL_INIT``: the builder exists; tiles are added here.
2. ``finalize()``: elevations are concatenated into one flat array.
3. ``PHYSICS_READY``: the model exists; each tile's slice can be located.
4. Solver construction: only now does MuJoCo-Warp exist, so its offsets are resolved
   lazily, on the first write.

Must be imported after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

import newton
import warp as wp
from dataclasses import dataclass, field, replace
from typing import Sequence

from isaaclab.physics import PhysicsEvent
from isaaclab_newton.physics import NewtonManager

from ..terrain.grid import HeightGrid
from .readout import TILE_LABEL_PREFIX


@dataclass
class TileHandle:
    """Where one tile's elevations live, in both backends."""

    member: int
    grid: HeightGrid
    shape_index: int = -1
    label: str = ""
    newton_offset: int = -1
    """Start index into ``Model.heightfield_elevations``."""
    mujoco_offset: int | None = None
    """Start index into ``mjw_model.hfield_data``, once the solver exists."""

    @property
    def size(self) -> int:
        return self.grid.num_vertices

    def newton_slice(self) -> slice:
        if self.newton_offset < 0:
            raise RuntimeError(f"tile {self.member} has no Newton offset yet; PHYSICS_READY has not run")
        return slice(self.newton_offset, self.newton_offset + self.size)

    def mujoco_slice(self) -> slice:
        if self.mujoco_offset is None:
            raise RuntimeError(f"tile {self.member} has no MuJoCo offset")
        return slice(self.mujoco_offset, self.mujoco_offset + self.size)


@dataclass
class TerrainTiles:
    """Registers tiles and keeps track of their storage.

    Construct before ``sim.reset()`` and keep a reference alive: callbacks are held
    weakly.
    """

    grids: Sequence[HeightGrid]
    visible: bool = True
    """Whether the shape is drawn. False when the terrain is drawn from the installed heights
    instead (:mod:`.terrain_mesh`), the only drawing that matches what collision reads."""
    handles: list[TileHandle] = field(default_factory=list)
    _registered: bool = False
    _mujoco_bound: bool = False

    def __post_init__(self) -> None:
        if not self.grids:
            raise ValueError("at least one terrain tile is required")
        spans = {(g.nrow, g.ncol) for g in self.grids}
        if len(spans) != 1:
            raise ValueError(f"all tiles must share a resolution, got {spans}")
        self.handles = [TileHandle(member=i, grid=g) for i, g in enumerate(self.grids)]

    @property
    def num_members(self) -> int:
        return len(self.handles)

    def register(self) -> None:
        """Hook the lifecycle. Call once, before ``sim.reset()``."""
        if self._registered:
            raise RuntimeError("terrain tiles are already registered")
        NewtonManager.register_callback(self._on_model_init, PhysicsEvent.MODEL_INIT, name="terrain_tiles_build")
        NewtonManager.register_callback(self._on_physics_ready, PhysicsEvent.PHYSICS_READY, name="terrain_tiles_bind")
        self._registered = True
        global _ACTIVE
        _ACTIVE = self

    def _on_model_init(self, payload=None) -> None:
        # The builder has no public accessor; it only exists between MODEL_INIT and
        # finalize, which is this callback's window.
        builder = NewtonManager._builder
        if builder is None:
            raise RuntimeError("MODEL_INIT fired without a builder")
        # A viewer bakes the shape's geometry once, from the placeholder ramp, and never
        # re-reads it; left visible it draws a slope the physics does not have.
        cfg = replace(builder.default_shape_cfg, is_visible=self.visible)
        for handle in self.handles:
            grid = handle.grid
            # Heightfield renormalizes its data by the data's own extremes, so the asset
            # is built from a ramp spanning the window exactly; real heights arrive
            # through TerrainField.install once the model exists.
            asset = newton.Heightfield(
                data=grid.window_spanning_ramp(),
                nrow=grid.nrow,
                ncol=grid.ncol,
                hx=grid.hx,
                hy=grid.hy,
            )
            handle.label = f"{TILE_LABEL_PREFIX}_{handle.member}"
            handle.shape_index = builder.add_shape_heightfield(
                xform=wp.transform(wp.vec3(grid.center_x, grid.center_y, 0.0), wp.quat_identity()),
                heightfield=asset,
                cfg=cfg,
                label=handle.label,
            )

    def _on_physics_ready(self, payload=None) -> None:
        model = NewtonManager.get_model()
        if not model.has_heightfields:
            raise RuntimeError("model reports no heightfields after registering terrain tiles")
        shape_hfield_index = model.shape_heightfield_index.numpy()
        heightfield_data = model.heightfield_data.numpy()
        for handle in self.handles:
            hfield_index = int(shape_hfield_index[handle.shape_index])
            if hfield_index < 0:
                raise RuntimeError(f"terrain tile {handle.member} was not finalized as a heightfield")
            entry = heightfield_data[hfield_index]
            handle.newton_offset = int(entry["data_offset"])
            self._check_finalized_geometry(handle, entry)

    def _check_finalized_geometry(self, handle: TileHandle, entry) -> None:
        """Fail if finalize disagrees with the grid: a mismatched window would decode every
        height to the wrong place."""
        grid = handle.grid
        mismatches = []
        for name, expected, actual in (
            ("nrow", grid.nrow, int(entry["nrow"])),
            ("ncol", grid.ncol, int(entry["ncol"])),
        ):
            if expected != actual:
                mismatches.append(f"{name}: grid says {expected}, model says {actual}")
        for name, expected, actual in (
            ("hx", grid.hx, float(entry["hx"])),
            ("hy", grid.hy, float(entry["hy"])),
            ("min_z", grid.min_z, float(entry["min_z"])),
            ("max_z", grid.max_z, float(entry["max_z"])),
        ):
            if abs(expected - actual) > 1e-5:
                mismatches.append(f"{name}: grid says {expected}, model says {actual}")
        if mismatches:
            raise RuntimeError(f"terrain tile {handle.member} geometry does not match the grid: {mismatches}")

    def bind_mujoco(self) -> bool:
        """Resolve MuJoCo-Warp offsets; returns whether MuJoCo-Warp storage is in play.

        Safe to call repeatedly.
        """
        if self._mujoco_bound:
            return self.handles[0].mujoco_offset is not None
        solver = NewtonManager._solver
        if solver is None:
            raise RuntimeError("cannot bind MuJoCo storage before the solver is constructed")
        mjw_model = getattr(solver, "mjw_model", None)
        mj_model = getattr(solver, "mj_model", None)
        if mjw_model is None or mj_model is None:
            self._mujoco_bound = True
            return False

        import mujoco

        model = NewtonManager.get_model()
        adr = mjw_model.hfield_adr.numpy()
        nrow = mjw_model.hfield_nrow.numpy()
        ncol = mjw_model.hfield_ncol.numpy()
        for handle in self.handles:
            # The exporter names each asset after the shape it came from.
            name = f"{model.shape_label[handle.shape_index].replace('/', '_')}_{handle.shape_index}"
            hfield_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_HFIELD, name)
            if hfield_id < 0:
                raise RuntimeError(
                    f"terrain tile {handle.member} has no MuJoCo heightfield named {name!r}; "
                    "contacts would use the build-time terrain while sensors saw the live one"
                )
            if (int(nrow[hfield_id]), int(ncol[hfield_id])) != (handle.grid.nrow, handle.grid.ncol):
                raise RuntimeError(
                    f"terrain tile {handle.member} resolution differs in MuJoCo: "
                    f"{(int(nrow[hfield_id]), int(ncol[hfield_id]))} vs {handle.grid.shape}"
                )
            handle.mujoco_offset = int(adr[hfield_id])
        self._mujoco_bound = True
        return True

    def newton_elevations(self) -> wp.array:
        return NewtonManager.get_model().heightfield_elevations

    def mujoco_elevations(self) -> wp.array | None:
        solver = NewtonManager._solver
        mjw_model = getattr(solver, "mjw_model", None) if solver is not None else None
        return None if mjw_model is None else mjw_model.hfield_data


_ACTIVE: "TerrainTiles | None" = None
"""The tiles this process registered, for observation terms built by the environment's
managers, which cannot be handed objects created outside the configuration."""


def active_tiles() -> "TerrainTiles":
    """The registered tiles, for code that runs inside the environment."""
    if _ACTIVE is None:
        raise RuntimeError("no terrain tiles registered; TerrainTiles.register() runs before the environment")
    return _ACTIVE
