"""The only place terrain heights are written.

Heights live in two arrays that must agree. With MuJoCo-Warp contacts, contact
generation reads ``mjw_model.hfield_data``, while sensors and the height scan read
Newton's ``Model.heightfield_elevations``. Both hold the same normalized ``[0, 1]``
row-major values at different base addresses, so an install writes the same values twice
and checks by hash that the two copies agree.

Must be imported after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

import hashlib
import torch
import warp as wp
from dataclasses import dataclass

from ..runtime.newton_hfield import TerrainTiles
from .grid import HeightGrid


@dataclass(frozen=True)
class InstallReceipt:
    """What actually reached the simulator."""

    member: int
    sha256: str
    """Hash of the normalized values read back from Newton storage."""
    mujoco_sha256: str | None
    """Hash read back from MuJoCo-Warp storage."""
    clamped_samples: int
    """Samples outside the normalization window, clamped into it."""
    min_m: float
    max_m: float

    @property
    def consistent(self) -> bool:
        """Whether both backends hold identical terrain."""
        return self.mujoco_sha256 is None or self.mujoco_sha256 == self.sha256

    def describe(self) -> dict[str, object]:
        return {
            "member": self.member,
            "sha256": self.sha256,
            "mujoco_sha256": self.mujoco_sha256,
            "consistent": self.consistent,
            "clamped_samples": self.clamped_samples,
            "min_m": self.min_m,
            "max_m": self.max_m,
        }


class TerrainField:
    """The live terrain: the tiles and the write path."""

    def __init__(self, tiles: TerrainTiles) -> None:
        self.tiles = tiles
        self._newton = wp.to_torch(tiles.newton_elevations())
        mujoco_array = tiles.mujoco_elevations() if tiles.bind_mujoco() else None
        self._mujoco = None if mujoco_array is None else wp.to_torch(mujoco_array)

    @property
    def num_members(self) -> int:
        return self.tiles.num_members

    def grid(self, member: int) -> HeightGrid:
        return self.tiles.handles[member].grid

    def install(self, member: int, heights_m: torch.Tensor) -> InstallReceipt:
        """Write one tile's ``(nrow, ncol)`` heights in metres, clamped to its window."""
        handle = self.tiles.handles[member]
        grid = handle.grid
        grid.check_shape(heights_m)
        heights = heights_m.to(self._newton.device, torch.float32)

        outside = (heights < grid.min_z) | (heights > grid.max_z)
        clamped = int(outside.sum())
        heights = heights.clamp(grid.min_z, grid.max_z)

        normalized = grid.normalize(heights).reshape(-1)
        self._newton[handle.newton_slice()] = normalized
        if self._mujoco is not None:
            self._mujoco[handle.mujoco_slice()] = normalized

        newton_sha = _sha256(self._newton[handle.newton_slice()])
        mujoco_sha = None if self._mujoco is None else _sha256(self._mujoco[handle.mujoco_slice()])
        return InstallReceipt(
            member=member,
            sha256=newton_sha,
            mujoco_sha256=mujoco_sha,
            clamped_samples=clamped,
            min_m=float(heights.min()),
            max_m=float(heights.max()),
        )

    def install_flat(self, member: int, height_m: float) -> InstallReceipt:
        """Set a whole tile to one height."""
        grid = self.tiles.handles[member].grid
        return self.install(member, torch.full(grid.shape, height_m, device=self._newton.device))

    def read_heights(self, member: int) -> torch.Tensor:
        """Read a tile back from Newton storage, in metres."""
        handle = self.tiles.handles[member]
        normalized = self._newton[handle.newton_slice()].reshape(handle.grid.shape)
        return handle.grid.denormalize(normalized)


def _sha256(values: torch.Tensor) -> str:
    return hashlib.sha256(values.detach().cpu().numpy().tobytes()).hexdigest()
