"""A visual-only mesh of the terrain the physics is using.

Collision reads ``model.heightfield_elevations`` on every query, but the Newton viewer turns
a heightfield into a mesh once, when it receives the model. The heightfield is registered
with a placeholder ramp spanning its normalization window and the real heights arrive later
through ``TerrainField.install``, so the viewer would draw that ramp for the whole run.

This overlay is rebuilt from the heights read back from the simulator, so the picture and
the collision cannot disagree. It carries no collision and no physics state.

Must be imported after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

import hashlib
import numpy as np
import torch
import warp as wp
from dataclasses import dataclass

from ..terrain.grid import HeightGrid

TERRAIN_RGB = (0.24, 0.52, 0.22)


@dataclass
class _Buffers:
    points: wp.array
    indices: wp.array
    normals: wp.array
    revision: int


def render_geometry(grid: HeightGrid, heights_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, fixed triangle indices and normals, in world metres.

    The grid already sits where its tile is (``tile_layout`` places each one), so nothing
    is offset here.
    """
    x = np.linspace(grid.x_min, grid.x_max, grid.ncol, dtype=np.float32)
    y = np.linspace(grid.y_min, grid.y_max, grid.nrow, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    points = np.stack((xx, yy, heights_m), axis=-1).reshape(-1, 3)

    row = np.arange(grid.nrow - 1, dtype=np.int32)[:, None]
    col = np.arange(grid.ncol - 1, dtype=np.int32)[None, :]
    p00 = row * grid.ncol + col
    p10, p01 = p00 + 1, p00 + grid.ncol
    p11 = p01 + 1
    indices = np.stack((p00, p10, p11, p00, p11, p01), axis=-1).reshape(-1)

    # Normals from the surface gradient, so a dug region shades as a slope, not as flat ground.
    gradient_y, gradient_x = np.gradient(heights_m, grid.dy, grid.dx)
    normals = np.stack((-gradient_x, -gradient_y, np.ones_like(heights_m)), axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1.0e-8)
    return (
        np.ascontiguousarray(points, dtype=np.float32),
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(normals, dtype=np.float32),
    )


class TerrainMesh:
    """One tile's surface, following the heights installed on it."""

    def __init__(self, grid: HeightGrid, *, name: str) -> None:
        self.grid = grid
        self.name = name if str(name).startswith("/") else f"/{name}"
        self._points: np.ndarray | None = None
        self._indices: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._sha256 = ""
        self._revision = 0
        self._by_device: dict[str, _Buffers] = {}
        self._logged: dict[int, int] = {}

    @property
    def sha256(self) -> str:
        """Of the heights being drawn, comparable with the install receipt's."""
        return self._sha256

    def update(self, heights_m: torch.Tensor) -> None:
        """Take the heights currently installed on this tile."""
        self.grid.check_shape(heights_m)
        height = np.ascontiguousarray(heights_m.detach().cpu().numpy(), dtype=np.float32)
        digest = hashlib.sha256(height.tobytes()).hexdigest()
        if digest == self._sha256:
            return
        self._points, self._indices, self._normals = render_geometry(self.grid, height)
        self._sha256 = digest
        self._revision += 1

    def _buffers(self, viewer) -> _Buffers:
        device = str(viewer.device)
        buffers = self._by_device.get(device)
        if buffers is None:
            buffers = _Buffers(
                points=wp.array(self._points, dtype=wp.vec3, device=viewer.device),
                indices=wp.array(self._indices, dtype=wp.int32, device=viewer.device),
                normals=wp.array(self._normals, dtype=wp.vec3, device=viewer.device),
                revision=self._revision,
            )
            self._by_device[device] = buffers
        elif buffers.revision != self._revision:
            buffers.points.assign(self._points)
            buffers.normals.assign(self._normals)
            buffers.revision = self._revision
        return buffers

    def log(self, viewer, *, color=TERRAIN_RGB) -> bool:
        """Upload or update the mesh in one viewer. True if anything was sent."""
        if viewer is None or self._points is None:
            return False
        if self._logged.get(id(viewer)) == self._revision and self.name in getattr(viewer, "objects", {}):
            return False
        buffers = self._buffers(viewer)
        viewer.log_mesh(
            self.name,
            buffers.points,
            buffers.indices,
            normals=buffers.normals,
            color=color,
            roughness=0.9,
            metallic=0.0,
        )
        self._logged[id(viewer)] = self._revision
        return True
