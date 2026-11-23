"""The terrain representation: a vertex-sampled height grid laid out as Newton's ``Heightfield``.

* ``ncol`` samples span ``[-hx, +hx]`` and ``nrow`` samples span ``[-hy, +hy]`` in the
  field's local frame, with samples on both boundaries.
* Data is indexed ``[row, col] == [y, x]``, row-major.
* Heights are metres here and are normalized to ``[0, 1]`` only at the simulator
  boundary, ``z = min_z + u * (max_z - min_z)``.

``[min_z, max_z]`` is the normalization window. It is fixed when the field is built, so
height edits at run time are pure writes into the elevation array and never touch the
collision bounds Newton bakes at finalize time.
"""

from __future__ import annotations

import numpy as np
import torch
from dataclasses import dataclass

_MIN_SAMPLES = 2


@dataclass(frozen=True)
class HeightGrid:
    """Geometry and normalization window of one terrain tile. Carries no heights."""

    nrow: int
    """Samples along +Y."""
    ncol: int
    """Samples along +X."""
    hx: float
    """Half extent along X; the tile spans ``center_x +/- hx``."""
    hy: float
    """Half extent along Y."""
    center_x: float
    center_y: float
    min_z: float
    """World Z encoded by a normalized value of 0."""
    max_z: float
    """World Z encoded by a normalized value of 1."""

    def __post_init__(self) -> None:
        # Newton stores the window as float32; snapping here keeps metric heights and the
        # simulator's decoded heights in exact agreement.
        object.__setattr__(self, "min_z", float(np.float32(self.min_z)))
        object.__setattr__(self, "max_z", float(np.float32(self.max_z)))
        if self.nrow < _MIN_SAMPLES or self.ncol < _MIN_SAMPLES:
            raise ValueError(f"height grid needs at least {_MIN_SAMPLES} samples per axis, got {self.shape}")
        if self.hx <= 0.0 or self.hy <= 0.0:
            raise ValueError(f"height grid half extents must be positive, got hx={self.hx}, hy={self.hy}")
        if not self.max_z > self.min_z:
            raise ValueError(
                f"height grid normalization window must be non-degenerate, got [{self.min_z}, {self.max_z}]"
            )

    @property
    def shape(self) -> tuple[int, int]:
        """``(nrow, ncol)``, matching the ``[row, col] == [y, x]`` layout."""
        return (self.nrow, self.ncol)

    @property
    def num_vertices(self) -> int:
        return self.nrow * self.ncol

    @property
    def dx(self) -> float:
        """Cell size along X. Newton derives this the same way."""
        return 2.0 * self.hx / (self.ncol - 1)

    @property
    def dy(self) -> float:
        return 2.0 * self.hy / (self.nrow - 1)

    @property
    def x_min(self) -> float:
        return self.center_x - self.hx

    @property
    def x_max(self) -> float:
        return self.center_x + self.hx

    @property
    def y_min(self) -> float:
        return self.center_y - self.hy

    @property
    def y_max(self) -> float:
        return self.center_y + self.hy

    @property
    def window(self) -> float:
        """Height of the normalization window, in metres."""
        return self.max_z - self.min_z

    def translated(self, *, center_x: float, center_y: float) -> HeightGrid:
        """The same grid centred elsewhere; used to lay out the tiles."""
        return HeightGrid(
            nrow=self.nrow,
            ncol=self.ncol,
            hx=self.hx,
            hy=self.hy,
            center_x=center_x,
            center_y=center_y,
            min_z=self.min_z,
            max_z=self.max_z,
        )

    def normalize(self, heights_m: torch.Tensor) -> torch.Tensor:
        """Metres to the ``[0, 1]`` encoding, clamped to the window."""
        self.check_shape(heights_m)
        return ((heights_m - self.min_z) / self.window).clamp_(0.0, 1.0)

    def denormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        """The ``[0, 1]`` encoding back to metres."""
        self.check_shape(normalized)
        return normalized * self.window + self.min_z

    def check_shape(self, values: torch.Tensor) -> None:
        if tuple(values.shape[-2:]) != self.shape:
            raise ValueError(f"expected trailing shape {self.shape}, got {tuple(values.shape)}")

    def window_spanning_ramp(self) -> np.ndarray:
        """A placeholder whose extremes are exactly ``min_z`` and ``max_z``.

        ``newton.Heightfield`` renormalizes its data by the data's own extremes, so the
        reliable way to pin the window is to hand it data that spans the window exactly.
        Real heights are installed once the model exists.
        """
        ramp = np.linspace(self.min_z, self.max_z, self.num_vertices, dtype=np.float32)
        return ramp.reshape(self.nrow, self.ncol)
