"""Gaussian smoothing of a tile-shaped field, with its width in metres."""

from __future__ import annotations

import math
import torch

from ..terrain.grid import HeightGrid


def gaussian_blur(field: torch.Tensor, grid: HeightGrid, sigma_m: float) -> torch.Tensor:
    """Blur an ``(nrow, ncol)`` field by a Gaussian of ``sigma_m`` metres.

    Separable, because a Gaussian is, and normalized over the taps that exist, so the
    tile's edge is averaged over its own neighbours rather than towards zero. The width is
    in metres, so refining the sampling grid does not change the blur.
    """
    taps = max(1, int(math.ceil(3.0 * sigma_m / min(grid.dx, grid.dy))))
    offsets = torch.arange(-taps, taps + 1, dtype=torch.float32, device=field.device)
    kernel_y = torch.exp(-0.5 * (offsets * grid.dy / sigma_m) ** 2)
    kernel_x = torch.exp(-0.5 * (offsets * grid.dx / sigma_m) ** 2)
    kernel_y = kernel_y / kernel_y.sum()
    kernel_x = kernel_x / kernel_x.sum()

    value = field[None, None]
    ones = torch.ones_like(value)
    pad = (taps, taps, taps, taps)
    value = torch.nn.functional.pad(value, pad, mode="constant", value=0.0)
    ones = torch.nn.functional.pad(ones, pad, mode="constant", value=0.0)
    for weights, shape in ((kernel_y, (1, 1, 2 * taps + 1, 1)), (kernel_x, (1, 1, 1, 2 * taps + 1))):
        tap = weights.reshape(shape)
        value = torch.nn.functional.conv2d(value, tap)
        ones = torch.nn.functional.conv2d(ones, tap)
    return (value / ones.clamp(min=1e-8))[0, 0]
