"""When each tile changes its terrain.

A terrain window is many learning iterations long, because one iteration is a couple of
dozen steps and says almost nothing about a terrain. If every tile changed at the same
iteration, the window length would also be the sculptor's clock: adding tiles adds
samples to each update, not updates.

The tiles are therefore split into phase groups whose windows are offset. A group comes
due every ``iterations / phases`` iterations, each after a full window of evidence, so
the sculptor steps more often while every tile is still judged on the same amount of
evidence. Only a fraction of the tiles change at any one boundary, which also keeps the
imitation policy's world close to stationary. ``phases=1`` is the synchronous schedule.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass(frozen=True)
class PhasePlan:
    """Which tiles come due at which learning iteration."""

    num_members: int
    iterations: int
    """Learning iterations each tile is measured for before it is scored."""
    phases: int = 1
    """How many groups the tiles are split into. One is the synchronous schedule."""

    def __post_init__(self) -> None:
        if self.num_members < 1:
            raise ValueError(f"need at least one tile, got {self.num_members}")
        if self.iterations < 1:
            raise ValueError(f"a window is at least one iteration, got {self.iterations}")
        if not 1 <= self.phases <= self.iterations:
            raise ValueError(f"phases must be in [1, {self.iterations}], got {self.phases}")
        if self.phases > self.num_members:
            raise ValueError(f"{self.phases} phases cannot be spread over {self.num_members} tiles")

    @property
    def group(self) -> torch.Tensor:
        """Phase group of each tile, shaped ``(num_members,)``.

        Round robin rather than contiguous blocks, so any prefix of the tiles covers the
        phases evenly; the reference tiles are the first ``phases`` tiles for this reason.
        """
        return torch.arange(self.num_members) % self.phases

    @property
    def offset(self) -> torch.Tensor:
        """The first iteration each group comes due at, shaped ``(phases,)``.

        Spread over one window with the last group landing exactly on it, so ``phases=1``
        is the synchronous schedule. The first window of an early group is shorter than
        the rest; it measures the starting surface, which nothing is judged by yet.
        """
        spread = torch.arange(1, self.phases + 1) * self.iterations
        return torch.div(spread, self.phases, rounding_mode="floor").clamp(1, self.iterations)

    def due(self, iteration: int) -> torch.Tensor:
        """Mask of the tiles whose window closes at the end of ``iteration`` (counted from one)."""
        first = self.offset[self.group]
        started = iteration >= first
        return started & ((iteration - first) % self.iterations == 0)

    def window(self, member: int) -> int:
        """How many iterations of evidence this tile's first score rests on."""
        return int(self.offset[int(self.group[member])])

    def describe(self) -> dict[str, float]:
        return {
            "num_members": float(self.num_members),
            "iterations": float(self.iterations),
            "phases": float(self.phases),
            "members_due_per_iteration": self.num_members / float(self.iterations),
        }
