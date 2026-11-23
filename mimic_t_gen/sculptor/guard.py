"""Keep the sculptor from making a tile worse and staying there.

Every exploration tile installs edits it has not tried, so some are worse than what it
had. The guard keeps, per tile, the best surface measured and its paired score -- the
score against the reference tile of the same window, so the imitation policy's own
progress, which moves every tile alike, does not decide what is kept. Once a tile has
scored below that best in ``patience`` windows since the best was set or reinstalled, its
next boundary installs the best surface again, and the sculptor is told so that the search
restarts from it.

Consolidation puts every tile, reference tiles included, on the best surface any tile
has measured. The imitation policy is one policy over all the tiles, so tiles that drift
apart ask it to fit several worlds at once; this collapses them back to one surface for
the search to open up again.
"""

from __future__ import annotations

import torch

from ..outcome import TerrainOutcome
from ..terrain.grid import HeightGrid
from .sculptor import TerrainSculptor


class GuardedSculptor:
    """A sculptor that falls back to its best measured surface after a regression."""

    def __init__(self, inner: TerrainSculptor, *, patience: int = 2) -> None:
        """
        Args:
            inner: the sculptor proposing the edits.
            patience: windows a tile may score below its best before it is reverted.
        """
        self.inner = inner
        self.patience = patience
        self._best_score: list[float | None] = []
        """Each tile's best paired score: the mean of every window measured on its best surface."""
        self._best_heights: list[torch.Tensor | None] = []
        self._last_heights: list[torch.Tensor | None] = []
        self._strikes: list[int] = []
        self._best_count: list[int] = []
        """Windows measured on each tile's best surface."""
        self._on_best: list[bool] = []
        """Whether the surface installed on each tile is its best one."""
        self._reverts = 0
        self._stale: set[int] = set()
        """Tiles whose next closing window ran before a consolidated surface was installed."""
        self._skipped_windows = 0

    @property
    def wants_error_grid(self) -> bool:
        return self.inner.wants_error_grid

    @property
    def wants_halves(self) -> bool:
        return self.inner.wants_halves

    def _ensure(self, member: int) -> None:
        while len(self._best_score) <= member:
            self._best_score.append(None)
            self._best_heights.append(None)
            self._last_heights.append(None)
            self._strikes.append(0)
            self._best_count.append(0)
            self._on_best.append(False)

    def propose(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """The sculptor's proposal, or the tile's best surface once it has run out of patience."""
        self._ensure(member)
        if self._strikes[member] >= self.patience and self._best_heights[member] is not None:
            self._strikes[member] = 0
            self._reverts += 1
            heights = self._best_heights[member].clone()
            self.inner.forget(member, heights)
        else:
            heights = self.inner.propose(grid, member)
        self._last_heights[member] = heights.detach().clone()
        best = self._best_heights[member]
        self._on_best[member] = best is not None and torch.equal(heights, best)
        return heights

    def committed(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """The best surface measured on the tile, or the sculptor's retained one before any."""
        self._ensure(member)
        best = self._best_heights[member]
        if best is None:
            return self.inner.committed(grid, member)
        return best.clone()

    def observe(self, outcome: TerrainOutcome) -> dict[str, float]:
        metrics = dict(self.inner.observe(outcome))
        for member in range(outcome.num_members):
            self._ensure(member)
            if outcome.episodes[member] <= 0:
                # No episodes is no evidence, not a score of zero: the tile's window is still open.
                continue
            stale = member in self._stale
            self._stale.discard(member)
            if stale:
                self._skipped_windows += 1
                continue
            heights = self._last_heights[member]
            if heights is None:
                # Nothing proposed yet, so there is no surface this score belongs to.
                continue
            # Already net of shape, against the reference measured in the same window.
            paired = self.inner.last_advantage.get(member)
            if paired is None:
                continue
            score = float(paired)
            best = self._best_score[member]
            if best is not None and self._on_best[member]:
                # The best surface measured again: its score is the mean of its windows, so a
                # lucky first window is diluted rather than kept, and no strike is spent.
                count = self._best_count[member]
                self._best_score[member] = (best * count + score) / (count + 1)
                self._best_count[member] = count + 1
            elif best is None or score > best:
                self._best_score[member] = score
                self._best_heights[member] = heights.clone()
                self._best_count[member] = 1
                self._strikes[member] = 0
            elif score < best:
                self._strikes[member] += 1
            metrics[f"Guard/{member}/guard_best_score"] = float(self._best_score[member])
            metrics[f"Guard/{member}/guard_strikes"] = float(self._strikes[member])
            metrics[f"Guard/{member}/guard_best_windows"] = float(self._best_count[member])
        metrics["Guard/guard_reverts"] = float(self._reverts)
        metrics["Guard/adopted_windows_skipped"] = float(self._skipped_windows)
        return metrics

    def consolidate(self) -> dict[str, float]:
        """Put every tile on the best surface any of them has measured.

        Paired scores were counted against the surface the reference tiles held until now;
        from here the winner is that surface, so every tile starts again from zero. A
        reference tile scores zero against itself, so unless some tile has beaten its
        reference the winner is a reference and the surface it held is installed again.
        Each tile takes the surface at its own next boundary, so the window that closes
        there still ran on the one it replaces and is not scored.
        """
        scored = [
            member
            for member in range(len(self._best_score))
            if self._best_score[member] is not None and self._best_heights[member] is not None
        ]
        if not scored:
            return {}
        winner = max(scored, key=lambda member: self._best_score[member])
        heights = self._best_heights[winner]
        won = float(self._best_score[winner])
        targets = list(range(len(self._best_score)))
        for member in targets:
            self._best_score[member] = 0.0
            self._best_heights[member] = heights.clone()
            self._last_heights[member] = heights.clone()
            self._best_count[member] = 1
            self._on_best[member] = True
            self._strikes[member] = 0
            self.inner.adopt(member, heights)
        self._stale.update(targets)
        return {
            "Guard/consolidated_from": float(winner),
            "Guard/consolidated_score": won,
            "Guard/consolidated_tiles": float(len(targets)),
            "Guard/consolidated_from_control": float(self.inner.is_control(winner)),
        }

    def state_dict(self) -> dict:
        return {
            "inner": self.inner.state_dict(),
            "best_score": list(self._best_score),
            "best_heights": [None if h is None else h.cpu().clone() for h in self._best_heights],
            "last_heights": [None if h is None else h.cpu().clone() for h in self._last_heights],
            "strikes": list(self._strikes),
            "reverts": self._reverts,
            "patience": self.patience,
            "stale": sorted(self._stale),
            "skipped_windows": self._skipped_windows,
            "best_count": list(self._best_count),
            "on_best": list(self._on_best),
        }

    def load_state_dict(self, state: dict) -> None:
        self.inner.load_state_dict(state["inner"])
        self._best_score = list(state["best_score"])
        self._best_heights = [None if h is None else h.clone() for h in state["best_heights"]]
        self._last_heights = [None if h is None else h.clone() for h in state["last_heights"]]
        self._strikes = list(state["strikes"])
        self._reverts = int(state["reverts"])
        self.patience = int(state["patience"])
        self._stale = set(int(member) for member in state["stale"])
        self._skipped_windows = int(state["skipped_windows"])
        self._best_count = list(state["best_count"])
        self._on_best = list(state["on_best"])
