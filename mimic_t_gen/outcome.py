"""What a rollout says: per environment, then per terrain tile.

Plain tensor records with no dependency on the simulator. The motion command fills in
an :class:`EpisodeLedger` per environment, :func:`aggregate` groups it by tile into a
:class:`TerrainOutcome`, and the sculptor only ever sees the latter.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeLedger:
    """Episodes that finished during one rollout, per environment.

    All tensors are shaped ``(num_envs,)``. Everything is a sum or a count, never an
    average, so ledgers of consecutive rollouts add exactly.
    """

    episodes: torch.Tensor
    anchor_z_error_sum_m: torch.Tensor
    """Sum over finished episodes of each episode's mean absolute anchor height error."""
    steps_sum: torch.Tensor
    failures: torch.Tensor
    timeouts: torch.Tensor
    immediate_failures: torch.Tensor
    """Episodes that failed on their first step: terrain holding the robot above the
    reference pose it was spawned in."""
    steps: torch.Tensor
    """Every step of the rollout, finished episode or not; the denominator of the
    per-step counts."""
    left_foot_contact_steps: torch.Tensor
    right_foot_contact_steps: torch.Tensor
    support_steps: torch.Tensor
    """Steps with at least one body loaded by the terrain."""
    contact_mimic_sum: torch.Tensor
    """Sum over steps of how close that step's contacts landed to the reference."""
    contact_samples: torch.Tensor
    """Settled steps, touching the terrain or not."""
    contact_touch_samples: torch.Tensor
    """Settled steps with at least one terrain contact."""


@dataclass(frozen=True)
class TerrainOutcome:
    """One window's evidence, one row per terrain tile.

    Scalars are shaped ``(num_members,)`` and average over the environments on each
    tile; the grids are shaped ``(num_members, nrow, ncol)`` and are present only for
    the window a tile is scored on.
    """

    anchor_z_error_m: torch.Tensor
    episode_steps: torch.Tensor
    failure_rate: torch.Tensor
    immediate_failure_rate: torch.Tensor
    support_rate: torch.Tensor
    """Share of steps with any body loaded by the terrain."""
    foot_contact_rate: torch.Tensor
    """Mean over the two feet of the share of steps each is loaded."""
    episodes: torch.Tensor
    """How many episodes each average rests on. Zero means the row is empty."""
    contact_mimic: torch.Tensor
    """Contact mimic averaged over all settled steps; a step touching nothing scores zero."""
    contact_mimic_touching: torch.Tensor
    """Contact mimic averaged over the settled steps that touched the terrain, which is
    what the objective scores: an airborne step neither helps nor hurts."""
    body_z_error_grid: torch.Tensor | None = None
    """Mean signed height error of the bodies touching each cell one step after a reset."""
    body_z_error_count: torch.Tensor | None = None
    """Samples behind each cell of the grid above; zero is no evidence."""
    contact_count: torch.Tensor | None = None
    """Body-steps each cell carried."""
    credit_sum: torch.Tensor | None = None
    """Contact mimic summed over those contacts, weighted by ``contact_weight``."""
    contact_weight: torch.Tensor | None = None
    """Weight behind each cell's credit."""
    window_weight: torch.Tensor | None = None
    """Weight of the contacts made in the first steps after a reset (the reset window)."""
    window_dz_sum: torch.Tensor | None = None
    """Their height miss against the reference, robot minus reference, summed with that weight."""
    halves: tuple[TerrainOutcome, TerrainOutcome] | None = None
    """The same window aggregated over two disjoint halves of the environments; their
    difference measures the window's sampling noise."""

    @property
    def num_members(self) -> int:
        return int(self.anchor_z_error_m.shape[0])

    def describe(self, member: int) -> dict[str, float]:
        return {
            "anchor_z_error_m": float(self.anchor_z_error_m[member]),
            "episode_steps": float(self.episode_steps[member]),
            "failure_rate": float(self.failure_rate[member]),
            "immediate_failure_rate": float(self.immediate_failure_rate[member]),
            "support_rate": float(self.support_rate[member]),
            "foot_contact_rate": float(self.foot_contact_rate[member]),
            "contact_mimic": float(self.contact_mimic[member]),
            "episodes": float(self.episodes[member]),
            "contact_mimic_touching": float(self.contact_mimic_touching[member]),
        }

    def metrics(self, prefix: str = "Terrain") -> dict[str, float]:
        """Flatten to scalars for the training log."""
        flat: dict[str, float] = {}
        for member in range(self.num_members):
            for name, value in self.describe(member).items():
                flat[f"{prefix}/{member}/{name}"] = value
        return flat


def aggregate(
    ledger: EpisodeLedger,
    member_index: torch.Tensor,
    num_members: int,
    *,
    error_grid: tuple[torch.Tensor, ...] | None = None,
) -> TerrainOutcome:
    """Group a per-environment ledger by terrain tile.

    Args:
        ledger: as returned by ``MimicMotionCommand.take_episode_ledger``.
        member_index: which tile each environment is on, shape ``(num_envs,)``.
        num_members: how many tiles there are.
        error_grid: the seven per-tile grids of ``BodyErrorRaster.take``, passed through.

    Episode averages are weighted by episode count, so an environment whose episode
    spans the whole rollout does not dilute them with a zero.
    """
    if member_index.shape[0] != ledger.episodes.shape[0]:
        raise ValueError(f"ledger covers {ledger.episodes.shape[0]} environments, index covers {member_index.shape[0]}")
    index = member_index.to(ledger.episodes.device, torch.long)

    def by_member(values: torch.Tensor) -> torch.Tensor:
        totals = torch.zeros(num_members, device=values.device, dtype=torch.float32)
        return totals.index_add_(0, index, values.float())

    episodes = by_member(ledger.episodes)
    steps = by_member(ledger.steps)
    per_episode = episodes.clamp(min=1.0)
    per_step = steps.clamp(min=1.0)
    feet = by_member(ledger.left_foot_contact_steps) + by_member(ledger.right_foot_contact_steps)
    touching = by_member(ledger.contact_mimic_sum) / by_member(ledger.contact_touch_samples).clamp(min=1.0)
    grids = (None,) * 7 if error_grid is None else error_grid
    return TerrainOutcome(
        anchor_z_error_m=by_member(ledger.anchor_z_error_sum_m) / per_episode,
        episode_steps=by_member(ledger.steps_sum) / per_episode,
        failure_rate=by_member(ledger.failures) / per_episode,
        immediate_failure_rate=by_member(ledger.immediate_failures) / per_episode,
        support_rate=by_member(ledger.support_steps) / per_step,
        foot_contact_rate=0.5 * feet / per_step,
        contact_mimic=by_member(ledger.contact_mimic_sum) / by_member(ledger.contact_samples).clamp(min=1.0),
        episodes=episodes,
        contact_mimic_touching=touching,
        body_z_error_grid=grids[0],
        body_z_error_count=grids[1],
        contact_count=grids[2],
        credit_sum=grids[3],
        contact_weight=grids[4],
        window_weight=grids[5],
        window_dz_sum=grids[6],
    )
