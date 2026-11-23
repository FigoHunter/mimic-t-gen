"""The terrain cycle: measure each tile for a window, then change that tile once.

One learning iteration is a fragment of an episode, so a tile is measured for a window of
several iterations -- long enough that every environment finishes an episode -- and its
terrain changes only when its own window closes. How the windows of different tiles are
offset is set by the :class:`~mimic_t_gen.runner.schedule.PhasePlan`.

A boundary interrupts nothing. The new surface is written under the running episodes,
and a robot the surface came up under is lifted by the rise beneath it. An episode that
straddles a boundary ran on two terrains and belongs to neither, so it is dropped rather
than scored. Environments on tiles that are not retiring are untouched.

The loop is a single pass: propose, run, score, propose again. Nothing is re-evaluated,
so a window costs exactly one window of simulation.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

from ..outcome import EpisodeLedger, TerrainOutcome, aggregate
from ..sculptor.objective import TerrainOptimizer
from .schedule import PhasePlan

if TYPE_CHECKING:
    # Annotations only: both reach the simulator, and keeping them out of the runtime
    # imports lets the cycle be driven by stand-ins in a test.
    from ..tasks.mimic.mdp.motion_command import MimicMotionCommand
    from ..terrain.hfield import TerrainField


@dataclass(frozen=True)
class CycleCfg:
    """How long a window is, how the windows are offset, and how loud it all is."""

    iterations: int = 96
    """Learning iterations per window."""

    phases: int = 8
    """Phase groups the tiles are split into; a group comes due every
    ``iterations / phases`` iterations."""

    report_every: int = 1
    """Closed windows between console reports. Zero silences them."""

    consolidate_every: int = 10
    """Full sweeps of the tiles (``iterations`` learning iterations each) between putting
    every tile on the best surface measured. Zero never does it.

    The imitation policy is one policy over all the tiles, so the further they drift apart
    the more of its capacity goes on telling them apart; consolidation is periodic for
    this reason. Counting in sweeps puts the trigger on a phase boundary, and each tile
    adopts the consolidated surface at its own next boundary."""


REJECTED_SURFACES = 3
"""Non-finite surfaces in a row after which the run stops: one is a bad proposal and the
tile keeps what it has; several in a row mean the sculptor's own state is gone."""


class TerrainCycle:
    """Drives a terrain sculptor from a training run's iteration boundaries."""

    def __init__(
        self,
        env,
        field: TerrainField,
        command: MimicMotionCommand,
        optimizer: TerrainOptimizer,
        *,
        cfg: CycleCfg = CycleCfg(),
    ) -> None:
        self.env = env
        self.field = field
        self.command = command
        self.optimizer = optimizer
        self.cfg = cfg
        self.num_members = field.num_members
        self.member_index = env.scene.terrain.member_index
        self.plan = PhasePlan(num_members=self.num_members, iterations=cfg.iterations, phases=cfg.phases)
        self._pending: EpisodeLedger | None = None
        self._iteration = 0
        self._cycles = 0
        # Per environment, because with offset phases only the tiles that just retired
        # changed surface; the rest are mid-episode on the surface they had.
        self._drop = torch.zeros_like(self.member_index, dtype=torch.bool)
        self._rejected = 0
        self._consecutive_rejections = 0
        self._reported_bad_surface = False
        self._dropped_episodes = 0
        self._to_consolidate: set[int] = set()
        self.last_outcome: TerrainOutcome | None = None
        self._raster = (
            command.rasterize_body_error(field.grid(0), self.member_index)
            if getattr(optimizer, "wants_error_grid", False)
            else None
        )
        self._halves = alternate_halves(self.member_index) if getattr(optimizer, "wants_halves", False) else None
        # Nothing is installed here: the first window measures the surface the caller
        # installed, and the sculptor's first proposal lands when that window closes.

    def install(self, members: torch.Tensor | None = None) -> dict[str, float]:
        """Ask the sculptor for the given tiles (all, if none) and write the results."""
        metrics: dict[str, float] = {}
        remaining = 0
        lifted = 0.0
        for member in _members(members, self.num_members):
            grid = self.field.grid(member)
            # Right after a consolidation a tile takes the chosen surface rather than a
            # fresh edit on top of it, which would undo the collapse as it is applied.
            if member in self._to_consolidate:
                proposal = self.optimizer.committed(grid, member)
                self._to_consolidate.discard(member)
            else:
                proposal = self.optimizer.propose(grid, member)
            remaining = len(self._to_consolidate)
            if not self._install_if_finite(member, proposal):
                metrics["Terrain/rejected_surfaces"] = float(self._rejected)
                continue
            before = self.field.read_heights(member)
            receipt = self.field.install(member, proposal)
            if not receipt.consistent:
                raise RuntimeError(f"tile {member} differs between Newton and MuJoCo-Warp storage after install")
            lifted = max(lifted, self._lift_onto(member, before))
            metrics[f"Terrain/{member}/height_min_m"] = receipt.min_m
            metrics[f"Terrain/{member}/height_max_m"] = receipt.max_m
            metrics[f"Terrain/{member}/clamped_samples"] = float(receipt.clamped_samples)
        metrics["Terrain/rejected_surfaces"] = float(self._rejected)
        metrics["Terrain/tiles_awaiting_consolidation"] = float(remaining)
        metrics["Terrain/lifted_m"] = lifted
        return metrics

    def _lift_onto(self, member: int, before: torch.Tensor) -> float:
        """Raise any robot the new surface came up under; return the largest lift.

        A surface written under a standing foot would otherwise be a penetration, which
        MuJoCo answers with a large impulse.
        """
        rise = (self.field.read_heights(member) - before).clamp(min=0.0)
        if not bool((rise > 0.0).any()):
            return 0.0
        # Imported here because the module reaches the simulator.
        from ..tasks.mimic.mdp.lift import lift_robots, rise_under_robots

        lift = rise_under_robots(self.env, member, rise)
        lift_robots(self.env, lift)
        return float(lift.max())

    def _install_if_finite(self, member: int, heights: torch.Tensor) -> bool:
        """Whether the surface may be written; a rejected tile keeps the one it has.

        A non-finite height is no surface at all: the robots on the tile fall through it
        and every reward that reads their state becomes non-finite.
        """
        if bool(torch.isfinite(heights).all()):
            self._consecutive_rejections = 0
            return True
        self._rejected += 1
        self._consecutive_rejections += 1
        if not self._reported_bad_surface:
            self._reported_bad_surface = True
            bad = int((~torch.isfinite(heights)).sum())
            print(
                f"[bad-surface] tile {member} at iteration {self._iteration}: {bad} of"
                f" {heights.numel()} cells non-finite; keeping the surface already installed",
                flush=True,
            )
        if self._consecutive_rejections >= REJECTED_SURFACES:
            raise RuntimeError(
                f"the terrain sculptor produced a non-finite surface {self._consecutive_rejections}"
                " times in a row; it has nothing left to propose"
            )
        return False

    def commit(self) -> dict[str, object]:
        """Install what the sculptor recommends on every tile, and report what was written.

        For the end of a run: during the run each tile holds whatever edit it is being
        measured on, which is not the surface the sculptor would hand over.
        """
        written: dict[str, object] = {}
        for member in range(self.num_members):
            grid = self.field.grid(member)
            heights = self.optimizer.committed(grid, member)
            if not self._install_if_finite(member, heights):
                continue
            receipt = self.field.install(member, heights)
            if not receipt.consistent:
                raise RuntimeError(f"tile {member} differs between Newton and MuJoCo-Warp storage after commit")
            written[str(member)] = receipt.describe()
        return written

    def on_iteration(self, iteration: int) -> dict[str, float]:
        """Hook for the end of one learning iteration."""
        ledger = self.command.take_episode_ledger()
        if bool(self._drop.any()):
            # These episodes ran partly on the surface a boundary just replaced.
            ledger = _keep(ledger, ~self._drop)
            self._drop = torch.zeros_like(self._drop)
        # An environment whose state stopped being finite recorded numbers that mean
        # nothing; scoring them would let one diverged robot corrupt the sculptor.
        finite = torch.ones_like(self._drop)
        for field in fields(EpisodeLedger):
            value = getattr(ledger, field.name)
            if value is not None:
                finite &= torch.isfinite(value)
        dropped = int((~finite).sum())
        if dropped:
            ledger = _keep(ledger, finite)
            self._dropped_episodes += dropped

        self._pending = ledger if self._pending is None else _merge(self._pending, ledger)
        self._iteration += 1
        metrics = aggregate(ledger, self.member_index, self.num_members).metrics()
        metrics["Terrain/dropped_episodes"] = float(self._dropped_episodes)

        due = self.plan.due(self._iteration)
        if bool(due.any()):
            metrics.update(self.close_cycle(due))
        if self.cfg.consolidate_every and self._iteration % (self.cfg.consolidate_every * self.cfg.iterations) == 0:
            metrics.update(self.consolidate())
        return metrics

    def consolidate(self) -> dict[str, float]:
        """Choose the best surface measured so far for every tile.

        Each tile installs it at its own next phase boundary rather than all at once:
        moving the ground under every environment on the same step disturbs the
        imitation policy far more than an eighth of them at a time, on boundaries that
        were going to change those tiles anyway.
        """
        collapse = getattr(self.optimizer, "consolidate", None)
        if collapse is None:
            raise RuntimeError(
                f"{type(self.optimizer).__name__} cannot consolidate; wrap it in GuardedSculptor "
                "or set consolidate_every to zero"
            )
        metrics = collapse()
        if not metrics:
            return {}
        self._to_consolidate = set(range(self.num_members))
        if self.cfg.report_every:
            print(
                f"[consolidate] iteration {self._iteration}: "
                f"{int(metrics['Guard/consolidated_tiles'])} tiles will adopt tile "
                f"{int(metrics['Guard/consolidated_from'])} at their next boundary"
            )
        return metrics

    def close_cycle(self, due: torch.Tensor) -> dict[str, float]:
        """Score the tiles whose window just closed and install their next terrain.

        Tiles that are not due keep accumulating: their rows are zeroed out of the
        outcome, which the sculptor reads as a tile holding no evidence this time.
        """
        live = due.to(self.member_index.device)[self.member_index]
        closing = _keep(self._pending, live)
        outcome = aggregate(
            closing,
            self.member_index,
            self.num_members,
            error_grid=None if self._raster is None else self._raster.take(due),
        )
        if self._halves is not None:
            outcome = replace(outcome, halves=split_outcome(closing, self.member_index, self.num_members, self._halves))
        self.last_outcome = outcome
        self._pending = _keep(self._pending, ~live)

        retiring = _members(due, self.num_members)
        metrics = {
            f"Cycle/member/{member}/{name}": value
            for member in retiring
            for name, value in outcome.describe(member).items()
        }
        metrics.update(self.optimizer.observe(outcome))
        metrics.update(self.install(due))
        self._drop = self._drop | live

        if self.cfg.report_every and self._cycles % self.cfg.report_every == 0:
            for member in retiring:
                print(f"[cycle {self._cycles}] tile {member}: {outcome.describe(member)}")
        self._cycles += 1
        return metrics

    def state_dict(self) -> dict:
        return {
            "cycles": self._cycles,
            "iteration": self._iteration,
            "drop": self._drop.cpu().clone(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self._cycles = int(state["cycles"])
        self._iteration = int(state["iteration"])
        self._drop = state["drop"].to(self._drop.device)
        self.optimizer.load_state_dict(state["optimizer"])


def _members(mask: torch.Tensor | None, num_members: int) -> list[int]:
    """The tiles a mask selects, or all of them."""
    if mask is None:
        return list(range(num_members))
    return torch.nonzero(mask).flatten().tolist()


def alternate_halves(member_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every other environment, and the rest. Each tile's environments are contiguous, so
    this halves every tile, to within one where a tile has an odd number."""
    even = torch.arange(member_index.shape[0], device=member_index.device) % 2 == 0
    return even, ~even


def split_outcome(
    ledger: EpisodeLedger,
    member_index: torch.Tensor,
    num_members: int,
    halves: tuple[torch.Tensor, torch.Tensor],
) -> tuple[TerrainOutcome, TerrainOutcome]:
    """The window's outcome over each half of the environments; see ``TerrainOutcome.halves``."""
    first, second = (aggregate(_keep(ledger, half), member_index, num_members) for half in halves)
    return first, second


def _keep(ledger: EpisodeLedger, keep: torch.Tensor) -> EpisodeLedger:
    """Zero every environment the mask does not select.

    A zeroed row adds nothing to any sum or denominator, which is what "no evidence this
    time" has to mean. Selected rather than multiplied, because ``nan * 0`` is ``nan``.
    """
    return EpisodeLedger(
        **{
            field.name: None if value is None else torch.where(keep, value, torch.zeros_like(value))
            for field in fields(EpisodeLedger)
            for value in (getattr(ledger, field.name),)
        }
    )


def _merge(left: EpisodeLedger, right: EpisodeLedger) -> EpisodeLedger:
    """Add two ledgers field by field; every field is a sum or a count, so windows add exactly."""
    return EpisodeLedger(
        **{
            field.name: None if a is None or b is None else a + b
            for field in fields(EpisodeLedger)
            for a, b in ((getattr(left, field.name), getattr(right, field.name)),)
        }
    )


def episodes_per_cycle(env, cfg: CycleCfg, steps_per_iteration: int) -> float:
    """Roughly how many episodes each environment finishes in one window.

    One iteration short of the window, because episodes finishing in the iteration after
    a boundary are dropped. Below one, most environments contribute nothing to a score.
    """
    measured = max(cfg.iterations - 1, 1)
    return measured * steps_per_iteration / float(torch.as_tensor(env.max_episode_length).item())
