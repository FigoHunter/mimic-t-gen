"""What the sculptor is trying to achieve, and the interface the training loop drives.

A terrain is judged on what the physics says -- was the motion executed at the height it
was recorded at, did its contacts land where the reference put them, did the episode run
to its natural end -- and on two things asked of the terrain itself: be as low as the
motion allows, and be made of planes and steps rather than bumps. The last two are
stated preferences with weights, and they are what stops a surface moulded to the
robot's underside from counting as ground.

The interface is narrow: a strategy proposes heights and is told what happened. It does
not see the simulator, the policy, the observation space or the reward terms.
"""

from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..outcome import TerrainOutcome
from ..terrain.grid import HeightGrid


def finite(*values: torch.Tensor | float) -> bool:
    """Whether every value is finite, tensors and plain floats alike.

    For what goes into a replay buffer: a bad transition is resampled for as long as it
    stays there, and every batch it lands in is skipped.
    """
    for value in values:
        if isinstance(value, torch.Tensor):
            if not bool(torch.isfinite(value).all()):
                return False
        elif not math.isfinite(value):
            return False
    return True


def step_if_finite(adam: torch.optim.Optimizer, *modules: torch.nn.Module) -> bool:
    """Take the step only if every gradient is finite. Returns whether it was taken.

    Clipping by norm is no guard: the norm of a gradient holding one nan is nan, so the
    clip coefficient is nan and every parameter becomes nan in a single step. One
    environment whose state stopped being finite is enough to produce such a gradient.
    """
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                adam.zero_grad(set_to_none=True)
                return False
    adam.step()
    return True


@runtime_checkable
class TerrainOptimizer(Protocol):
    """A strategy for choosing terrain heights, as the training loop drives it."""

    wants_error_grid: bool = False
    """Whether the strategy reads the per-cell grids of :class:`TerrainOutcome`; filling
    them costs a scatter over every contact, so it is opt-in."""

    wants_halves: bool = False
    """Whether the strategy reads :attr:`TerrainOutcome.halves`."""

    def propose(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """Heights in metres for one tile, shaped ``(nrow, ncol)``, to install at its boundary."""
        ...

    def committed(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """The heights the strategy recommends rather than probes. Has no side effects."""
        ...

    def observe(self, outcome: TerrainOutcome) -> dict[str, float]:
        """Take in the evidence of the windows that just closed; returns metrics to log."""
        ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


def _turning(heights_m: torch.Tensor, axis: int) -> torch.Tensor:
    """Metres of local extremum along ``axis``: what a turn in the slope costs.

    Zero wherever consecutive slopes agree in sign, which is every monotone profile -- a
    plane, a ramp, a step, a staircase. Where they disagree the cell is a peak or a pit,
    and the value is the smaller of the two slopes: the height that has to come off, or go
    in, to make the profile monotone again.
    """
    slope = heights_m.diff(dim=axis)
    count = slope.shape[axis] - 1
    before = slope.narrow(axis, 0, count)
    after = slope.narrow(axis, 1, count)
    return torch.where(
        before * after < 0.0, torch.minimum(before.abs(), after.abs()), torch.zeros_like(before)
    )


@dataclass(frozen=True)
class Objective:
    """Turns a window's evidence and a tile's shape into numbers.

    The physics score has four dimensionless terms: episode length as a share of the
    maximum, anchor height error in units of ``anchor_z_scale_m``, contact mimic, and the
    share of episodes cut short by a failure. The shape penalty and the edit cost are what
    the terrain is asked to be; their weights say how much execution is worth giving up
    for lower, flatter ground that moves less.
    """

    max_episode_steps: int
    anchor_z_scale_m: float = 0.25
    """Anchor height error that counts as one whole unit: the error at which an episode is
    terminated. Also the length every shape term is measured in, so a centimetre of
    terrain and a centimetre of tracking error weigh the same."""
    low_weight: float = 0.2
    """Cost of a tile's mean height: material nothing needs should erode."""
    flat_weight: float = 1.0
    """Cost of a local extremum, per metre of it. A step, a staircase and a ramp are
    monotone and cost nothing; a burr or a ripple reverses the slope and costs the height
    that would have to come off to remove the turn. A ripple riding on a slope steep
    enough that the sum never descends does not turn, and is not charged."""
    edit_weight: float = 0.02
    """Cost of moving the ground, per metre of mean displacement per window. A
    tie-breaker: once a window cannot buy more than it spends, leaving the ground alone
    is the better move, so a search converges on not editing rather than on wandering."""
    mimic_weight: float = 1.0
    """Weight of contacts landing where the reference motion put them. Raising the ground
    buys survival, so without this term correct ground and ground high enough to lift the
    robot off its reference score alike."""
    failure_weight: float = 1.0
    """Cost of a window's failure rate. Episode length charges an interruption only by
    what was left of the clip; this charges every interruption alike."""

    def score(self, outcome: TerrainOutcome) -> torch.Tensor:
        """What the physics says, higher is better. Shape ``(num_members,)``.

        Contact mimic is read over the steps that touched the terrain, so an airborne
        step neither helps nor hurts.
        """
        length = outcome.episode_steps / float(self.max_episode_steps)
        height = outcome.anchor_z_error_m / self.anchor_z_scale_m
        mimic = outcome.contact_mimic_touching
        return length - height + self.mimic_weight * mimic - self.failure_weight * outcome.failure_rate

    def penalty(self, heights_m: torch.Tensor) -> torch.Tensor:
        """What a surface's shape costs, ``(..., nrow, ncol)`` to ``(...)``. Differentiable."""
        low = heights_m.mean(dim=(-2, -1)) / self.anchor_z_scale_m
        turn = _turning(heights_m, -2).mean(dim=(-2, -1)) + _turning(heights_m, -1).mean(dim=(-2, -1))
        return self.low_weight * low + self.flat_weight * turn / self.anchor_z_scale_m

    def edit_cost(self, displacement_m: float | torch.Tensor) -> float | torch.Tensor:
        """What an edit costs, from how far it moved the ground on average."""
        return self.edit_weight * displacement_m / self.anchor_z_scale_m


def clamp_proposal(grid: HeightGrid, heights_m: torch.Tensor) -> torch.Tensor:
    """Bring heights into the normalization window, the only range the encoding can hold."""
    return heights_m.clamp(grid.min_z, grid.max_z)
