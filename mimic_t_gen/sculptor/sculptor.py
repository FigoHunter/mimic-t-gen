"""The terrain sculptor: a learned edit of every tile, trained by soft actor-critic.

An action is three fields on a control lattice ``_CONTROL_SPACING_M`` apart -- a target
height, an edit weight ``w``, and a gate ``s`` between painting the target and smoothing
what is there -- resampled bicubically onto the terrain grid and applied to the surface
``h`` a tile retains:

    toward = (1 - s) * target + s * blur(h)
    h' = h + blur(w * (toward - h))

after which the change is limited to ``_STEP_LIMIT_M`` through a tanh and the surface is
kept within ``_BOUND_REACH_M`` of its bounds. ``w = 0`` returns the surface unchanged,
exactly, which is what lets a search converge on leaving the terrain alone. Targets are
absolute heights, so painting one twice is painting it once. Edits reach only the ground
the robot passed over, dilated by the footprint of one control point.

The tiles fall into phase groups whose windows close together. The first
``control_members`` tiles are reference tiles, one or more per group: they hold the
consolidated surface (the starting ceiling ``h_0`` until the first consolidation) and
never edit. Every other tile is an exploration tile. At its boundary it installs an
exploratory edit, the edit at an action sampled from the actor, and retains the edit at
the actor's mean action as the surface it edits from next. When its window closes it is
scored against the reference tiles of the same window, measured on the same iterations of
the same imitation policy; the physics gap, with differences inside a tolerance band
counted as none, is the reward the critic learns from. The shape of the retained surface
-- the objective's penalty and edit cost, the soft bounds, holes, and the contact mimic the
reset window predicts cell by cell -- is a known function of the action, and reaches the
actor as an exact gradient through the edit instead.
"""

from __future__ import annotations

import copy
import math
import statistics
import threading
import time
import torch

from ..outcome import TerrainOutcome
from ..terrain.grid import HeightGrid
from .blur import gaussian_blur
from .objective import Objective, clamp_proposal, finite, step_if_finite

_OBS_CHANNELS = 5
"""Absolute height, change from the starting surface, contact load, per-cell credit, and
the height error of bodies touching the ground one step after a reset."""

_HIDDEN = 32
"""Channels of every hidden layer of the actor and the critics."""

_CONTROL_SPACING_M = 0.12
"""Spacing of the control lattice the actor decides on, metres."""

_EDGE_M = 0.06
"""Width of a gate's 10-to-90 per cent crossing at unit field slope, metres."""

_EDGE_LOGITS = 4.394
"""``logit(0.9) - logit(0.1)``: the span of a gate's argument across one edge width."""

_FOOT_M = 0.12
"""Width of the Gaussian every edit is blurred by, and of the smoothing it can paint, metres."""

_STEP_LIMIT_M = 0.05
"""Most one edit moves a cell, approached smoothly so the actor's gradient fades rather than stops."""

_BOUND_REACH_M = 0.05
"""How far a target reaches above the ceiling, and below the lower bound, metres."""

_BOUND_WEIGHT = 3.0
"""Cost of a surface beyond either bound, per mean squared depth in units of ``anchor_z_scale_m``."""

_PIT_WEIGHT = 1.0
"""Cost of a hole, per metre of mean depth in units of ``anchor_z_scale_m``."""

_PIT_RADIUS_M = 0.30
"""Half-width of the square a surface is closed over to find its holes, metres."""

_MAX_OFFSET_M = 0.30
"""Least height span the learning rate is scaled against, metres."""

_LEARNING_RATE = 5e-3
"""Adam step size before it is scaled to the tile's height span."""

_ANNEAL_CYCLES = 30
"""Sweeps after which the critic's and the temperature's step size has halved; it goes as ``1 / (1 + k / 30)``."""

_GAMMA = 0.9
"""Discount over terrain windows."""

_SHAPE_HORIZON = 1.0 / (1.0 - _GAMMA)
"""Windows a retained surface's shape counts for, against an edit cost paid once."""

_TARGET_OFFSET = 3.0
"""Gain of the squashed target-height action before its tanh; three covers the whole range."""

_INITIAL_STD = 0.3
"""The actor's starting spread, in units of the action before its tanh."""

_LOG_STD_BOUNDS = (-5.0, 1.0)
"""Range of the actor's log spread: from effectively no exploration to samples saturated by the tanh."""

_SMOOTH_BIAS = -1.0
"""Starting bias of the smoothing gate's channel: shut, so the zero action paints the ceiling it names."""

_BUFFER_SIZE = 256
"""Transitions the replay buffer keeps."""

_BATCH_SIZE = 16
"""Transitions per gradient step."""

_UPDATES_PER_CYCLE = 32
"""Gradient steps per ``observe``."""

_TAU = 0.01
"""Step of the target critics towards the online ones, per gradient step."""

_INITIAL_ALPHA = 0.1
"""Starting entropy temperature."""

_TARGET_ENTROPY = -1.0
"""Entropy the temperature is tuned towards, per action dimension: log-probabilities are
averaged over the action rather than summed."""

_PROBE_RAISE_SHARE = 0.25
"""Share of lattice points at which an exploratory edit asks for higher ground than the
mean action, so explored edits are mostly cuts."""

_PROBE_SHIFT = statistics.NormalDist().inv_cdf(1.0 - _PROBE_RAISE_SHARE)
"""How far the exploratory target noise is shifted down to leave that share above zero."""

_TOLERANCE_SIGMAS = 2.0
"""Noise spreads within which a physics difference counts as none, either way."""

_SIGMA_FLOOR = 0.003
"""Least spread the tolerance band is built on."""

_SIGMA_WINDOWS = 8
"""Recent windows the split-half noise is pooled over."""

_ADVANTAGE_LIMIT = 3.0
"""Bound on the per-cell credit channel, in spreads."""

_LOCAL_MIN_VISITS = 8.0
"""Visits a cell needs before its own mean is read as anything but noise."""

_RSI_EMA = 0.5
"""Weight of the newest window in a cell's reset-window evidence: a cell whose contacts
stop coming loses half its pull per window."""

_RSI_MIN_WEIGHT = 3.0
"""Reset-window contact weight a cell needs in one window to count as evidence."""

_RSI_MARGIN_M = 0.01
"""Height miss within which a cell's ground counts as where the motion put it."""

_RSI_HEIGHT_M = 0.10
"""Height miss at which a contact's mimic falls to ``1/e``."""

_RSI_HIGH_WEIGHT = 10.0
"""How much more the evidence that ground is in the way counts than the evidence that it
is missing: the first trips the robot, the second does not."""


def _trunk() -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Conv2d(_OBS_CHANNELS, _HIDDEN, 3, padding=1),
        torch.nn.Tanh(),
        torch.nn.Conv2d(_HIDDEN, _HIDDEN, 3, padding=1),
        torch.nn.Tanh(),
    )


class FieldActor(torch.nn.Module):
    """Evidence at the tile's resolution in, a squashed Gaussian over the lattice fields out."""

    def __init__(self, *, lattice: tuple[int, int]) -> None:
        super().__init__()
        self.lattice = lattice
        self.trunk = _trunk()
        self.head = torch.nn.Conv2d(_HIDDEN, 6, 3, padding=1)
        # Zero mean and a fixed spread, so the search starts by asking for the surface it has.
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[3:] = math.log(_INITIAL_STD)
            self.head.bias[2] = _SMOOTH_BIAS

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(..., 3, rows, cols)`` means and log spreads on the lattice."""
        features = torch.nn.functional.adaptive_avg_pool2d(self.trunk(observation), self.lattice)
        mean, log_std = self.head(features).chunk(2, dim=-3)
        return mean, log_std.clamp(*_LOG_STD_BOUNDS)


class FieldCritic(torch.nn.Module):
    """What a window on a tile is worth if this action is applied to it."""

    def __init__(self, *, lattice: tuple[int, int]) -> None:
        super().__init__()
        self.lattice = lattice
        self.trunk = _trunk()
        self.head = torch.nn.Sequential(
            torch.nn.Conv2d(_HIDDEN + 3, _HIDDEN, 3, padding=1),
            torch.nn.Tanh(),
            torch.nn.Conv2d(_HIDDEN, 1, 3, padding=1),
        )

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        features = torch.nn.functional.adaptive_avg_pool2d(self.trunk(observation), self.lattice)
        return self.head(torch.cat([features, action], dim=-3)).mean(dim=(-3, -2, -1))


class TerrainSculptor:
    """Proposes each tile's next surface and learns from how its window went.

    The training loop calls :meth:`propose` (or :meth:`committed`, right after a
    consolidation) at a tile's boundary and :meth:`observe` when windows close;
    :class:`~mimic_t_gen.sculptor.guard.GuardedSculptor` adds :meth:`adopt` and
    :meth:`forget`.
    """

    wants_error_grid = True
    wants_halves = True

    def __init__(
        self,
        grid: HeightGrid,
        start_m: torch.Tensor,
        objective: Objective,
        num_members: int,
        *,
        control_members: int,
        cycles_per_sweep: int,
        floor_m: float = 0.0,
        seed: int = 0,
        background_update: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        """
        Args:
            grid: tile geometry; also fixes the encodable height range.
            start_m: ``(nrow, ncol)`` starting surface, the ceiling ``h_0``.
            objective: how a window's evidence and a surface's shape are scored.
            num_members: tiles searched at once.
            control_members: reference tiles, taken from the front. The phase groups are
                round robin, so at least ``cycles_per_sweep`` of them give every group one.
            cycles_per_sweep: phase groups: ``observe`` calls per turnover of every tile.
                The step-size schedule counts sweeps.
            floor_m: the floor the motion was recorded on. The lower bound is the floor, or
                the ceiling where that is lower, since a motion can dip below its own floor.
            seed: seeds the networks and the exploration noise.
            background_update: run each update on a worker thread while the simulation
                goes on. Proposals then sample from the actor as it was before the update
                that the same :meth:`observe` started, the update draws from a generator of
                its own, and its metrics are reported by the next :meth:`observe`.
            device: where surfaces, evidence and networks live.
        """
        if not 0 <= control_members < num_members:
            raise ValueError(f"{control_members} reference tiles leave nothing to search of {num_members}")
        if cycles_per_sweep < 1:
            raise ValueError(f"cycles_per_sweep must be at least 1, got {cycles_per_sweep}")
        if control_members < cycles_per_sweep:
            raise ValueError(
                f"every phase group needs a reference tile: {control_members} for {cycles_per_sweep} phases"
            )
        self.grid = grid
        self.objective = objective
        self.num_members = num_members
        device = torch.device(device)
        self.device = device
        self.start_m = start_m.to(device, torch.float32).clone()
        grid.check_shape(self.start_m)
        self.floor_m = float(floor_m)
        self.control_members = control_members
        self.cycles_per_sweep = int(cycles_per_sweep)
        # In metres of terrain: the target is a tanh across the cell's span, so how far a
        # step of fixed size moves the ground is proportional to the widest span.
        span_m = max(float(self.start_m.max()) - self.floor_m, _MAX_OFFSET_M)
        self.learning_rate = _LEARNING_RATE * objective.anchor_z_scale_m / max(span_m, 1e-6)
        self.lattice = (
            max(2, int(round(grid.nrow * grid.dy / _CONTROL_SPACING_M))),
            max(2, int(round(grid.ncol * grid.dx / _CONTROL_SPACING_M))),
        )
        # Two lattice spacings, the support of the bicubic a control point is resampled through.
        self._reach_cells = max(1, int(round(2.0 * _CONTROL_SPACING_M / min(grid.dx, grid.dy))))
        self._pit_cells = max(1, int(round(_PIT_RADIUS_M / min(grid.dx, grid.dy))))
        gate = _EDGE_M / _CONTROL_SPACING_M
        self.register_scale = torch.tensor([_TARGET_OFFSET, gate, gate], device=device).view(3, 1, 1)

        self._generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self._generator.initial_seed()) & 0x7FFFFFFF)
            self.actor = FieldActor(lattice=self.lattice).to(device)
            self.critic_a = FieldCritic(lattice=self.lattice).to(device)
            self.critic_b = FieldCritic(lattice=self.lattice).to(device)
        # Built outside the fork, so constructing a sculptor advances the global generator.
        self.target_a = FieldCritic(lattice=self.lattice).to(device)
        self.target_b = FieldCritic(lattice=self.lattice).to(device)
        self.target_a.load_state_dict(self.critic_a.state_dict())
        self.target_b.load_state_dict(self.critic_b.state_dict())
        for parameter in list(self.target_a.parameters()) + list(self.target_b.parameters()):
            parameter.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(_INITIAL_ALPHA), device=device, requires_grad=True)
        self.actor_adam = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        self.critic_adam = torch.optim.Adam(
            list(self.critic_a.parameters()) + list(self.critic_b.parameters()), lr=self.learning_rate
        )
        self.alpha_adam = torch.optim.Adam([self.log_alpha], lr=self.learning_rate)
        self._buffer: list[tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]] = []
        self._skipped = 0
        self._rejected_transitions = 0
        self._cycles = 0

        shape = (num_members, *grid.shape)
        self._height = self.start_m[None].expand(shape).clone()
        """The surface each tile retains and edits from."""
        self._moved = [0.0] * num_members
        self._installed = self._height.clone()
        """The surface each tile stands on this window: an exploratory edit, a reference's
        retained surface, or one installed by the guard. The caller installs ``start_m``
        before the first window."""
        self._installed_moved = [0.0] * num_members
        self._pending: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * num_members
        """Observation and action each exploration tile's window will be credited to."""
        self._adopted: set[int] = set()
        """Tiles whose closing window ran before an adopted surface was installed."""
        self._error = torch.zeros(shape, device=device)
        self._coverage = torch.zeros(shape, device=device)
        self._contact = torch.zeros(shape, device=device)
        self._credit = torch.zeros(shape, device=device)
        self._weight = torch.zeros(shape, device=device)
        # Weighted sums of the height each cell's reset-window contacts ask for, by the side
        # they missed on, and their weights.
        self._rsi_low_w = torch.zeros(shape, device=device)
        self._rsi_low_t = torch.zeros(shape, device=device)
        self._rsi_high_w = torch.zeros(shape, device=device)
        self._rsi_high_t = torch.zeros(shape, device=device)
        self._low_ref = torch.minimum(self.start_m, torch.full_like(self.start_m, self.floor_m))
        """The lower bound: the floor, or the ceiling where that is lower."""
        self._target_low = self._low_ref - _BOUND_REACH_M
        self._target_high = self.start_m + _BOUND_REACH_M
        self._group: dict[int, tuple[float, float]] = {}
        """This window's scored tiles: physics, and shape plus edit cost."""
        self._noise_history: list[float] = []
        self._control_latest: dict[int, tuple[int, float]] = {}
        self.last_advantage: dict[int, float] = {}
        """Each scored tile's paired score against its window's reference, from the last observe."""

        self.background_update = bool(background_update)
        self._acting = self.actor
        self._worker: threading.Thread | None = None
        self._worker_metrics: dict[str, float] = {}
        self._worker_error: BaseException | None = None
        self._carried: dict[str, float] = {}
        self._stream = None
        if self.background_update:
            self._update_generator = torch.Generator(device="cpu").manual_seed(int(self._generator.initial_seed()) + 1)
            self._acting = copy.deepcopy(self.actor)
            for parameter in self._acting.parameters():
                parameter.requires_grad_(False)
            if device.type == "cuda":
                # Queues the update's kernels beside the simulation's instead of behind them.
                self._stream = torch.cuda.Stream(device=device)

    def is_control(self, member: int) -> bool:
        """Whether ``member`` is a reference tile."""
        return member < self.control_members

    # -- surfaces installed from outside ----------------------------------

    def adopt(self, member: int, heights_m: torch.Tensor) -> None:
        """Put a tile on a surface it did not arrive at itself, and forget what it proposed.

        The pending action was sampled against the surface being replaced. The adopted
        surface is installed at the tile's next boundary, so the window that closes there
        ran on the old one and is not scored.
        """
        self.grid.check_shape(heights_m)
        self._height[member] = heights_m.to(self.device, torch.float32).clone()
        self._pending[member] = None
        self._installed[member] = self._height[member].clone()
        self._installed_moved[member] = 0.0
        self._adopted.add(member)

    def forget(self, member: int, heights_m: torch.Tensor) -> None:
        """Someone else installed this tile's surface for the coming window: the guard, reverting.

        The pending action is dropped, since its edit is not what the window runs on, and
        the retained surface goes back to the reverted one too, so the search does not go
        on editing what lost.
        """
        self.grid.check_shape(heights_m)
        self._pending[member] = None
        self._installed[member] = heights_m.to(self.device, torch.float32).clone()
        self._installed_moved[member] = 0.0
        self._height[member] = self._installed[member].clone()
        self._moved[member] = 0.0

    def _install(self, grid: HeightGrid, member: int, heights: torch.Tensor, *, moved: float) -> torch.Tensor:
        """Bring a surface into the encodable range and remember it as what the tile stands on."""
        installed = clamp_proposal(grid, heights)
        self._installed[member] = installed.detach().clone()
        self._installed_moved[member] = float(moved)
        return installed

    def _stale(self, member: int) -> bool:
        """Whether the closing window ran before the tile's adopted surface; consumes the mark."""
        adopted = member in self._adopted
        self._adopted.discard(member)
        return adopted

    # -- proposals --------------------------------------------------------

    def propose(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """The surface to install on a tile for its next window.

        A reference tile installs the surface it retains. An exploration tile installs an
        exploratory edit and retains the edit at the actor's mean.
        """
        if grid.shape != self.grid.shape:
            raise ValueError(f"tile {member} has shape {grid.shape}, expected {self.grid.shape}")
        if self.is_control(member):
            self._pending[member] = None
            return self._install(grid, member, self._height[member], moved=0.0)
        observation = self.observation(member)
        held = self._height[member]
        with torch.no_grad():
            action, _ = self._sample(
                observation[None], generator=self._generator, actor=self._acting, target_shift=_PROBE_SHIFT
            )
            action = action[0]
            mean, _ = self._acting(observation[None])
            probe = self._edit(member, action * self.register_scale, held)
            kept = self._edit(member, torch.tanh(mean[0]) * self.register_scale, held)
            self._moved[member] = float((kept - held).abs().mean())
            # Before the retained surface is overwritten: ``held`` is a view of it.
            probe_moved = float((probe - held).abs().mean())
            self._height[member] = kept
        self._pending[member] = (observation, action)
        return self._install(grid, member, probe, moved=probe_moved)

    def committed(self, grid: HeightGrid, member: int) -> torch.Tensor:
        """The surface the tile retains, with no exploration on it."""
        return clamp_proposal(grid, self._height[member])

    def _sample(
        self,
        observation: torch.Tensor,
        generator: torch.Generator | None = None,
        actor: FieldActor | None = None,
        target_shift: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """An action in ``[-1, 1]`` and its log-probability, averaged over the action.

        Drawn from ``generator`` on the CPU, or from the global generator of the actor's
        device without one. ``target_shift`` moves the target channel's noise down, for
        exploratory edits only, whose log-probability is not used.
        """
        mean, log_std = (self.actor if actor is None else actor)(observation)
        std = log_std.exp()
        noise = (
            torch.randn(mean.shape, generator=generator).to(mean.device)
            if generator is not None
            else torch.randn_like(mean)
        )
        if target_shift:
            noise = noise.clone()
            noise[..., 0, :, :] -= target_shift
        raw = mean + std * noise
        action = torch.tanh(raw)
        log_prob = -0.5 * (noise**2) - log_std - 0.5 * math.log(2.0 * math.pi)
        log_prob = log_prob - torch.log1p(-action.pow(2) + 1e-6)
        return action, log_prob.mean(dim=(-3, -2, -1))

    def observation(self, member: int) -> torch.Tensor:
        """``(channels, nrow, ncol)``. Everything measured, nothing inferred."""
        scale = self.objective.anchor_z_scale_m
        height = self._height[member]
        contact = self._contact[member]
        peak = contact.max().clamp(min=1.0)
        return torch.stack(
            [
                (height - self.grid.min_z) / self.grid.window,
                (height - self.start_m) / scale,
                contact / peak,
                self._advantage(member),
                self._error[member].clamp(min=0.0) / scale,
            ]
        )

    def _advantage(self, member: int, min_visits: float = _LOCAL_MIN_VISITS) -> torch.Tensor:
        """How well the ground did, cell by cell. ``(nrow, ncol)``.

        Contact credit per unit weight, centred on the tile's own level and divided by its
        spread across cells, so a cell is judged against the rest of the surface it shares
        a score with. Zero on cells with fewer than ``min_visits`` visits: untested.
        """
        contact = self._contact[member]
        weight = self._weight[member]
        enough = (contact >= min_visits) & (weight > 0.0)
        if not bool(enough.any()):
            return torch.zeros_like(contact)
        level = self._credit[member][enough].sum() / weight[enough].sum()
        mean = torch.where(enough, self._credit[member] / weight.clamp(min=1e-6) - level, torch.zeros_like(contact))
        spread = mean[enough].std() if int(enough.sum()) > 1 else mean.new_tensor(0.0)
        return (mean / spread.clamp(min=1e-6)).clamp(-_ADVANTAGE_LIMIT, _ADVANTAGE_LIMIT)

    # -- the edit ---------------------------------------------------------

    def _edit(self, member: int, raw: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        """One edit of a surface, as a new surface. ``raw`` is ``(3, rows, cols)`` on the lattice."""
        target, weight, smooth = self._edit_fields(member, raw)
        return self._apply_edit(target, weight, smooth, height)

    def _edit_fields(self, member: int, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The target, edit weight and smoothing share an action asks for, per cell.

        Zero asks for the ceiling. The target reaches ``_BOUND_REACH_M`` above it and as far
        below the lower bound, scaled per cell, so the cells with the most material above the
        bound can take all of it away.
        """
        lattice = self._resample(raw)
        reach = torch.tanh(lattice[0])
        target = self.start_m + torch.where(
            reach >= 0.0, _BOUND_REACH_M * reach, (self.start_m - self._target_low) * reach)
        weight = self._gate(lattice[1]) * self._reach(member)
        smooth = self._gate(lattice[2])
        return target, weight, smooth

    def _apply_edit(
        self, target: torch.Tensor, weight: torch.Tensor, smooth: torch.Tensor, height: torch.Tensor
    ) -> torch.Tensor:
        toward = (1.0 - smooth) * target + smooth * gaussian_blur(height, self.grid, _FOOT_M)
        edited = (1.0 - weight) * height + weight * toward
        # On the change, not on the surface: blurring the surface every edit is the heat
        # equation, while ``w = 0`` still returns the surface exactly.
        edited = height + gaussian_blur(edited - height, self.grid, _FOOT_M)
        edited = height + _STEP_LIMIT_M * torch.tanh((edited - height) / _STEP_LIMIT_M)
        # The range the targets span; beyond the bounds themselves a surface is charged, not clipped.
        return torch.minimum(torch.maximum(edited, self._target_low), self._target_high)

    def _resample(self, lattice: torch.Tensor) -> torch.Tensor:
        """A lattice field onto the terrain grid, ``(c, rows, cols) -> (c, nrow, ncol)``.

        Bicubic, so an edge is a threshold crossing of a continuous interpolant and moves
        continuously with the lattice values rather than in lattice steps.
        """
        return torch.nn.functional.interpolate(
            lattice[None], size=self.grid.shape, mode="bicubic", align_corners=True
        )[0]

    def _gate(self, field: torch.Tensor) -> torch.Tensor:
        """Logits to a blend weight whose edge is ``_EDGE_M`` wide at unit slope.

        The scale is a fixed length rather than the field's own slope, which is zero where
        the field is flat and would make the gradient singular there.
        """
        gate = torch.sigmoid(field * _EDGE_LOGITS * _CONTROL_SPACING_M / _EDGE_M)
        return gate * gate * (3.0 - 2.0 * gate)

    def _reach(self, member: int) -> torch.Tensor:
        """Where an edit may act: the cells a body passed over, dilated by two lattice spacings.

        Undilated, a wall beside the path, which the robot falls into rather than stands
        on, would collect no samples and could never be removed.
        """
        return torch.nn.functional.max_pool2d(
            self._coverage[member][None, None],
            kernel_size=2 * self._reach_cells + 1,
            stride=1,
            padding=self._reach_cells,
        )[0, 0]

    # -- what a surface costs ---------------------------------------------

    def _shape_terms(self, member: int) -> tuple[float, float]:
        """Shape penalty and edit cost of the surface the tile stood on this window."""
        heights, moved = self._installed[member], self._installed_moved[member]
        penalty = float(self.objective.penalty(heights))
        penalty += float(self._bound_cost(heights))
        penalty += float(self._pit_cost(heights))
        return penalty, self.objective.edit_cost(moved)

    def _bound_cost(self, heights: torch.Tensor) -> torch.Tensor:
        """What lying above the ceiling or below the lower bound costs: quadratic in the depth."""
        scale = self.objective.anchor_z_scale_m
        above = (heights - self.start_m).clamp(min=0.0) / scale
        below = (self._low_ref - heights).clamp(min=0.0) / scale
        return _BOUND_WEIGHT * (above.square() + below.square()).mean()

    def _pit_depth(self, heights: torch.Tensor) -> torch.Tensor:
        """How far each cell lies below the lower of the ceiling and the surface's closing.

        The closing over a square of half-width ``_PIT_RADIUS_M`` fills every hole and notch
        narrower than the square and leaves wider ground, ramps, steps and bumps as they
        are. It is taken without a gradient, so a hole can only be paid for by filling it.
        """
        size = 2 * self._pit_cells + 1
        surface = heights.detach().reshape(-1, 1, *heights.shape[-2:])
        # Pooling pads with minus infinity, so neither pass reads past the tile's edge.
        dilated = torch.nn.functional.max_pool2d(surface, size, stride=1, padding=self._pit_cells)
        closed = -torch.nn.functional.max_pool2d(-dilated, size, stride=1, padding=self._pit_cells)
        rim = torch.minimum(closed.reshape(heights.shape), self.start_m)
        # Not ``clamp``, whose gradient passes at zero, where every untouched cell sits.
        return torch.relu(rim - heights)

    def _pit_cost(self, heights: torch.Tensor) -> torch.Tensor:
        depth = self._pit_depth(heights)
        return _PIT_WEIGHT * depth.mean(dim=(-2, -1)) / self.objective.anchor_z_scale_m

    def _rsi_loss(self, member: int, kept: torch.Tensor) -> torch.Tensor:
        """Contact mimic ``kept`` would lose, predicted cell by cell from the reset window.

        A cell's evidence names a height and a side: contacts that landed low ask for the
        ground no lower, contacts that landed high ask for it no higher. A contact landing
        ``d`` past that height scores ``exp(-d / _RSI_HEIGHT_M)`` instead of one, and each
        cell counts by its share of the tile's evidence, so the sum is on the scale of
        contact mimic itself.
        """
        low_w, high_w = self._rsi_low_w[member], self._rsi_high_w[member]
        total = float(low_w.sum() + high_w.sum())
        if total <= 0.0:
            return kept.new_zeros(())
        low_t = self._rsi_low_t[member] / low_w.clamp(min=1e-6)
        high_t = self._rsi_high_t[member] / high_w.clamp(min=1e-6)
        under = (low_t - kept).clamp(min=0.0)
        over = (kept - high_t).clamp(min=0.0)
        high = _RSI_HIGH_WEIGHT * (high_w * (1.0 - torch.exp(-over / _RSI_HEIGHT_M)))
        lost = low_w * (1.0 - torch.exp(-under / _RSI_HEIGHT_M)) + high
        return lost.sum() / total

    # -- evidence ---------------------------------------------------------

    def _absorb_grids(self, outcome: TerrainOutcome) -> None:
        """Keep the per-cell grids of every tile whose window closed, at the tile's resolution."""
        if outcome.body_z_error_grid is None or outcome.body_z_error_count is None:
            return
        error = outcome.body_z_error_grid.to(self.device)
        count = outcome.body_z_error_count.to(self.device)
        live = torch.nonzero(outcome.episodes.to(self.device) > 0).flatten()
        self._error[live] = error[live]
        self._coverage[live] = (count[live] > 0).float()
        if outcome.contact_count is not None:
            self._contact[live] = outcome.contact_count.to(self.device)[live]
        if outcome.credit_sum is not None:
            self._credit[live] = outcome.credit_sum.to(self.device)[live]
        if outcome.contact_weight is not None:
            self._weight[live] = outcome.contact_weight.to(self.device)[live]
        if outcome.window_weight is not None and outcome.window_dz_sum is not None:
            self._absorb_reset_window(outcome, live)

    def _absorb_reset_window(self, outcome: TerrainOutcome, live: torch.Tensor) -> None:
        """Fold the reset window's contacts into each tile's per-cell evidence.

        Measured against the surface the tile had installed, so a tile whose window ran
        on a surface it has since been told to replace contributes nothing.
        """
        weight = outcome.window_weight.to(self.device)
        dz_sum = outcome.window_dz_sum.to(self.device)
        for member in live.tolist():
            if member in self._adopted:
                continue
            w = weight[member]
            enough = w >= _RSI_MIN_WEIGHT
            dz = torch.where(enough, dz_sum[member] / w.clamp(min=1e-6), torch.zeros_like(w))
            target = self._installed[member] - dz
            low = (enough & (dz < -_RSI_MARGIN_M)).float() * w
            high = (enough & (dz > _RSI_MARGIN_M)).float() * w
            keep = 1.0 - _RSI_EMA
            self._rsi_low_w[member] = keep * self._rsi_low_w[member] + _RSI_EMA * low
            self._rsi_low_t[member] = keep * self._rsi_low_t[member] + _RSI_EMA * low * target
            self._rsi_high_w[member] = keep * self._rsi_high_w[member] + _RSI_EMA * high
            self._rsi_high_t[member] = keep * self._rsi_high_t[member] + _RSI_EMA * high * target

    def _prepare_group(self, outcome: TerrainOutcome, scores: torch.Tensor) -> None:
        """Note this window's tiles and fold its split-half noise into the band.

        A tile whose window ran before its adopted surface was installed is left out of the
        reference, but its halves still measure noise.
        """
        self._group = {}
        for member in range(self.num_members):
            if outcome.episodes[member] <= 0:
                continue
            if member in self._adopted:
                continue
            penalty, edit = self._shape_terms(member)
            self._group[member] = (float(scores[member]), penalty + edit)
        if outcome.halves is None:
            return
        first, second = outcome.halves
        a, b = self.objective.score(first), self.objective.score(second)
        spread = [
            float(a[member] - b[member]) ** 2 / 4.0
            for member in range(self.num_members)
            if first.episodes[member] > 0 and second.episodes[member] > 0
        ]
        if spread:
            self._noise_history.append(sum(spread) / len(spread))
            del self._noise_history[: max(0, len(self._noise_history) - _SIGMA_WINDOWS)]

    @property
    def noise_sigma(self) -> float | None:
        """Sampling noise of one tile's window score, from its split halves."""
        if not self._noise_history:
            return None
        return max(math.sqrt(sum(self._noise_history) / len(self._noise_history)), _SIGMA_FLOOR)

    def _group_gap(self, physics: float) -> tuple[float, float] | None:
        """A window's physics against its reference tiles', the band applied, and their shape.

        The band is that of one tile against one, ``_TOLERANCE_SIGMAS / sqrt(2)`` of the
        two tiles' noise; a difference inside it counts as none and the rest counts in
        full, either way. ``None`` while the window has no reference or no noise estimate.
        """
        others = [(p, s) for m, (p, s) in self._group.items() if self.is_control(m)]
        sigma = self.noise_sigma
        if not others or sigma is None:
            return None
        reference = sum(p for p, _ in others) / len(others)
        reference_shape = sum(s for _, s in others) / len(others)
        band = _TOLERANCE_SIGMAS / math.sqrt(2.0) * sigma * math.sqrt(1.0 + 1.0 / len(others))
        gap = physics - reference
        gap = math.copysign(max(0.0, abs(gap) - band), gap)
        return gap, reference_shape

    # -- learning ---------------------------------------------------------

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @property
    def step_size(self) -> float:
        """The critic's and the temperature's step size, annealed over sweeps. The actor's is fixed."""
        return self.learning_rate / (1.0 + self._cycles / self.cycles_per_sweep / _ANNEAL_CYCLES)

    @property
    def control_level(self) -> float | None:
        """Mean of the reference tiles' latest scores."""
        if not self._control_latest:
            return None
        return sum(score for _, score in self._control_latest.values()) / len(self._control_latest)

    def observe(self, outcome: TerrainOutcome) -> dict[str, float]:
        """Score the tiles whose window closed, learn from them, and return metrics.

        Rows with no episodes are tiles whose window did not close and are skipped.
        """
        self.settle()
        self._absorb_grids(outcome)
        scores = self.objective.score(outcome)
        self._prepare_group(outcome, scores)
        metrics: dict[str, float] = {}
        self.last_advantage = {}

        for member in range(self.num_members):
            if outcome.episodes[member] <= 0:
                continue
            if self._stale(member):
                continue
            physics = float(scores[member])
            penalty, edit = self._shape_terms(member)
            score = physics - penalty
            score -= edit
            if self.is_control(member):
                metrics[f"Sculptor/{member}/control_score"] = score
                self._control_latest[member] = (self._cycles, score)
                self.last_advantage[member] = 0.0
                continue
            paired = self._group_gap(physics)
            if paired is not None:
                gap, reference_shape = paired
                self.last_advantage[member] = gap - (penalty + edit - reference_shape)
            pending = self._pending[member]
            if pending is None or paired is None:
                continue
            # The critic learns the banded physics gap alone; the shape reaches the actor analytically.
            reward = paired[0]
            observation, action = pending
            # The next state is read now: this window's evidence has just been absorbed.
            following = self.observation(member)
            if not finite(observation, action, reward, following):
                self._rejected_transitions += 1
                continue
            self._buffer.append((observation, action, reward, following))
            metrics.update(self._member_metrics(member, score))
        del self._buffer[: max(0, len(self._buffer) - _BUFFER_SIZE)]
        metrics["Sculptor/buffer"] = float(len(self._buffer))
        metrics["Sculptor/rejected_transitions"] = float(self._rejected_transitions)
        metrics["Sculptor/alpha"] = float(self.alpha.detach())
        level = self.control_level
        if level is not None:
            metrics["Sculptor/control_level"] = level
        metrics.update(self._window_metrics())
        self._cycles += 1

        if len(self._buffer) >= _BATCH_SIZE:
            if self.background_update:
                frozen = self._freeze(background=True)
                self._worker = threading.Thread(target=self._work, args=(frozen,), name="terrain-sculptor-update")
                self._worker.start()
            else:
                metrics.update(self._update())
        metrics.update(self._carried)
        self._carried = {}
        return metrics

    def settle(self) -> None:
        """Wait for an update running in the background, and let proposals use its actor."""
        worker, self._worker = self._worker, None
        if worker is None:
            return
        began = time.perf_counter()
        worker.join()
        waited = time.perf_counter() - began
        error, self._worker_error = self._worker_error, None
        if error is not None:
            raise RuntimeError("the terrain update running in the background failed") from error
        self._carried.update(self._worker_metrics)
        self._carried["Sculptor/update_wait_s"] = waited
        self._worker_metrics = {}
        self._acting.load_state_dict(self.actor.state_dict())

    def _work(self, frozen: dict) -> None:
        try:
            began = time.perf_counter()
            if self._stream is None:
                metrics = self._update(frozen)
            else:
                # After whatever made the frozen copies, and done before the join, so the main
                # thread never reads an actor a kernel is still writing.
                self._stream.wait_event(frozen["ready"])
                with torch.cuda.stream(self._stream):
                    metrics = self._update(frozen)
                self._stream.synchronize()
            metrics["Sculptor/update_s"] = time.perf_counter() - began
            self._worker_metrics = metrics
        except BaseException as error:  # handed to the main thread by ``settle``
            self._worker_error = error

    def _freeze(self, *, background: bool) -> dict:
        """What an update reads, copied when it runs beside proposals, which write the retained surfaces."""
        shaped = [member for member in range(self.num_members) if not self.is_control(member)]
        frozen = {
            "step_size": self.step_size,
            "buffer": list(self._buffer) if background else self._buffer,
            "shaped": shaped,
            # Read once: the evidence does not move during an update, the actor's answer to it does.
            "observation": torch.stack([self.observation(member) for member in shaped]),
            "height": self._height.clone() if background else self._height,
            "index_generator": self._update_generator if background else self._generator,
            "noise_generator": self._update_generator if background else None,
        }
        if background and self._stream is not None:
            frozen["ready"] = torch.cuda.Event()
            frozen["ready"].record(torch.cuda.current_stream(self.device))
        return frozen

    def _update(self, frozen: dict | None = None) -> dict[str, float]:
        if frozen is None:
            frozen = self._freeze(background=False)
        step_size = frozen["step_size"]
        for optimizer in (self.critic_adam, self.alpha_adam):
            for group in optimizer.param_groups:
                group["lr"] = step_size
        # The actor keeps its starting step size, so the shape gradient does not fade over a run.
        for group in self.actor_adam.param_groups:
            group["lr"] = self.learning_rate
        critic_loss = actor_loss = entropy = q_value = shape_loss = 0.0
        shaped, shaped_observation, buffer = frozen["shaped"], frozen["observation"], frozen["buffer"]
        noise = frozen["noise_generator"]
        for _ in range(_UPDATES_PER_CYCLE):
            index = torch.randint(len(buffer), (_BATCH_SIZE,), generator=frozen["index_generator"])
            observation = torch.stack([buffer[int(i)][0] for i in index])
            action = torch.stack([buffer[int(i)][1] for i in index])
            reward = torch.tensor([buffer[int(i)][2] for i in index], dtype=torch.float32, device=self.device)
            following = torch.stack([buffer[int(i)][3] for i in index])

            with torch.no_grad():
                next_action, next_log_prob = self._sample(following, generator=noise)
                # No terminal: a tile is never done, only handed to its next window.
                target = torch.minimum(
                    self.target_a(following, next_action), self.target_b(following, next_action)
                ) - self.alpha * next_log_prob
                goal = reward + _GAMMA * target

            estimate_a, estimate_b = self.critic_a(observation, action), self.critic_b(observation, action)
            loss_c = ((estimate_a - goal) ** 2).mean() + ((estimate_b - goal) ** 2).mean()
            self.critic_adam.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(list(self.critic_a.parameters()) + list(self.critic_b.parameters()), 1.0)
            self._skipped += not step_if_finite(self.critic_adam, self.critic_a, self.critic_b)

            fresh, log_prob = self._sample(observation, generator=noise)
            value = torch.minimum(self.critic_a(observation, fresh), self.critic_b(observation, fresh))
            loss_a = (self.alpha.detach() * log_prob - value).mean()
            shape = self._shape_loss(shaped, shaped_observation, frozen["height"])
            loss_a = loss_a + shape
            shape_loss += float(shape.detach())
            self.actor_adam.zero_grad(set_to_none=True)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self._skipped += not step_if_finite(self.actor_adam, self.actor)

            loss_alpha = -(self.log_alpha * (log_prob.detach() + _TARGET_ENTROPY)).mean()
            self.alpha_adam.zero_grad(set_to_none=True)
            loss_alpha.backward()
            if not torch.isfinite(self.log_alpha.grad).all():
                self.alpha_adam.zero_grad(set_to_none=True)
                self._skipped += 1
            else:
                self.alpha_adam.step()

            with torch.no_grad():
                for online, target_net in ((self.critic_a, self.target_a), (self.critic_b, self.target_b)):
                    for source, sink in zip(online.parameters(), target_net.parameters()):
                        sink.mul_(1.0 - _TAU).add_(source, alpha=_TAU)

            critic_loss += float(loss_c.detach())
            actor_loss += float(loss_a.detach())
            entropy += -float(log_prob.detach().mean())
            q_value += float(estimate_a.detach().mean())

        turns = float(_UPDATES_PER_CYCLE)
        return {
            "Sculptor/critic_loss": critic_loss / turns,
            "Sculptor/skipped_steps": float(self._skipped),
            "Sculptor/loss": actor_loss / turns,
            "Sculptor/entropy": entropy / turns,
            "Sculptor/q_value": q_value / turns,
            "Sculptor/step_size": step_size,
            "Sculptor/shape_loss": shape_loss / turns,
        }

    def _shape_loss(self, members: list[int], observation: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        """Shape, edit, bound, hole and reset-window terms of each exploration tile's retained surface.

        The retained surface is the edit at the actor's mean, exactly as :meth:`propose`
        writes it, so this is differentiable in the actor and in nothing else. The shape
        persists for as long as the tile keeps the surface and the edit is paid once, hence
        the horizon on one and not the other.
        """
        mean, _ = self.actor(observation)
        raw = torch.tanh(mean) * self.register_scale
        losses = []
        for row, member in enumerate(members):
            held = height[member]
            target, weight, smooth = self._edit_fields(member, raw[row])
            kept = self._apply_edit(target, weight, smooth, held)
            moved = (kept - held).abs().mean()
            loss = _SHAPE_HORIZON * self.objective.penalty(kept) + self.objective.edit_cost(moved)
            loss = loss + _SHAPE_HORIZON * self._bound_cost(kept)
            loss = loss + _SHAPE_HORIZON * self._pit_cost(kept)
            loss = loss + _SHAPE_HORIZON * self.objective.mimic_weight * self._rsi_loss(member, kept)
            losses.append(loss)
        return torch.stack(losses).mean()

    # -- metrics ----------------------------------------------------------

    def _window_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        noise = self.noise_sigma
        if noise is not None:
            metrics["Sculptor/noise_sigma"] = noise
        metrics["Sculptor/group_tiles"] = float(len(self._group))
        for member, advantage in self.last_advantage.items():
            metrics[f"Sculptor/{member}/advantage"] = advantage
        # Every window, scored or not, so the evidence can be watched arriving.
        for member in range(self.num_members):
            metrics.update(self._rsi_metrics(member))
        return metrics

    def _rsi_metrics(self, member: int) -> dict[str, float]:
        low, high = self._rsi_low_w[member] > 0.1, self._rsi_high_w[member] > 0.1
        out = {
            f"Sculptor/{member}/rsi_low_cells": float(low.sum()),
            f"Sculptor/{member}/rsi_high_cells": float(high.sum()),
        }
        if bool(low.any()):
            ask = (self._rsi_low_t[member] / self._rsi_low_w[member].clamp(min=1e-6) - self._height[member])[low]
            out[f"Sculptor/{member}/rsi_low_ask_m"] = float(ask.mean())
        return out

    def _member_metrics(self, member: int, score: float) -> dict[str, float]:
        """What one exploration tile's retained surface looks like after a window."""
        height = self._height[member]
        edit = (height - self.start_m).abs()
        metrics = {
            f"Sculptor/{member}/score": score,
            f"Sculptor/{member}/height_mean_m": float(height.mean()),
            f"Sculptor/{member}/height_p99_m": float(height.flatten().quantile(0.99)),
            f"Sculptor/{member}/edit_mean_m": float(edit.mean()),
            f"Sculptor/{member}/edit_max_m": float(edit.max()),
        }
        above = (height - self.start_m).clamp(min=0.0)
        metrics[f"Sculptor/{member}/above_ceiling_cells"] = float((above > 1e-6).float().mean())
        metrics[f"Sculptor/{member}/above_ceiling_max_m"] = float(above.max())
        below = (self._low_ref - height).clamp(min=0.0)
        metrics[f"Sculptor/{member}/below_floor_cells"] = float((below > 1e-6).float().mean())
        metrics[f"Sculptor/{member}/below_floor_max_m"] = float(below.max())
        metrics[f"Sculptor/{member}/bound_cost"] = float(self._bound_cost(height))
        pit = self._pit_depth(height)
        metrics[f"Sculptor/{member}/pit_mean_m"] = float(pit.mean())
        metrics[f"Sculptor/{member}/pit_max_m"] = float(pit.max())
        metrics[f"Sculptor/{member}/pit_cells_2cm"] = float((pit > 0.02).float().mean())
        lifted = self._error[member] * self._coverage[member]
        metrics[f"Sculptor/{member}/first_step_lift_max_m"] = float(lifted.max())
        metrics.update(self._local_signal(member))
        return metrics

    def _local_signal(self, member: int) -> dict[str, float]:
        """Whether the per-cell credit says more than the tile's own score.

        ``local_ratio`` compares how much cells differ from each other with how much a
        cell's own mean would wobble from its visit count alone; near one, the field is
        counting noise. ``local_corr`` is against height, the one thing an edit moves.
        ``thin_weight`` is how much of the credit, without the visit threshold, sits on
        cells below it.
        """
        contact = self._contact[member]
        weight = self._weight[member]
        seen = (contact >= _LOCAL_MIN_VISITS) & (weight > 0.0)
        if int(seen.sum()) < 32:
            return {}
        visits = contact[seen]
        mean = self._credit[member][seen] / weight[seen]
        # A mean of readings in [0, 1] errs by at most a half over the root of its visits.
        noise = float((0.5 / visits.sqrt()).mean())
        height = self._height[member][seen]
        centred_c, centred_h = mean - mean.mean(), height - height.mean()
        denominator = float(centred_c.norm() * centred_h.norm())
        touched = contact > 0
        thin = touched & ~seen
        reach = self._reach(member)
        unthresholded = self._advantage(member, min_visits=1.0).abs() * reach
        carried = float(unthresholded[touched].sum())
        return {
            f"Sculptor/{member}/local_cells": float(seen.sum()),
            f"Sculptor/{member}/local_visits": float(visits.mean()),
            f"Sculptor/{member}/local_touched": float(contact.sum()),
            f"Sculptor/{member}/local_spread": float(mean.std()),
            f"Sculptor/{member}/local_ratio": float(mean.std()) / max(noise, 1e-12),
            f"Sculptor/{member}/local_corr": float((centred_c * centred_h).sum()) / max(denominator, 1e-12),
            f"Sculptor/{member}/thin_cells": float(thin.sum()) / max(float(touched.sum()), 1.0),
            f"Sculptor/{member}/thin_weight": float(unthresholded[thin].sum()) / max(carried, 1e-12),
            f"Sculptor/{member}/visits_p10": float(contact[touched].quantile(0.10)),
            f"Sculptor/{member}/visits_p50": float(contact[touched].quantile(0.50)),
        }

    # -- persistence ------------------------------------------------------

    def state_dict(self) -> dict:
        self.settle()
        extra = {"update_generator": self._update_generator.get_state()} if self.background_update else {}
        return {
            **extra,
            "actor": self.actor.state_dict(),
            "critic_a": self.critic_a.state_dict(),
            "critic_b": self.critic_b.state_dict(),
            "target_a": self.target_a.state_dict(),
            "target_b": self.target_b.state_dict(),
            "actor_adam": self.actor_adam.state_dict(),
            "critic_adam": self.critic_adam.state_dict(),
            "alpha_adam": self.alpha_adam.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu().clone(),
            "height": self._height.detach().cpu().clone(),
            "error": self._error.detach().cpu().clone(),
            "coverage": self._coverage.detach().cpu().clone(),
            "contact": self._contact.detach().cpu().clone(),
            "credit": self._credit.detach().cpu().clone(),
            "weight": self._weight.detach().cpu().clone(),
            "buffer": [(o.cpu(), a.cpu(), r, n.cpu()) for o, a, r, n in self._buffer],
            "cycles": self._cycles,
            "control_latest": dict(self._control_latest),
            "generator": self._generator.get_state(),
            "installed": self._installed.detach().cpu().clone(),
            "installed_moved": list(self._installed_moved),
            "adopted": sorted(self._adopted),
            "rsi_low_w": self._rsi_low_w.detach().cpu().clone(),
            "rsi_low_t": self._rsi_low_t.detach().cpu().clone(),
            "rsi_high_w": self._rsi_high_w.detach().cpu().clone(),
            "rsi_high_t": self._rsi_high_t.detach().cpu().clone(),
            "noise_history": list(self._noise_history),
        }

    def load_state_dict(self, state: dict) -> None:
        self.settle()
        self.actor.load_state_dict(state["actor"])
        self.critic_a.load_state_dict(state["critic_a"])
        self.critic_b.load_state_dict(state["critic_b"])
        self.target_a.load_state_dict(state["target_a"])
        self.target_b.load_state_dict(state["target_b"])
        self.actor_adam.load_state_dict(state["actor_adam"])
        self.critic_adam.load_state_dict(state["critic_adam"])
        self.alpha_adam.load_state_dict(state["alpha_adam"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self._height = state["height"].to(self.device)
        self._error = state["error"].to(self.device)
        self._coverage = state["coverage"].to(self.device)
        self._contact = state["contact"].to(self.device)
        self._credit = state["credit"].to(self.device)
        self._weight = state["weight"].to(self.device)
        self._buffer = [
            (o.to(self.device), a.to(self.device), float(r), n.to(self.device)) for o, a, r, n in state["buffer"]
        ]
        self._cycles = int(state["cycles"])
        self._control_latest = {
            int(member): (int(when), float(score)) for member, (when, score) in state["control_latest"].items()
        }
        self._generator.set_state(state["generator"])
        self._installed = state["installed"].to(self.device)
        self._installed_moved = list(state["installed_moved"])
        self._adopted = set(int(member) for member in state["adopted"])
        self._rsi_low_w = state["rsi_low_w"].to(self.device)
        self._rsi_low_t = state["rsi_low_t"].to(self.device)
        self._rsi_high_w = state["rsi_high_w"].to(self.device)
        self._rsi_high_t = state["rsi_high_t"].to(self.device)
        self._noise_history = [float(value) for value in state["noise_history"]]
        if self.background_update:
            self._acting.load_state_dict(self.actor.state_dict())
            if "update_generator" in state:
                self._update_generator.set_state(state["update_generator"])
