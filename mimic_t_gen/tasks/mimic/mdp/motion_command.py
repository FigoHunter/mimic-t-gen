"""The motion command, plus the signals the terrain objective needs.

The upstream tracking command is reused unchanged for everything about imitation.
The subclass changes one thing about the MDP: it seats the reference's body heights
on the robot's (see :meth:`MimicMotionCommand._update_command`), so the body terms
measure posture rather than world height. It adds no reward and no termination;
everything else it does is measurement, because terrain optimization needs evidence
that the imitation policy does not otherwise expose.

Anchor-Z is the terrain signal because of how the reference is posed. Each step the
reference bodies are re-anchored to the robot in XY and yaw, but the anchor's Z is
left absolute (``delta_pos_w[..., 2] = anchor_pos_w[..., 2]`` in the upstream
command), and the seating above does not touch it. The reference therefore always
asks for a specific world height, and terrain that is too high pushes the robot
above it. A low anchor-Z error means the motion is being executed at the height it
was recorded at, which is what terrain should be optimized for; a high one means the
terrain is in the way.

The second signal is how the episode ended. It is accumulated here rather than in
an observation or reward term because it is only complete at reset, and the command
is reset before the episode length buffer is cleared and before the termination
manager's flags are dropped -- so this is the one place in a manager-based
environment where a finished episode can be read whole without subclassing the
environment. Contact against the terrain rides along for the same reason: it has to
be sampled every step, and the command is the only per-step hook that outlives the
step.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils.math import quat_apply

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from ....outcome import EpisodeLedger
from ....runtime.contacts import ContactBatch, TerrainContactReader
from ....runtime.readout import CONTACT_FORCE_THRESHOLD_N, LEFT_FOOT, RIGHT_FOOT
from ....runtime.solver_state import clear_warmstart
from ....terrain.grid import HeightGrid
from ....terrain.raster import BodyErrorRaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TERRAIN_CONTACT_SENSOR = "terrain_contact"
"""Scene key of the sensor filtered to the terrain shapes. Optional: without it,
contact counts stay at zero and everything else still works."""

CONTACT_NEAR_M = 0.20
"""Horizontal distance within which a contact and its reference are the same event.

Below this the reward is entirely about the height between them, which is the part
the terrain controls."""

CONTACT_FAR_M = 0.40
"""Horizontal distance beyond which a contact says nothing about the terrain.

The robot has drifted somewhere the reference never went, so the ground it is
standing on is not the ground the motion asked for and scoring its height would be
fitting the terrain to the drift. Measured, drift reaches 0.35 m by step 25 and
0.52 m by step 50, so this is not a rare case."""

CONTACT_HEIGHT_M = 0.10
"""Height difference worth one e-fold.

Set where the evidence has gradient: the anchor height error the terrain actually
produces runs 0.05 to 0.15 m, so a scale of 0.10 separates those and a scale of the
0.25 m failure threshold would not."""

CONTACT_SETTLE_STEPS = 1
"""Episode steps to let pass before a contact counts.

At reset the robot is written to the reference pose, so a contact and its reference
coincide by construction and the reward is near one whatever the terrain is. Counted
from the spawn step, terrain high enough to kill on the first step would score
better than terrain that works; ignoring that step makes the term fall monotonically
as the terrain is lifted."""

RSI_WINDOW_STEPS = 10
"""Steps after a reset whose contacts are filed as the reset window's.

Reference state initialization puts the robot on the reference pose and velocity, and
the controller needs time to move it. Measured on one clip with three controllers on
the same terrains (deterministic rollouts, uniformly random start frames), contact
heights against the reference agree to within 0.6 cm at the ankle and 1.1 cm at the
wrist over the first ten steps (0.2 s) and drift apart after them; across terrains they
differ from the first step. So the contacts of these steps measure the terrain against
the motion, and the controller's skill hardly enters."""

RSI_HEIGHT_NEAR_M = 0.10
RSI_HEIGHT_FAR_M = 0.15
"""Height miss over which a reset-window contact fades out of the evidence, smoothstep.

The vertical twin of CONTACT_NEAR_M and CONTACT_FAR_M: a body that has fallen to where
the motion never put it is not evidence about the height of the cell it fell on. On
one clip the feet's reset-window contacts land a median 2 to 3 cm under the reference,
while the rare knees and elbows land 20 to 35 cm under it, and with an untrained
tracker those are enough to make the cells' mean ask +7 cm within 200 iterations. A
cut of up to 10 cm under a hand or a foot still counts in full."""

TERMINATION_NONE = 0
"""No episode has finished in this environment yet."""
TERMINATION_TIMEOUT = 1
"""Ran to the end of the episode. This is the outcome terrain should produce."""
TERMINATION_FAILURE = 2
"""Tracking gave out early: the reference could not be followed."""


class MimicMotionCommand(MotionCommand):
    """Motion command that also reports anchor height error and episode outcomes.

    Selected by pointing ``MotionCommandCfg.class_type`` here. It deliberately has
    no configuration of its own: a parallel configuration class would have to
    restate upstream's fields and would go stale the moment upstream gained one.
    """

    cfg: MotionCommandCfg

    require_motion_axis_metadata = True
    """Refuse a motion without its axis sidecar.

    Body and joint order are per-asset and the archive cannot be checked against
    the robot without the sidecar. A wrong order still simulates -- it just tracks
    the wrong limbs -- so the failure has to be raised at load time.
    """

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        zeros = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self._z_datum_offset = zeros()
        self.metrics["error_anchor_pos_z"] = zeros()
        self.metrics["anchor_z_offset"] = zeros()
        self.metrics["height_datum_offset"] = zeros()
        self._error_sum, self._error_count = zeros(), zeros()
        self._rollout_episodes, self._rollout_error_sum = zeros(), zeros()
        self._rollout_steps_sum, self._rollout_failures, self._rollout_timeouts = zeros(), zeros(), zeros()
        self._rollout_immediate = zeros()
        self._rollout_steps, self._rollout_left, self._rollout_right = zeros(), zeros(), zeros()
        self._rollout_support = zeros()
        self._rollout_mimic_sum, self._rollout_mimic_count = zeros(), zeros()
        self._rollout_touch_count = zeros()
        self.last_termination = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.episode_anchor_z_error_m = zeros()
        """Mean absolute anchor height error over the current episode, in metres."""

        self.metrics["terrain_contact_mimic"] = zeros()
        self._contacts: TerrainContactReader | None = None
        self._contact_reader_failed = False

        self._raster: BodyErrorRaster | None = None
        self._terrain_sensor = self._env.scene.sensors.get(TERRAIN_CONTACT_SENSOR)
        self._foot_columns: list[int] = []
        if self._terrain_sensor is not None:
            self.metrics["terrain_foot_contact"] = zeros()
            self.metrics["terrain_support"] = zeros()
            self._foot_columns = [
                self._terrain_sensor.find_sensors(name)[0][0] for name in (LEFT_FOOT, RIGHT_FOOT)
            ]

    # -- height datum -----------------------------------------------------

    def _update_command(self) -> None:
        super()._update_command()
        # Upstream leaves the reference's Z absolute, so every height term measures
        # against the world height the clip was captured at. Inertial mocap does not
        # hold a world height: measured on one clip, a foot returning to the same XY
        # 6.4 s later reports ground 0.280 m higher, and disagreement across revisited
        # stance cells grows with the gap between visits (0.033 m under a second,
        # 0.134 m at five to twenty). Seating the reference on its own lowest tracked
        # body, against the robot's, leaves the terms measuring posture -- which the
        # clip does carry -- and drops the part of the height it does not. The anchor
        # is not seated: it is the one term left that holds the robot onto the ground.
        self._z_datum_offset = (
            self.robot_body_pos_w[..., 2].min(dim=-1).values - self.body_pos_relative_w[..., 2].min(dim=-1).values
        )
        self.body_pos_relative_w[..., 2] += self._z_datum_offset[:, None]

    # -- measurement ------------------------------------------------------

    def rasterize_body_error(self, grid: HeightGrid, member_index: torch.Tensor) -> BodyErrorRaster:
        """Start recording where the robot's height error is, on the terrain grid.

        Off until called: it costs a scatter over every body of every environment that
        just reset, and only a strategy that acts on the shape of the terrain has any
        use for it.

        Args:
            grid: one tile's geometry. Errors are placed in tile-local coordinates,
                so all members share it.
            member_index: which tile each environment is on, shape ``(num_envs,)``.
        """
        self._member_index = member_index.to(self.device, torch.long)
        self._raster = BodyErrorRaster(grid, int(self._member_index.max()) + 1, device=self.device)
        return self._raster

    @property
    def body_z_error_m(self) -> torch.Tensor:
        """Signed height error of every tracked body. Shape ``(num_envs, bodies)``.

        Positive means the body is above where the reference asks for it, which is
        what terrain in the way looks like. Absolute, undoing the height datum: what
        the terrain has to answer for is the world height it puts the robot at.
        """
        return self.robot_body_pos_w[..., 2] - self.body_pos_relative_w[..., 2] + self._z_datum_offset[:, None]

    @property
    def anchor_z_error_m(self) -> torch.Tensor:
        """Signed anchor height error, robot minus reference. Shape ``(num_envs,)``.

        Positive means the robot rides higher than the motion asks for, which is
        what terrain that is too high looks like.
        """
        return self.robot_anchor_pos_w[:, 2] - self.anchor_pos_w[:, 2]

    def _update_metrics(self) -> None:
        super()._update_metrics()
        error = self.anchor_z_error_m
        self.metrics["error_anchor_pos_z"] = error.abs()
        self.metrics["anchor_z_offset"] = error
        self.metrics["height_datum_offset"] = self._z_datum_offset

        self._error_sum += error.abs()
        self._error_count += 1.0
        self.episode_anchor_z_error_m = self._error_sum / self._error_count.clamp(min=1.0)

        self._rollout_steps += 1.0
        self._record_foot_contact()
        contacts = self._read_terrain_contacts()
        self._record_terrain_contacts(contacts)
        self._record_first_step_error(contacts)

    def _read_terrain_contacts(self) -> ContactBatch | None:
        """This step's robot-terrain contacts, read once for the two things that use them."""
        reader = self._contact_reader()
        return None if reader is None else reader.read()

    def _record_first_step_error(self, batch: ContactBatch | None) -> None:
        """Rasterize body height errors for environments on their first step.

        First step rather than reset: at reset the robot has been written to the
        reference pose but nothing has been integrated, so its height error is
        identically zero and says nothing. One step later it has been pushed out of
        the reference pose by whatever the terrain is doing, and by little else.

        Filed at the contact point, and only for bodies that have one. This field is
        the one thing that writes a height directly -- the cap subtracts it from the
        surface -- so it has to land on the cell that is doing the pushing. A body
        rests on the highest ground under its collision geometry, not on the cell
        under its origin: filing at the origin puts 69 per cent of contacts in the
        wrong cell and the knees off by 1.8 cells, and on a committed terrain the
        highest cell within 0.16 m stands 0.20 m above the centre one at the ninetieth
        percentile. Filed there, a cut lands beside whatever is holding the robot up,
        the error survives it, and the loop never closes.

        A body with no contact is dropped rather than filed. It is being carried by
        the parts that do have one, so its height says nothing about the ground
        beneath it, and cutting there removes support the motion may need.
        """
        if self._raster is None or batch is None:
            return
        first = self._env.episode_length_buf[batch.env] == 1
        if not bool(first.any()):
            return
        envs, body, column = batch.env[first], batch.body[first], batch.column[first]
        point = self.robot.data.body_pos_w[envs, body] + quat_apply(
            self.robot.data.body_quat_w[envs, body], batch.point_local[first]
        )
        # Tile-local XY: every tile is a pure translation of the same grid, and the
        # environment origin is the translation.
        origins = self._env.scene.env_origins[envs]
        self._raster.add(self._member_index[envs], point[:, :2] - origins[:, :2], self.body_z_error_m[envs, column])

    def _record_foot_contact(self) -> None:
        """Count steps in which the terrain is carrying the robot.

        Terrain that never gets touched is as much a failure as terrain that is in
        the way: the anchor-Z error alone cannot tell "walked at the right height"
        from "fell through where the ground should have been".

        Support is any body, not the feet. A motion that sits on a chair, lies on a
        bed or pushes off a platform is held up by its seat, its back or its hands,
        and scoring only the feet would report all of those as unsupported and drive
        the terrain towards whatever the feet could reach instead.

        The per-foot counts stay as diagnostics. Each foot separately says how the
        load was shared, which for a walk is near half and for a stand is near one --
        so it is only meaningful against a particular motion, while the support count
        has a value that is right regardless of what the motion is.
        """
        if self._terrain_sensor is None:
            return
        matrix = self._terrain_sensor.data.force_matrix_w
        matrix = matrix if isinstance(matrix, torch.Tensor) else matrix.torch
        if matrix is None:
            return
        # (envs, bodies, tiles, 3) -> (envs, bodies); tiles do not overlap, so at
        # most one contributes.
        force = matrix.norm(dim=-1).sum(dim=-1)
        loaded = force > CONTACT_FORCE_THRESHOLD_N
        touching = loaded[:, self._foot_columns]
        supported = loaded.any(dim=-1).float()
        self._rollout_left += touching[:, 0].float()
        self._rollout_right += touching[:, 1].float()
        self._rollout_support += supported
        self.metrics["terrain_foot_contact"] = touching.float().mean(dim=-1)
        self.metrics["terrain_support"] = supported

    def _contact_reader(self) -> TerrainContactReader | None:
        """The contact reader, built on first use and only once.

        Deferred because it needs the finalized Newton model, which does not exist
        while the command is being constructed.
        """
        if self._contacts is not None or self._contact_reader_failed:
            return self._contacts
        from isaaclab_newton.physics import NewtonManager

        model = NewtonManager.get_model()
        if model is None:
            return None
        try:
            self._contacts = TerrainContactReader(
                model, self.robot.body_names, list(self.cfg.body_names), device=self.device
            )
        except ValueError:
            # No terrain heightfield in the scene: this env is not a terrain run.
            self._contact_reader_failed = True
        return self._contacts

    def _record_terrain_contacts(self, batch: ContactBatch | None) -> None:
        """Score every contact against where the reference motion put the same point.

        This is the only measurement that ties the terrain to the motion. Everything
        else -- anchor height, episode length, support -- can be bought by raising the
        ground under the robot. Against a uniform lift of the same terrain, this term
        falls monotonically with the lift, so it is the term that makes the correct
        surface win.

        The contact point comes from the solver rather than from the body origin.
        Both ends of the comparison are the *same material point* of the same link,
        placed once by the simulator and once by the motion, which is what makes the
        height between them mean anything. Filing at the body origin instead puts 69
        per cent of contacts in the wrong cell, the knees off by 1.8 cells.

        Contacts that have drifted beyond :data:`CONTACT_FAR_M` horizontally are not
        scored badly, they are dropped from both averages: the robot is standing
        somewhere the motion never went, so its height there is not evidence about that
        cell.

        Averaged over steps rather than over contacts, so a step that touches nothing
        scores zero instead of not being counted, and the number it produces is the
        share of steps the ground was where the motion wanted it rather than an average
        over however many contact points the solver happened to make.

        Contacts are not weighted by their force. The solver reports a constraint
        force, and against a robot weighing 327 N it has a median of 478 N and a
        maximum of 421 kN, with the top one per cent of contacts carrying a fifth of
        the total -- weighting by that would make this a collision detector. Nor is
        force the right weight in principle: the contact point lies on the terrain
        surface either way, so a graze locates the ground as well as a stamp does.
        """
        # Counted for every environment, contacts or not: the denominator is what
        # stops the term being raised by making contacts disappear.
        self._rollout_mimic_count += (self._env.episode_length_buf > CONTACT_SETTLE_STEPS).float()
        if batch is None:
            return

        envs, column, body, local = batch.env, batch.column, batch.body, batch.point_local
        actual = self.robot.data.body_pos_w[envs, body] + quat_apply(self.robot.data.body_quat_w[envs, body], local)
        # The absolute reference, not ``body_pos_relative_w``. That one is re-seated onto
        # the robot's own anchor XY and yaw, so a horizontal offset taken against it is the
        # limb's drift relative to the torso and is blind to the whole robot walking off the
        # motion -- which is the one thing CONTACT_FAR_M exists to catch.
        reference = self.body_pos_w[envs, column] + quat_apply(self.body_quat_w[envs, column], local)

        offset = (actual[:, :2] - reference[:, :2]).norm(dim=-1)
        # Smoothstep so that a contact drifting across the far threshold does not
        # step-change the field it is being written into.
        span = ((CONTACT_FAR_M - offset) / (CONTACT_FAR_M - CONTACT_NEAR_M)).clamp(0.0, 1.0)
        settled = (self._env.episode_length_buf[envs] > CONTACT_SETTLE_STEPS).float()
        gate = span * span * (3.0 - 2.0 * span) * settled
        value = torch.exp(-(actual[:, 2] - reference[:, 2]).abs() / CONTACT_HEIGHT_M)

        # Weighted by the gate rather than counted, so a contact the gate closed is dropped
        # from this step's mean instead of diluting it as a zero. The gate sum is how many
        # full-strength readings the step is worth, floored at one: a step carrying a
        # fraction of a reading scores that fraction, rather than having it normalized back
        # up into a whole one by its own small denominator.
        step_sum = torch.zeros_like(self._rollout_mimic_sum).index_add_(0, envs, gate * value)
        step_gate = torch.zeros_like(self._rollout_mimic_sum).index_add_(0, envs, gate)
        per_step = step_sum / step_gate.clamp(min=1.0)
        self._rollout_mimic_sum += per_step
        # Steps that touched the terrain at all, however far from the reference: a step
        # whose every contact has drifted off the motion still scores zero, as it does
        # in the mean over all steps, and only a step with no contact -- a flight phase
        # -- leaves the mean over touching steps.
        touched = torch.zeros_like(self._rollout_mimic_sum).index_add_(0, envs, settled)
        self._rollout_touch_count += (touched > 0.0).float()
        self.metrics["terrain_contact_mimic"] = per_step

        if self._raster is None:
            return
        origins = self._env.scene.env_origins[envs]
        self._raster.add_contact(self._member_index[envs], actual[:, :2] - origins[:, :2], value, gate)
        # The reset window: before the controller has had time to move the body, where it
        # lands is the reference's and the ground's doing. Measured on one clip, two
        # controllers on one terrain land within 0.6 cm (ankle) and 1.1 cm (wrist) of each
        # other over these steps and drift apart after them, while two terrains under
        # one controller differ by 11 to 13 cm from the first step.
        window = (self._env.episode_length_buf[envs] <= RSI_WINDOW_STEPS).float()
        miss = actual[:, 2] - reference[:, 2]
        near = ((RSI_HEIGHT_FAR_M - miss.abs()) / (RSI_HEIGHT_FAR_M - RSI_HEIGHT_NEAR_M)).clamp(0.0, 1.0)
        near = near * near * (3.0 - 2.0 * near)
        self._raster.add_window_contact(
            self._member_index[envs], actual[:, :2] - origins[:, :2], miss, gate * window * near
        )

    # -- episode bookkeeping ----------------------------------------------

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # Runs before the environment clears its episode length buffer and before
        # the termination manager drops this step's flags, so the episode that
        # just ended can still be read in full.
        if env_ids is None:
            env_ids = slice(None)
        self._record_finished(env_ids)
        extras = super().reset(env_ids)
        # After the pose is written, so the world the solver restarts from is this one.
        clear_warmstart(env_ids)
        self._error_sum[env_ids] = 0.0
        self._error_count[env_ids] = 0.0
        return extras

    def _record_finished(self, env_ids) -> None:
        termination = getattr(self._env, "termination_manager", None)
        if termination is None:
            return
        failed = termination.terminated[env_ids].float()
        timed_out = termination.time_outs[env_ids].float()
        finished = torch.clamp(failed + timed_out, max=1.0)
        if not bool(finished.any()):
            return

        steps = self._env.episode_length_buf[env_ids].float()
        error = self._error_sum[env_ids] / self._error_count[env_ids].clamp(min=1.0)

        self._rollout_episodes[env_ids] += finished
        # Selected rather than multiplied: an environment that has not finished has
        # ``finished == 0``, and ``0 * nan`` is ``nan``, so multiplying would carry a
        # diverged environment's error into a rollout it did not contribute to.
        self._rollout_error_sum[env_ids] += torch.where(finished > 0.0, error, torch.zeros_like(error))
        self._rollout_steps_sum[env_ids] += torch.where(finished > 0.0, steps, torch.zeros_like(steps))
        self._rollout_failures[env_ids] += failed
        self._rollout_timeouts[env_ids] += timed_out
        self._rollout_immediate[env_ids] += failed * (steps <= 1.0).float()

        code = torch.where(
            failed > 0.0,
            torch.full_like(failed, float(TERMINATION_FAILURE)),
            torch.where(timed_out > 0.0, torch.full_like(failed, float(TERMINATION_TIMEOUT)), failed),
        )
        current = self.last_termination[env_ids]
        self.last_termination[env_ids] = torch.where(finished > 0.0, code.long(), current)

    def take_episode_ledger(self) -> EpisodeLedger:
        """Read the episodes finished since the last call, and start a new tally.

        Called at rollout boundaries, where the terrain optimizer runs.
        """
        ledger = EpisodeLedger(
            episodes=self._rollout_episodes.clone(),
            anchor_z_error_sum_m=self._rollout_error_sum.clone(),
            steps_sum=self._rollout_steps_sum.clone(),
            failures=self._rollout_failures.clone(),
            timeouts=self._rollout_timeouts.clone(),
            immediate_failures=self._rollout_immediate.clone(),
            steps=self._rollout_steps.clone(),
            left_foot_contact_steps=self._rollout_left.clone(),
            right_foot_contact_steps=self._rollout_right.clone(),
            support_steps=self._rollout_support.clone(),
            contact_mimic_sum=self._rollout_mimic_sum.clone(),
            contact_samples=self._rollout_mimic_count.clone(),
            contact_touch_samples=self._rollout_touch_count.clone(),
        )
        for buffer in (
            self._rollout_episodes,
            self._rollout_error_sum,
            self._rollout_steps_sum,
            self._rollout_failures,
            self._rollout_timeouts,
            self._rollout_immediate,
            self._rollout_steps,
            self._rollout_left,
            self._rollout_right,
            self._rollout_support,
            self._rollout_mimic_sum,
            self._rollout_mimic_count,
            self._rollout_touch_count,
        ):
            buffer.zero_()
        return ledger
