"""The mimic task: upstream tracking, on terrain we control.

Imitation itself is upstream's -- the tracking rewards, the terminations, the
observation groups, the action scale, the G1 asset. What changes is only what has to:

* **Physics backend.** Upstream configures PhysX. Terrain here is a Newton
  heightfield written in place every cycle, so the environment runs on Newton with
  the MuJoCo-Warp solver.
* **No ground plane.** Upstream imports an infinite plane. That plane would sit
  under every terrain tile and carry the robot's weight, making terrain height
  irrelevant. The scene has no ground at all; the only collider under the robot is
  the heightfield.
* **Environment origins.** Environments are divided among terrain tiles instead of
  being spread over a grid, which is what makes a population of terrains possible
  within one environment.
* **Terrain in the observations.** The actor and the critic both see a height scan
  of the ground around the robot (:func:`.mdp.terrain_obs.terrain_height_scan`).
* **Reference height.** The body terms measure posture rather than world height;
  the anchor terms stay in world coordinates (see :class:`MimicMotionCommand`).
* **Measurement.** A motion command subclass reports anchor height error and
  episode outcomes, and a second contact sensor reports forces against the terrain
  specifically.
* **No sim-to-real randomization.** What comes out of training is a terrain and a
  policy read in simulation, so there is no modelling gap to buy robustness against.

The terrain itself is not configured here, because it is not a scene entity: it is
registered directly with Newton at model build time. What is configured is how many
tiles there are and where they sit, and that has to come from the terrain build,
whose extent is only known once the motion is read. So the layout is applied by
:func:`apply_tile_layout` after the build is loaded, rather than in ``__post_init__``.
"""

from __future__ import annotations

from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg

from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
from whole_body_tracking.tasks.tracking.tracking_env_cfg import MySceneCfg

from ...runtime.readout import CONTACT_FORCE_THRESHOLD_N, TERRAIN_SHAPE_EXPR
from ...terrain.layout import TileLayout
from .mdp.diverged import diverged
from .mdp.motion_command import TERRAIN_CONTACT_SENSOR, MimicMotionCommand
from .mdp.terrain_obs import terrain_height_scan
from .tile_origins import TileOriginsCfg


@configclass
class MimicSceneCfg(MySceneCfg):
    """Upstream's scene with the ground replaced and one sensor added."""

    terrain: TileOriginsCfg = TileOriginsCfg(
        prim_path="/World/ground",
        env_spacing=0.0,
        tile_origins=[(0.0, 0.0, 0.0)],
        debug_vis=False,
    )
    """Assigns environment origins and imports nothing. The heightfield tiles are
    registered with Newton directly, and no plane may exist under them."""

    terrain_contact: NewtonContactSensorCfg = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        filter_shape_prim_expr=[TERRAIN_SHAPE_EXPR],
        history_length=0,
        force_threshold=CONTACT_FORCE_THRESHOLD_N,
    )
    """Force against the terrain specifically. Filtering happens at the shape level
    because terrain has no rigid body for a body-level filter to resolve. Upstream's
    ``contact_forces`` sensor stays as it is: it answers which bodies touch
    anything, which is what the undesired-contact penalty needs, not what they
    touch.

    The field name is what the motion command looks the sensor up by, so it has to
    stay equal to ``TERRAIN_CONTACT_SENSOR``."""


@configclass
class G1MimicEnvCfg(G1FlatEnvCfg):
    """G1 motion tracking on a writable heightfield."""

    scene: MimicSceneCfg = MimicSceneCfg(num_envs=4096, env_spacing=0.0)

    num_members: int = 1
    """How many terrain tiles, and therefore how many terrains are evaluated at
    once. ``num_envs`` must divide by this."""

    tile_gap: float = 2.0
    """Clearance between adjacent tiles [m]. Tiles are global Newton shapes and so
    collide with every world; the gap is what keeps a robot on its own tile."""

    def __post_init__(self):
        super().__post_init__()
        if not hasattr(self.scene, TERRAIN_CONTACT_SENSOR):
            raise AttributeError(f"the terrain contact sensor must be a scene entity named {TERRAIN_CONTACT_SENSOR!r}")
        self._drive_the_joints()
        # Zero weight: surviving earns nothing, as upstream. The tracking terms already
        # make the return positive, and a constant per-step payment carries no gradient
        # while drowning the terms that do.
        self.rewards.alive = RewTerm(func=mdp.is_alive, weight=0.0)
        # Upstream charges for any contact outside the two feet and two wrists, which
        # on a flat floor is a fall detector and costs nothing otherwise. A motion here
        # may sit, lie down and push off with its hands, and the terrain is built to
        # meet whichever body is lowest, so the same term would charge the motion for
        # doing exactly what it is supposed to.
        self.rewards.undesired_contacts.weight = 0.0
        # Every other termination compares against a threshold, and a comparison
        # against nan is false, so without this the one environment that has stopped
        # being simulated is the one they all agree is fine.
        self.terminations.diverged = DoneTerm(func=diverged)

        # No sim-to-real randomization: each draw buys robustness to a gap that
        # training here does not have to cross, and a policy that has to be right on
        # one surface would be asked to be approximately right on a distribution of
        # them instead. Removed are the startup draws for friction, restitution, link
        # COM and joint default offsets; the interval push; the reset draws on root
        # pose, root velocity and joint position; and the policy observation
        # corruption. Events are removed rather than given empty ranges: the push
        # assigns the velocity it samples, so a zero range would pin the root at rest.
        # Which frame an episode starts on is not one of them: upstream's adaptive
        # start sampling stays, since without it nothing past the clip's first seconds
        # is ever visited.
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.push_robot = None
        self.observations.policy.enable_corruption = False
        # The command reads these through ``dict.get(key, (0.0, 0.0))``, so an
        # empty mapping is the identity rather than a missing key.
        self.commands.motion.pose_range = {}
        self.commands.motion.velocity_range = {}
        self.commands.motion.joint_position_range = (0.0, 0.0)

        # The ground under the robot, for the critic and the policy alike. The
        # policy's copy is uncorrupted, as the rest of its group is.
        self.observations.critic.terrain_height = ObsTerm(func=terrain_height_scan)
        self.observations.policy.terrain_height = ObsTerm(func=terrain_height_scan)

        # Newton, with MuJoCo-Warp contacts. Per-partner contact forces are only
        # trustworthy on this pipeline, and it is the pipeline whose heightfield
        # storage is shared across worlds, which is what the tile layout relies on.
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                integrator="implicitfast",
                cone="pyramidal",
                impratio=1.0,
                use_mujoco_contacts=True,
            ),
            num_substeps=1,
        )
        # Cloning uses the grid pose rather than the origins, so the grid is
        # collapsed to a point to keep the two from disagreeing. Environments
        # sharing an origin is harmless: they are separate Newton worlds. Terrain
        # friction is not taken from ``sim.physics_material`` on this backend; it
        # comes from Newton's shape defaults, whose ``mu`` of 1.0 already matches
        # the plane upstream configured.
        self.scene.env_spacing = 0.0

        # Swapping the implementation rather than rebuilding the configuration:
        # the subclass adds no fields, and copying upstream's settings across by
        # hand would silently drop any field upstream adds later.
        self.commands.motion.class_type = MimicMotionCommand
        # Reference-pose markers are one prim per tracked body per environment.
        # Useful when watching a single environment, wasteful at training scale.
        self.commands.motion.debug_vis = False

    def _drive_the_joints(self) -> None:
        """Give the URDF converter the gains the actuators are going to hold.

        Upstream imports the robot with ``PDGainsCfg(stiffness=0, damping=0)`` and
        lets the actuator configuration supply the real gains at runtime. That is
        fine on PhysX, where a drive is a position drive whatever its gains are. It
        is not fine here: Newton reads zero gains as ``JointTargetMode.EFFORT``, and
        MuJoCo-Warp only builds actuators for the position and velocity modes, so the
        model comes out with ``nu = 0`` -- no actuators at all, joint stiffness and
        damping zero, the armature the only thing carried across. Position targets
        are then written every step into a solver with nothing to apply them with,
        while ``ImplicitActuator`` computes no effort of its own because it is meant
        to let the simulation do the PD. Nothing drives the robot, and nothing says
        so: ``applied_torque`` keeps reporting the torque Lab computed on the side.

        Measured, joints started at zero and commanded to the default stance, three
        seconds in free fall: with upstream's zero gains they do not move at all, and
        with these they settle to 0.037 rad. A token non-zero value is not enough --
        the converter's numbers are compiled into the MuJoCo actuators, and 1.0 still
        leaves 0.304 rad -- so this reads the real gains rather than setting a flag.
        """
        stiffness: dict[str, float] = {}
        damping: dict[str, float] = {}
        for actuator in self.scene.robot.actuators.values():
            for expr in actuator.joint_names_expr:
                stiffness[expr] = (
                    actuator.stiffness[expr] if isinstance(actuator.stiffness, dict) else actuator.stiffness
                )
                damping[expr] = actuator.damping[expr] if isinstance(actuator.damping, dict) else actuator.damping
        self.scene.robot.spawn.joint_drive.gains.stiffness = stiffness
        self.scene.robot.spawn.joint_drive.gains.damping = damping


def apply_tile_layout(cfg: G1MimicEnvCfg, layout: TileLayout) -> None:
    """Point the environment origins at a tile layout.

    Called once the terrain build is loaded, since tile spacing depends on the
    tile's extent. Member 0 sits at the world origin because the terrain was built
    in the reference motion's own frame.
    """
    if layout.num_members != cfg.num_members:
        raise ValueError(f"layout has {layout.num_members} tiles but the environment expects {cfg.num_members}")
    cfg.scene.terrain.tile_origins = [tuple(float(v) for v in origin) for origin in layout.origins]
