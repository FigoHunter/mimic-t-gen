"""Train the imitation policy and sculpt the terrain under it, for one reference motion.

Every terrain tile starts from the geometric ceiling: the highest surface the reference
motion never intersects, read off the G1's collision geometry. A PPO imitation policy
then trains on all tiles at once while the terrain sculptor edits them. The tiles fall
into ``--cycle-phases`` groups whose windows of ``--cycle-iterations`` learning
iterations are offset; the first tile of each group is a reference tile holding the
consolidated surface, and every other tile is scored against the reference of its own
window. Every ``--consolidate-every`` sweeps, and once more at the end, every tile is put
on the best surface measured, which is the terrain the run exports.

    python3 scripts/train.py --config configs/train.yaml --motion <motion.npz | motion.npy>

A run directory ``<log-root>/g1_mimic/<date>_<time>[_<run-name>]/`` holds:

* ``config.yaml``: every option as resolved; ``--config`` it to repeat the run.
* ``motion/``: the run's own copy of the motion archive (a raw ``.npy`` is converted here).
* ``params/env.yaml``, ``params/agent.yaml``: the environment and PPO configuration.
* ``model_<iteration>.pt``: checkpoints; each also holds every tile's terrain under ``"terrain"``.
* ``terrain_committed.npz``: the final terrain, one ``(nrow, ncol)`` height array in metres per
  tile, keyed ``"0"``, ``"1"``, ...; ``params/terrain_committed.yaml`` is what was written to
  the simulator for each tile.
* TensorBoard event files.

What to watch: ``Terrain/<tile>/immediate_failure_rate`` should fall to zero (anything else
is terrain holding the robot above its spawn pose), ``Terrain/<tile>/support_rate`` should
approach one, and ``Terrain/<tile>/episode_steps`` should rise. MuJoCo-Warp prints "height
field collision overflow" when one geom has more than fifty contacts against a tile; it is
expected while the policy still falls over and should disappear as episodes lengthen.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
from isaaclab.app import AppLauncher


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Shows every default and keeps the module docstring's layout."""


parser = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
parser.add_argument(
    "--config",
    default=None,
    help="YAML file setting any option below by its name with underscores; the command line wins",
)
parser.add_argument(
    "--motion",
    default=None,
    help="reference motion: an archive .npz, or a raw (T, 36) .npy of root position, root quaternion "
    "(xyzw) and the 29 joint angles in URDF order",
)
parser.add_argument("--motion-fps", type=float, default=50.0, help="frame rate of a raw .npy")
parser.add_argument("--num-envs", type=int, default=8192, help="environments, split evenly among the tiles")
parser.add_argument("--members", type=int, default=64, help="terrain tiles trained on at once")
parser.add_argument("--max-iterations", type=int, default=12000, help="learning iterations")
parser.add_argument("--seed", type=int, default=0, help="seed of the environment, the policy and the sculptor")
parser.add_argument("--run-name", default="", help="suffix of the run directory")
parser.add_argument("--log-root", default="logs", help="directory run directories are created in")
parser.add_argument("--spacing", type=float, default=0.08, help="terrain sample spacing, metres")
parser.add_argument("--low-weight", type=float, default=0.2, help="objective cost of a tile's mean height")
parser.add_argument("--flat-weight", type=float, default=1.0, help="objective cost of local extrema of the surface")
parser.add_argument("--edit-weight", type=float, default=0.02, help="objective cost of moving the ground per window")
parser.add_argument(
    "--mimic-weight", type=float, default=1.0, help="objective weight of contacts landing where the reference puts them"
)
parser.add_argument(
    "--guard-patience",
    type=int,
    default=2,
    help="windows a tile may score below its best surface before it reverts to it",
)
parser.add_argument("--cycle-iterations", type=int, default=96, help="learning iterations per terrain window")
parser.add_argument(
    "--cycle-phases", type=int, default=8, help="phase groups with offset windows, each with one reference tile"
)
parser.add_argument(
    "--consolidate-every",
    type=int,
    default=10,
    help="sweeps of every tile between consolidations onto the best surface; 0 never consolidates",
)
parser.add_argument("--terrain-device", default="cuda:0", help="device of the sculptor's surfaces and networks")
parser.add_argument(
    "--background-terrain-update",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run the sculptor's update on a worker thread while the simulation goes on",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.config:
    settings = yaml.safe_load(Path(args.config).read_text()) or {}
    unknown = sorted(set(settings) - set(vars(args)))
    if unknown:
        raise SystemExit(f"{args.config} sets options that do not exist: {', '.join(unknown)}")
    # As defaults, so anything also given on the command line still wins.
    parser.set_defaults(**settings)
    args = parser.parse_args()
if not args.motion:
    raise SystemExit("no motion: pass --motion, or set motion in the --config file")
if not Path(args.motion).is_file():
    raise SystemExit(f"--motion {args.motion}: no such file")
if args.members < 2 * args.cycle_phases:
    raise SystemExit(
        f"{args.members} tiles over {args.cycle_phases} phases leave a phase group without an exploration "
        "tile beside its reference tile; give --members at least twice --cycle-phases"
    )
if args.guard_patience < 1:
    raise SystemExit(f"--guard-patience must be at least 1, got {args.guard_patience}")
args.motion = os.path.abspath(args.motion)
# Isaac's viewport cannot draw the Newton heightfield, so rendering stays off.
args.headless = True
# The options as resolved, taken before the launcher adds keys of its own.
OPTIONS = {action.dest: getattr(args, action.dest) for action in parser._actions if hasattr(args, action.dest)}  # noqa: SLF001

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy  # noqa: E402
from datetime import datetime  # noqa: E402
from importlib import metadata  # noqa: E402

from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg  # noqa: E402

from mimic_t_gen.motion.archive import load_archive  # noqa: E402
from mimic_t_gen.motion.convert import archive_for  # noqa: E402
from mimic_t_gen.runner.cycle import CycleCfg, TerrainCycle, episodes_per_cycle  # noqa: E402
from mimic_t_gen.runner.finite_obs import FiniteObservations  # noqa: E402
from mimic_t_gen.runner.on_policy import HookedOnPolicyRunner  # noqa: E402
from mimic_t_gen.runtime.newton_hfield import TerrainTiles  # noqa: E402
from mimic_t_gen.sculptor import GuardedSculptor, Objective, TerrainSculptor  # noqa: E402
from mimic_t_gen.tasks.mimic import GYM_ID, G1MimicEnvCfg, MimicPPORunnerCfg, apply_tile_layout  # noqa: E402
from mimic_t_gen.terrain.ceiling import ceiling_for_tile  # noqa: E402
from mimic_t_gen.terrain.hfield import TerrainField  # noqa: E402
from mimic_t_gen.terrain.layout import tile_layout  # noqa: E402
from mimic_t_gen.terrain.plan import TilePlan, TileCfg, plan_tile  # noqa: E402


def save_run_config(log_dir: str) -> None:
    """Write every option as this run resolved it, as a file ``--config`` accepts."""
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "config.yaml"), "w") as handle:
        yaml.safe_dump(OPTIONS, handle, sort_keys=False)


def terrain_heights(cycle: TerrainCycle) -> dict[str, numpy.ndarray]:
    """The surface the sculptor recommends for each tile, read without installing it.

    ``cycle.commit`` installs as well, which is right at the end of a run and wrong in the
    middle of one, where it would replace the edits being measured.
    """
    return {
        str(member): cycle.optimizer.committed(cycle.field.grid(member), member).cpu().numpy()
        for member in range(cycle.num_members)
    }


def make_cycle(env, field: TerrainField, command, agent_cfg, plan: TilePlan, start) -> TerrainCycle:
    """The guarded sculptor, scored on the objective, driven by the terrain cycle."""
    objective = Objective(
        max_episode_steps=int(env.max_episode_length),
        low_weight=args.low_weight,
        flat_weight=args.flat_weight,
        edit_weight=args.edit_weight,
        mimic_weight=args.mimic_weight,
    )
    sculptor = TerrainSculptor(
        plan.grid,
        start,
        objective,
        field.num_members,
        # One reference tile per phase group; the groups are round robin, so these are
        # the first ``cycle_phases`` tiles.
        control_members=args.cycle_phases,
        cycles_per_sweep=args.cycle_phases,
        floor_m=plan.ground_m,
        seed=args.seed,
        background_update=args.background_terrain_update,
        device=args.terrain_device,
    )
    guarded = GuardedSculptor(sculptor, patience=args.guard_patience)
    cycle_cfg = CycleCfg(
        iterations=args.cycle_iterations,
        phases=args.cycle_phases,
        report_every=1,
        consolidate_every=args.consolidate_every,
    )
    per_cycle = episodes_per_cycle(env, cycle_cfg, agent_cfg.num_steps_per_env)
    print(f"[cycle] {args.cycle_iterations} iterations, about {per_cycle:.2f} episodes per environment")
    if per_cycle < 1.0:
        print("[cycle] WARNING: shorter than one episode, so most environments will contribute nothing")
    cycle = TerrainCycle(env, field, command, guarded, cfg=cycle_cfg)
    print(f"[cycle] phases {cycle.plan.describe()}")
    return cycle


def main() -> None:
    agent_cfg = MimicPPORunnerCfg()
    log_dir = os.path.join(
        os.path.abspath(args.log_root),
        agent_cfg.experiment_name,
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else ""),
    )
    save_run_config(log_dir)
    # The run reads its own copy of the motion, so the run directory is self-contained.
    motion = str(archive_for(args.motion, args.motion_fps, log_dir))
    archive = load_archive(motion, require_metadata=False)
    plan = plan_tile(archive, TileCfg(spacing=args.spacing))
    start, ceiling = ceiling_for_tile(plan, archive)
    print(f"[ceiling] {ceiling}")
    print(
        f"[terrain] {plan.grid.shape} samples, window [{plan.grid.min_z:.3f}, {plan.grid.max_z:.3f}] m, "
        f"ceiling [{float(start.min()):.3f}, {float(start.max()):.3f}] m"
    )

    agent_cfg.device = args.device
    agent_cfg.run_name = args.run_name
    agent_cfg.max_iterations = args.max_iterations
    agent_cfg.seed = args.seed

    env_cfg = G1MimicEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.num_members = args.members
    env_cfg.commands.motion.motion_file = motion
    env_cfg.sim.device = args.device
    env_cfg.seed = agent_cfg.seed
    env_cfg.log_dir = log_dir

    layout = tile_layout(plan.grid, args.members, gap=env_cfg.tile_gap)
    apply_tile_layout(env_cfg, layout)
    print(f"[layout] {layout.describe()}")

    # Tiles become part of the Newton model, so they are registered before the
    # environment builds the simulation.
    tiles = TerrainTiles(grids=list(layout.grids))
    tiles.register()
    env = gym.make(GYM_ID, cfg=env_cfg, render_mode=None)
    # The write path exists only once the model does. Every tile starts on the ceiling.
    field = TerrainField(tiles)
    for member in range(args.members):
        receipt = field.install(member, start)
        print(f"[install] {receipt.describe()}")
        if not receipt.consistent:
            raise SystemExit(f"tile {member} differs between Newton and MuJoCo-Warp storage")

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    wrapped = FiniteObservations(env, clip_actions=agent_cfg.clip_actions, report_dir=log_dir)
    runner = HookedOnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    command = env.unwrapped.command_manager.get_term("motion")
    cycle = make_cycle(env.unwrapped, field, command, agent_cfg, plan, start)
    runner.iteration_hook = cycle.on_iteration
    runner.terrain_snapshot = lambda: terrain_heights(cycle)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    print_dict({"log_dir": log_dir, "num_envs": args.num_envs, "members": args.members})

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # Every tile ends on the best surface any of them measured, so all export the same terrain.
    print(f"[commit] final consolidation: {cycle.optimizer.consolidate()}")
    # The installed terrain is the sculptor's last edit; the recommendation is what is exported.
    written = cycle.commit()
    path = os.path.join(log_dir, "terrain_committed.npz")
    numpy.savez(path, **terrain_heights(cycle))
    dump_yaml(os.path.join(log_dir, "params", "terrain_committed.yaml"), written)
    print(f"[commit] recommended terrain written to {path}")
    for member, receipt in written.items():
        print(f"[commit] tile {member}: {receipt}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # The app's shutdown hooks exit with success whatever Python was doing, so a
        # failure reports itself and exits here.
        import sys
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    simulation_app.close()
