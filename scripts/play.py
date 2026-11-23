"""Play a trained policy on the terrain its run produced.

    python3 scripts/play.py --run logs/g1_mimic/<run> --viewer

From the run directory it takes the motion (``motion/``), the terrain sample spacing
(``config.yaml``), the policy (the newest ``model_<iteration>.pt``, or ``--checkpoint``) and the
terrain: the tiles stored in that checkpoint, else ``terrain_committed.npz``. ``--terrain`` plays on
another terrain archive instead, on flat ground (``flat``), or on the geometric ceiling
(``ceiling``), the surface training starts from.

``--viewer`` opens the Newton viewer, which draws the robot's meshes and the terrain as installed in
the simulator, showing one environment per tile for up to eight tiles. Without it the policy runs
headless.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", required=True, help="run directory written by scripts/train.py")
parser.add_argument("--checkpoint", default=None, help="model file in the run; the highest-numbered one by default")
parser.add_argument(
    "--terrain",
    default=None,
    help="a terrain archive (.npz), flat or ceiling; by default the checkpoint's terrain, else the run's "
    "terrain_committed.npz",
)
parser.add_argument("--num-envs", type=int, default=4, help="environments, rounded up to a multiple of the tiles")
parser.add_argument("--steps", type=int, default=2000, help="control steps to play; 0 runs until the app is closed")
parser.add_argument("--viewer", action="store_true", help="open the Newton viewer")
parser.add_argument("--debug-vis", action="store_true", help="draw the reference pose markers")
# The launcher parses the command line while adding its options; --run is checked at the final parse.
_required = [action for action in parser._actions if action.required]  # noqa: SLF001
for _action in _required:
    _action.required = False
AppLauncher.add_app_launcher_args(parser)
for _action in _required:
    _action.required = True
args = parser.parse_args()
run_dir = Path(args.run).resolve()
if not run_dir.is_dir():
    raise SystemExit(f"--run {args.run}: no such directory")
# Isaac's viewport cannot draw the Newton heightfield; the Newton viewer draws the terrain.
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy  # noqa: E402
import torch  # noqa: E402
from importlib import metadata  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from mimic_t_gen.motion.archive import load_archive  # noqa: E402
from mimic_t_gen.runtime.newton_hfield import TerrainTiles  # noqa: E402
from mimic_t_gen.tasks.mimic import GYM_ID, G1MimicEnvCfg, MimicPPORunnerCfg, apply_tile_layout  # noqa: E402
from mimic_t_gen.terrain.ceiling import ceiling_for_tile, default_collision_urdf  # noqa: E402
from mimic_t_gen.terrain.hfield import TerrainField  # noqa: E402
from mimic_t_gen.terrain.layout import tile_layout  # noqa: E402
from mimic_t_gen.terrain.plan import TileCfg, plan_tile  # noqa: E402

MAX_SHOWN_TILES = 8


def newest_checkpoint() -> Path:
    models = sorted(run_dir.glob("model_*.pt"), key=lambda path: int(path.stem.split("_")[1]))
    if not models:
        raise SystemExit(f"no model_*.pt in {run_dir}")
    return models[-1]


def run_motion() -> str:
    copies = sorted((run_dir / "motion").glob("*.npz"))
    if not copies:
        raise SystemExit(f"no motion archive in {run_dir / 'motion'}")
    return str(copies[0])


def run_spacing() -> float:
    config = run_dir / "config.yaml"
    settings = yaml.safe_load(config.read_text()) if config.is_file() else {}
    return float(settings.get("spacing", TileCfg.spacing))


def load_terrain(saved_state: dict, checkpoint: Path, plan, archive) -> list[torch.Tensor] | None:
    """Heights of every tile in metres, or ``None`` for flat ground."""
    if args.terrain == "flat":
        print("[play] terrain: flat")
        return None
    if args.terrain == "ceiling":
        heights, ceiling = ceiling_for_tile(plan, archive)
        print(f"[play] terrain: geometric ceiling {ceiling}")
        return [heights]
    if args.terrain is None and saved_state.get("terrain"):
        saved, source = saved_state["terrain"], checkpoint
        tiles = [torch.as_tensor(saved[key], dtype=torch.float32) for key in sorted(saved, key=int)]
    else:
        source = Path(args.terrain) if args.terrain else run_dir / "terrain_committed.npz"
        if not source.is_file():
            raise SystemExit(f"no terrain at {source}; pass --terrain flat or --terrain ceiling")
        with numpy.load(source, allow_pickle=False) as data:
            tiles = [torch.as_tensor(data[key], dtype=torch.float32) for key in sorted(data.files, key=int)]
    print(f"[play] terrain: {len(tiles)} tiles from {source}")
    for member, tile in enumerate(tiles):
        if tuple(tile.shape) != plan.grid.shape:
            raise SystemExit(f"tile {member} is {tuple(tile.shape)}, but the run's grid is {plan.grid.shape}")
        print(f"[play]   tile {member}: [{float(tile.min()):+.4f}, {float(tile.max()):+.4f}] m")
    return tiles


def live_viewer():
    """The Newton viewer the simulation context opened, if any."""
    from isaaclab.sim import SimulationContext

    for visualizer in getattr(SimulationContext.instance(), "_visualizers", []):
        viewer = getattr(visualizer, "_viewer", None)
        if viewer is not None:
            return viewer
    return None


def main() -> None:
    checkpoint = Path(args.checkpoint) if args.checkpoint else newest_checkpoint()
    if not checkpoint.is_absolute():
        checkpoint = run_dir / checkpoint
    motion = run_motion()
    print(f"[play] run {run_dir}")
    print(f"[play] checkpoint {checkpoint.name}, motion {Path(motion).name}")
    saved_state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    archive = load_archive(motion, require_metadata=False)
    plan = plan_tile(archive, TileCfg(spacing=run_spacing()))
    heights = load_terrain(saved_state, checkpoint, plan, archive)
    members = 1 if heights is None else len(heights)

    if args.num_envs % members:
        args.num_envs += members - args.num_envs % members
        print(f"[play] {args.num_envs} environments, so that each of the {members} tiles carries as many")
    env_cfg = G1MimicEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.num_members = members
    env_cfg.commands.motion.motion_file = motion
    env_cfg.commands.motion.debug_vis = args.debug_vis
    env_cfg.sim.device = args.device
    layout = tile_layout(plan.grid, members, gap=env_cfg.tile_gap)
    apply_tile_layout(env_cfg, layout)
    if args.viewer:
        from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonVisualizerCfg

        from mimic_t_gen.runtime.visual_meshes import VisualMeshes

        # Environments fill the tiles in order, so these are the first of each tile.
        shown = list(range(0, args.num_envs, args.num_envs // members))[:MAX_SHOWN_TILES]
        env_cfg.sim.visualizer_cfgs = [NewtonVisualizerCfg(max_visible_envs=len(shown), visible_env_indices=shown)]
        meshes = VisualMeshes(default_collision_urdf())
        meshes.register()

    tiles = TerrainTiles(grids=list(layout.grids), visible=not args.viewer)
    tiles.register()
    env = gym.make(GYM_ID, cfg=env_cfg, render_mode=None)
    try:
        field = TerrainField(tiles)
        for member in range(members):
            if heights is None:
                receipt = field.install_flat(member, 0.0)
            else:
                receipt = field.install(member, heights[member].to(args.device))
            print(f"[install] tile {member}: {receipt.describe()}")
            if not receipt.consistent:
                raise SystemExit(f"tile {member} differs between Newton and MuJoCo-Warp storage")

        agent_cfg = MimicPPORunnerCfg()
        agent_cfg.device = args.device
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        # Onto this machine's device, whichever device the checkpoint was saved from.
        runner.load(str(checkpoint), map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=agent_cfg.device)

        viewer = None
        surfaces = []
        if args.viewer:
            from mimic_t_gen.runtime.terrain_mesh import TerrainMesh

            print(f"[play] visual meshes {meshes.describe()}")
            viewer = live_viewer()
            if viewer is None:
                raise SystemExit("no Newton viewer to draw into")
            surfaces = [TerrainMesh(grid, name=f"/terrain/tile_{i}") for i, grid in enumerate(layout.grids)]

        observations = wrapped.get_observations()
        steps = 0
        while simulation_app.is_running() and (args.steps == 0 or steps < args.steps):
            with torch.inference_mode():
                observations, _, _, _ = wrapped.step(policy(observations))
            for member, surface in enumerate(surfaces):
                surface.update(field.read_heights(member))
                if surface.log(viewer):
                    print(f"[play] tile {member} drawn, heights {surface.sha256[:12]}")
            steps += 1
        print(f"[play] {steps} control steps")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
