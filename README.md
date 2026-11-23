# Mimic-T-Gen

Training code for **Mimic-T-Gen: Co-Optimization of Terrain and Policy for Physics-Based Humanoid Motion Imitation**.

Motion-only recordings of people climbing stairs, stepping onto boxes or sitting down carry no geometry of the scene
they were recorded in. Mimic-T-Gen recovers an executable terrain for such a clip in physics simulation, without scene
observations or object templates. A dense terrain sculptor and a PPO imitation policy for the Unitree G1 are trained
together. The sculptor edits the ground from execution feedback (how well the policy tracks the motion on it) and from
contact consistency (whether the robot touches the ground where the reference motion does).

This repository trains the policy and the terrain for one reference motion. It includes one sample motion,
`data/upstairs.npy` (see [Sample motion](#sample-motion)); other data (motions, terrains, policies) is not included.

## Method in brief

- Every terrain tile starts from the geometric ceiling: the highest height field the reference motion never
  intersects, computed from the G1's collision geometry.
- A PPO imitation policy (BeyondMimic's tracking task) trains on many tiles at once (`--members`, 64 by default), each
  with its own height field.
- The tiles form phase groups (`--cycle-phases`) whose terrain windows of `--cycle-iterations` learning iterations are
  offset. The first tile of each group is a reference tile that holds the consolidated surface. The other tiles are
  exploration tiles; their edits are scored against the reference measured in the same window.
- The sculptor is an actor-critic that proposes dense height edits. Its objective rewards tracking and contact
  consistency, and charges mean height, local extrema, holes, edits and leaving the feasible height range.
- A guard reverts a tile to its best surface after it scores below that surface for `--guard-patience` windows. Every
  `--consolidate-every` sweeps, and once more at the end, every tile adopts the best surface measured. That surface is
  the exported terrain.

## Requirements

Tested on Linux x86_64 with one NVIDIA RTX 5090 and:

| Package | Version | Installed in |
|---|---|---|
| Python | 3.12 | your environment |
| [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/download.html) | 6.0.0.1 | step 1 |
| PyTorch | 2.10.0 (CUDA 12.8) | step 1 |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0-beta2) | 3.0.0-beta2 (git tag `v3.0.0-beta2`), with `isaaclab_newton` and `isaaclab_rl` | step 2 |
| [Newton](https://github.com/newton-physics/newton) | 1.2.1 | step 2, pinned by `isaaclab_newton` |
| MuJoCo, [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) | 3.8.1 | step 2, with Newton |
| [Warp](https://github.com/NVIDIA/warp) | 1.13.0 | step 2, with Newton |
| gymnasium | 1.2.1 | step 2 |
| BeyondMimic (`whole_body_tracking`) | trimmed copy in `third_party/` | step 3 |
| [rsl-rl-lib](https://pypi.org/project/rsl-rl-lib/4.0.1/) | 4.0.1 | step 3 |

The simulation runs on Isaac Lab's Newton backend with MuJoCo-Warp contacts. Each terrain tile is a Newton height
field.

RSL-RL trains only the PPO imitation policy. The terrain sculptor's soft actor-critic is implemented in
`mimic_t_gen/sculptor/` on plain PyTorch, so no other reinforcement-learning package is needed.

## Installation

1. Create a Python 3.12 environment, then install Isaac Sim 6.0.0.1 and PyTorch 2.10.0:

   ```bash
   pip install "isaacsim[all,extscache]==6.0.0.1" --extra-index-url https://pypi.nvidia.com
   pip install -U torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
   ```

2. Install Isaac Lab from the `v3.0.0-beta2` tag. The default install includes the Newton backend and `isaaclab_rl`:

   ```bash
   git clone --branch v3.0.0-beta2 https://github.com/isaac-sim/IsaacLab.git
   cd IsaacLab
   ./isaaclab.sh --install
   ```

   Steps 1 and 2 follow the
   [Isaac Lab installation guide at this tag](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2/docs/source/setup/installation/pip_installation.rst).
   See it for system requirements and troubleshooting.

3. In the same environment, from the root of this repository:

   ```bash
   pip install -e third_party/whole_body_tracking
   pip install -e .
   ```

   The second command installs `rsl-rl-lib==4.0.1`. Isaac Lab's default install brings rsl-rl-lib 5.0.1, which this
   code has not been tested with; the pin replaces it.

`third_party/whole_body_tracking` is a trimmed copy of [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking)
(MIT). It holds the G1 tracking task and the G1 robot description, adapted to Isaac Lab 3.0.

## Reference motion

`--motion` takes one of two formats:

- **A raw `.npy` array** of shape `(T, 36)`, sampled at `--motion-fps` (50 Hz by default). Each row holds:
  - the root position (x, y, z) in metres, with z up;
  - the root orientation as a quaternion (x, y, z, w);
  - the 29 joint angles in radians, in this order:

  ```text
  left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll,
  right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll,
  waist_yaw, waist_roll, waist_pitch,
  left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow,
  left_wrist_roll, left_wrist_pitch, left_wrist_yaw,
  right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow,
  right_wrist_roll, right_wrist_pitch, right_wrist_yaw
  ```

  Every name ends in `_joint` in the URDF.
- **A motion archive `.npz`**, optionally with a sidecar `.json`. Archives are written by
  `mimic_t_gen.motion.convert.convert`, and each run keeps a copy in its `motion/` directory.

At start-up the run converts the motion through the G1's forward kinematics into its own directory, so a run
directory is self-contained. To convert ahead of time:

```bash
python3 -c "from mimic_t_gen.motion.convert import convert; convert('motion.npy', 50.0, 'motion.npz')"
```

Each tile is a 10 m square, centred on the motion's horizontal extent. The motion, with 0.5 m of body reach on every
side, must fit inside it.

## Sample motion

`data/upstairs.npy` is a 10 s raw motion in the `.npy` format above, at 50 Hz. A person walks to a short staircase,
climbs two steps of about 0.14 m each, and walks on along the landing.

It comes from sequence `double-stairs_lee_01` of [EgoHTR](https://huggingface.co/datasets/leggedrobotics/egohtr)
(Brandes et al., 2026), specifically from the dataset's G1 retargeting (`retargeted/g1_gmr_isaaclab`). EgoHTR is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the sample is shared under the same
licence.

Changes from the source:

- two invalid frames dropped;
- resampled from 30 Hz to 50 Hz (positions and joint angles linearly, the root orientation by slerp);
- root quaternion reordered from `wxyz` to `xyzw`;
- translated so that the lowest foot point rests at z = 0 and the horizontal range of the root over the whole
  sequence is centred on the origin;
- cut to seconds 1 to 11 of the sequence, which is the ascent only (the sequence goes on to step back down).

If you use the sample, please cite EgoHTR:

```bibtex
@misc{brandes2026egohtregocentric4ddemonstrations,
      title={EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal},
      author={Alex Brandes and Haig Conti Georges Sajelian and Manthan Patel and Dominik Hollidt and Chenhao Li and Matthias Heyrman and Oliver Hausdoerfer and Manuel Kaufmann and Xi Wang and Jonas Frey and Angela P. Schoellig and Christian Holz and Marc Pollefeys and Marco Hutter},
      year={2026},
      eprint={2607.13472},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2607.13472},
}
```

## Training

```bash
python3 scripts/train.py --config configs/train.yaml --motion data/upstairs.npy
```

`configs/train.yaml` holds the full training settings, one commented option per line. Any option given on the command
line overrides the config. `python3 scripts/train.py --help` lists every option with its default.

The defaults simulate 8,192 environments on 64 tiles for 12,000 learning iterations, on one GPU. To check an
installation quickly:

```bash
python3 scripts/train.py --config configs/train.yaml --motion data/upstairs.npy --num-envs 512 --members 8 --cycle-iterations 4 --cycle-phases 2 --consolidate-every 2 --max-iterations 24
```

`--members` must be at least twice `--cycle-phases`. The simulation always runs headless. Isaac Lab's launcher options,
such as `--device`, are accepted.

## Outputs

Each run writes to `logs/g1_mimic/<date>_<time>[_<run-name>]/`; set the root and suffix with `--log-root` and
`--run-name`.

| Path | Contents |
|---|---|
| `config.yaml` | Every option as resolved. Pass it to `--config` to repeat the run. |
| `motion/` | The run's copy of the motion archive. |
| `params/env.yaml`, `params/agent.yaml` | Environment and PPO configuration. |
| `model_<iteration>.pt` | Policy checkpoints, every 500 iterations and at the end. Each one also holds every tile's terrain under `"terrain"`. |
| `terrain_committed.npz` | The final terrain: one height array per tile, in metres, keyed `"0"`, `"1"`, ... |
| `params/terrain_committed.yaml` | What was written to the simulator for each tile. |
| `events.out.tfevents.*` | TensorBoard logs. |

A height array is a vertex grid of `(nrow, ncol)` samples at `--spacing` (0.08 m by default: 126 × 126 samples). It
spans the tile with samples on both edges and is indexed `[row, col] = [y, x]`.

Follow training with `tensorboard --logdir logs`:

- `Terrain/<tile>/immediate_failure_rate` should fall to zero. Any other value means the terrain holds the robot above
  the pose it spawns in.
- `Terrain/<tile>/support_rate` should approach one.
- `Terrain/<tile>/episode_steps` should rise.

While the policy still falls, MuJoCo-Warp may print "height field collision overflow". This is expected and should
stop as episodes lengthen.

## Playing a trained policy

```bash
python3 scripts/play.py --run logs/g1_mimic/<run> --viewer
```

The script reads everything it needs from the run directory:

- the motion, from `motion/`;
- the terrain sample spacing, from `config.yaml`;
- the policy: the newest `model_<iteration>.pt`, or the one given with `--checkpoint`;
- the terrain: the tiles stored in that checkpoint, else `terrain_committed.npz`.

Options:

- `--terrain` plays on another terrain archive (`.npz`), on flat ground (`flat`), or on the geometric ceiling
  (`ceiling`), the surface training starts from.
- `--viewer` opens the Newton viewer. It draws the robot's meshes and the terrain as installed in the simulator, one
  environment per tile for up to eight tiles. Without it the policy runs headless; Isaac Lab's own viewport cannot
  draw Newton height fields, so it is never opened.
- `--steps` sets how many control steps to play: 2000 by default, 0 to run until the app is closed.
- `--num-envs` sets the number of environments, rounded up to a multiple of the tiles.
- `--debug-vis` draws the reference pose markers.

## Code layout

```text
configs/train.yaml                  training configuration
scripts/train.py                    training entry point
scripts/play.py                     plays a trained policy, optionally in the Newton viewer
mimic_t_gen/
  motion/                           motion archive format; raw-to-archive conversion by forward kinematics
  terrain/                          height grid, tile planning and layout, geometric ceiling,
                                    per-cell contact evidence, height writes into the simulator
  sculptor/                         objective, terrain sculptor (actor-critic over dense height edits), guard
  runner/                           terrain cycle (windows, phase groups, consolidation) and PPO runner hooks
  runtime/                          Newton height-field registration, solver contact readout, solver state,
                                    terrain and robot meshes for the Newton viewer
  tasks/mimic/                      G1 imitation environment on sculpted terrain, built on BeyondMimic
third_party/whole_body_tracking/    trimmed BeyondMimic
```

## Acknowledgements

This code builds on [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton),
[MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

## License

`third_party/whole_body_tracking` is distributed under the MIT licence; see its `LICENCE` file.
