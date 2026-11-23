# whole_body_tracking (trimmed BeyondMimic)

This is a trimmed copy of BeyondMimic (https://github.com/HybridRobotics/whole_body_tracking), distributed under the MIT licence (see `LICENCE`).

Kept: the G1 motion-tracking task modules used by `mimic_t_gen` (tracking environment config, MDP terms, G1 flat-terrain config with its PPO config and gym registration) and the Unitree G1 description they load (`main.urdf` and the meshes it references).

The code is adapted to Isaac Lab 3.0 (v3.0.0-beta2) / Isaac Sim 6. Unrelated parts (other robots and descriptions, other tasks, scripts and training utilities) were removed; the kept files are otherwise unchanged.

Install into an environment that already has Isaac Lab: `pip install -e .` from this directory.
