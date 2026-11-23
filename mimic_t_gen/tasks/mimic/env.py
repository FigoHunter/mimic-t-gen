"""The mimic task's environment class."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv


class MimicEnv(ManagerBasedRLEnv):
    """Isaac Lab's ``ManagerBasedRLEnv``, registered under the task's own entry point."""
