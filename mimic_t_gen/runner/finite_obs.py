"""The boundary past which a bad number stops being recoverable.

Two channels reach the learner from the environment, and each has a global reduction
downstream that turns one bad element into a dead run. An observation feeds the
empirical normalizer, whose mean and variance are shared by every environment and never
reset: one non-finite element makes every later forward pass non-finite. A reward feeds
GAE and then the batch advantage normalization, whose mean over the whole batch spreads
a single non-finite reward to every environment's advantage.

Bounding both here does not hide either failure: the counts are logged every iteration,
and the first bad reward names the term that produced it.
"""

from __future__ import annotations

import os
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

OBS_LIMIT = 1.0e4
"""Largest magnitude an observation may carry. Every term is metres, radians or their
rates, so anything near this is already a failure; the bound also keeps the normalizer's
variance from overflowing fp32."""

REWARD_LIMIT = 1.0e4
"""Largest magnitude a step reward may carry; a normal step is worth about 0.1."""


class FiniteObservations(RslRlVecEnvWrapper):
    """``RslRlVecEnvWrapper`` that cannot hand out a non-finite observation or reward."""

    def __init__(self, *args, report_dir: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._report_dir = report_dir
        # Kept on the device and read only once per iteration, so the step loop never syncs.
        self._obs_events = torch.zeros((), dtype=torch.long, device=self.device)
        self._reward_events = torch.zeros((), dtype=torch.long, device=self.device)
        self._named_a_term = False

    @property
    def sanitized_obs(self) -> int:
        """How many steps carried an observation that had to be bounded."""
        return int(self._obs_events)

    @property
    def sanitized_rewards(self) -> int:
        """How many steps carried a reward that had to be bounded."""
        return int(self._reward_events)

    def reset(self):
        obs, extras = super().reset()
        return self._bounded(obs), extras

    def get_observations(self):
        return self._bounded(super().get_observations())

    def step(self, actions: torch.Tensor):
        obs, reward, dones, extras = super().step(actions)
        return self._bounded(obs), self._finite_reward(reward), dones, extras

    def _bounded(self, obs):
        seen = None
        for group in obs.keys():
            value = obs[group]
            # One comparison catches nan, the infinities and anything past the bound.
            flag = ~(value.abs() <= OBS_LIMIT).all()
            seen = flag if seen is None else seen | flag
            obs[group] = torch.nan_to_num(value, nan=0.0, posinf=OBS_LIMIT, neginf=-OBS_LIMIT).clamp_(
                -OBS_LIMIT, OBS_LIMIT
            )
        if seen is not None:
            self._obs_events += seen.long()
        return obs

    def _finite_reward(self, reward: torch.Tensor) -> torch.Tensor:
        flag = ~(reward.abs() <= REWARD_LIMIT).all()
        self._reward_events += flag.long()
        # The only sync in here, and only until it has fired once: the per-term buffer
        # holds this step's values, and nothing later can say which term it was.
        if not self._named_a_term and bool(flag):
            self._named_a_term = True
            self._name_the_term(reward)
        return torch.nan_to_num(reward, nan=0.0, posinf=REWARD_LIMIT, neginf=-REWARD_LIMIT).clamp_(
            -REWARD_LIMIT, REWARD_LIMIT
        )

    def _name_the_term(self, reward: torch.Tensor) -> None:
        bad = (~(reward.abs() <= REWARD_LIMIT)).nonzero().flatten()
        lines = [
            f"[bad-reward] step {getattr(self.unwrapped, 'common_step_counter', -1)}: "
            f"{bad.numel()} of {reward.numel()} environments"
        ]
        manager = getattr(self.unwrapped, "reward_manager", None)
        per_term = getattr(manager, "_step_reward", None)
        if per_term is not None:
            for index, name in enumerate(manager.active_terms):
                column = per_term[:, index]
                count = int((~torch.isfinite(column)).sum())
                worst = float(column[torch.isfinite(column)].abs().max()) if count < column.numel() else float("nan")
                lines.append(f"[bad-reward]   {name:26s} {count} non-finite, finite |max| {worst:.4g}")
        lines.append(f"[bad-reward]   environments {bad[:16].tolist()}")
        report = "\n".join(lines)
        print(report, flush=True)
        if self._report_dir is not None:
            try:
                with open(os.path.join(self._report_dir, "bad_reward.txt"), "w") as handle:
                    handle.write(report + "\n")
            except OSError as error:
                print(f"[bad-reward] could not write the report: {error}", flush=True)
