"""The one place terrain may change during training.

Terrain edits have to happen where no half-finished learning state depends on the old
terrain. In ``OnPolicyRunner.learn`` that is the return from ``alg.update()``: the rollout
is complete, its returns and advantages are computed, the policy has been updated, the
next rollout has not started, and execution is outside ``inference_mode``. Wrapping that
call reaches the point without copying the upstream loop.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
from rsl_rl.runners import OnPolicyRunner

IterationHook = Callable[[int], dict[str, float] | None]
"""Called with the index of the iteration that just finished. Metrics it returns are
written to the run's log under the names it gives them, e.g. ``"Terrain/dropped_episodes"``."""

TerrainSnapshot = Callable[[], dict[str, object]]
"""Returns the surface each tile would be handed if the run stopped now, keyed by tile
index as a string."""

DEAD_ITERATIONS = 5
"""Updates in a row with every optimizer step skipped after which the run stops: one
poisoned rollout is survivable, a corruption that survives every mini-batch is not."""

BOUNDED_ITERATIONS = 20
"""Updates in a row in which every step needed an observation and a reward bounded after
which the run stops: the environment is broken and the bound is all that hides it."""


class HookedOnPolicyRunner(OnPolicyRunner):
    """``OnPolicyRunner`` with a callback at the end of each iteration, the terrain saved in
    every checkpoint, and optimizer steps skipped on non-finite gradients."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        super().__init__(env, train_cfg, log_dir, device)
        self.iteration_hook: IterationHook | None = None
        self.terrain_snapshot: TerrainSnapshot | None = None
        self.hook_metrics: dict[str, float] = {}
        self._hook_iteration: int | None = None
        self._inner_update = self.alg.update
        self.alg.update = self._update_then_hook
        self._inner_step = self.alg.optimizer.step
        self.alg.optimizer.step = self._step_if_finite
        self._skipped_steps = 0
        self._reported_nonfinite = False
        self._took_a_step = False
        self._dead_iterations = 0
        self._bounded_iterations = 0
        self._last_bounded = (0.0, 0.0)

    def save(self, path: str, infos=None) -> None:
        """Write the terrain into the checkpoint beside the weights.

        A policy and the ground it was trained against are one result, each chosen
        against the other; keeping them in one file means they cannot be mismatched.
        """
        super().save(path, infos)
        if self.terrain_snapshot is None:
            return
        saved = torch.load(path, weights_only=False, map_location="cpu")
        saved["terrain"] = self.terrain_snapshot()
        torch.save(saved, path)

    def _check_not_drowning(self, loss_dict: dict[str, float]) -> None:
        """Stop if the bounds are being hit on every step rather than occasionally."""
        now = (loss_dict.get("sanitized_obs", 0.0), loss_dict.get("sanitized_rewards", 0.0))
        # The counters are cumulative; what says the environment is broken is that they
        # climb by a whole rollout every iteration.
        steps = getattr(self.alg.storage, "num_transitions_per_env", 0) or 0
        climbed = min(now[0] - self._last_bounded[0], now[1] - self._last_bounded[1])
        self._last_bounded = now
        self._bounded_iterations = self._bounded_iterations + 1 if steps and climbed >= steps else 0
        if self._bounded_iterations >= BOUNDED_ITERATIONS:
            raise RuntimeError(
                f"every step of the last {self._bounded_iterations} rollouts carried an observation"
                " and a reward that had to be bounded; the environment is not producing usable data"
            )

    def _step_if_finite(self, *args, **kwargs):
        """Skip the optimizer step when a gradient is not finite.

        ``PPO.update`` clips the gradients by their global norm, and one NaN makes the
        clip coefficient NaN, which would turn every parameter -- the action noise
        included -- into NaN in a single step.
        """
        bad = [
            f"{who}.{name}"
            for who, module in (("actor", self.alg.actor), ("critic", self.alg.critic))
            for name, param in module.named_parameters()
            if param.grad is not None and not torch.isfinite(param.grad).all()
        ]
        if not bad:
            self._took_a_step = True
            return self._inner_step(*args, **kwargs)
        self._skipped_steps += 1
        if not self._reported_nonfinite:
            self._reported_nonfinite = True
            try:
                self._report_nonfinite(bad)
            except Exception as error:  # noqa: BLE001 - a diagnostic must not end the run
                print(f"[nonfinite] the report itself failed: {error!r}", flush=True)
        return None

    def _report_nonfinite(self, bad: list[str]) -> None:
        """Say, once, whether the NaN arrived in the data or was made in the loss."""

        def share(tensor) -> str:
            total = tensor.numel()
            return "clean" if total == 0 else f"{int((~torch.isfinite(tensor)).sum())}/{total}"

        lines = [
            f"[nonfinite] iteration {self.current_learning_iteration}, "
            f"{len(bad)} parameter grads: {', '.join(bad[:4])}{' ...' if len(bad) > 4 else ''}"
        ]
        storage = getattr(self.alg, "storage", None)
        if storage is not None:
            for key in storage.observations.keys():
                lines.append(f"[nonfinite]   rollout obs[{key}]: {share(storage.observations[key])}")
            for name in ("actions", "rewards", "values", "advantages", "returns"):
                buffer = getattr(storage, name, None)
                if buffer is not None:
                    lines.append(f"[nonfinite]   rollout {name}: {share(buffer)}")
        for who, module in (("actor", self.alg.actor), ("critic", self.alg.critic)):
            normalizer = getattr(module, "obs_normalizer", None)
            if normalizer is not None and hasattr(normalizer, "_std"):
                lines.append(
                    f"[nonfinite]   {who} normalizer mean {share(normalizer._mean)} std {share(normalizer._std)}"
                )
            params = torch.cat([p.detach().reshape(-1) for p in module.parameters()])
            lines.append(f"[nonfinite]   {who} params: {share(params)}")
        std = getattr(self.alg.actor, "std", None)
        if std is not None:
            lines.append(f"[nonfinite]   action std: min {float(std.min()):.4g} max {float(std.max()):.4g}")
        report = "\n".join(lines)
        print(report, flush=True)
        log_dir = getattr(self.logger, "log_dir", None)
        if log_dir is not None:
            try:
                with open(os.path.join(log_dir, "nonfinite.txt"), "w") as handle:
                    handle.write(report + "\n")
            except OSError as error:
                print(f"[nonfinite] could not write the report: {error}", flush=True)

    def _update_then_hook(self) -> dict[str, float]:
        skipped_before = self._skipped_steps
        self._took_a_step = False
        loss_dict = self._inner_update()
        skipped = self._skipped_steps - skipped_before
        loss_dict["skipped_steps"] = float(skipped)
        sanitized = getattr(self.env, "sanitized_obs", None)
        if sanitized is not None:
            loss_dict["sanitized_obs"] = float(sanitized)
        sanitized = getattr(self.env, "sanitized_rewards", None)
        if sanitized is not None:
            loss_dict["sanitized_rewards"] = float(sanitized)
        self._check_not_drowning(loss_dict)
        self._dead_iterations = self._dead_iterations + 1 if skipped and not self._took_a_step else 0
        if self._dead_iterations >= DEAD_ITERATIONS:
            raise RuntimeError(
                f"every optimizer step has been skipped for {self._dead_iterations} iterations;"
                " see nonfinite.txt in the run directory"
            )
        if self.iteration_hook is None:
            return loss_dict
        # ``current_learning_iteration`` advances only after ``update`` returns, so calls
        # are counted instead, starting from the loaded iteration of a resumed run.
        if self._hook_iteration is None:
            self._hook_iteration = self.current_learning_iteration
        else:
            self._hook_iteration += 1
        iteration = self._hook_iteration
        self.hook_metrics = dict(self.iteration_hook(iteration) or {})
        if self.logger.writer is not None:
            for name, value in self.hook_metrics.items():
                self.logger.writer.add_scalar(name, value, iteration)
        return loss_dict
