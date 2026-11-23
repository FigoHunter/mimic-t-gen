"""The part of the solver state a reset does not reach.

A reset writes ``qpos`` and ``qvel``, and the control rewrites ``ctrl`` and the applied
forces every step, but MuJoCo-Warp seeds every solve from ``qacc_warmstart`` and writes
the result back into it. A single non-finite acceleration would therefore survive the
reset meant to clear it and keep its world broken for the rest of the run.

Must be imported after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

import warp as wp

from isaaclab_newton.physics import NewtonManager


def clear_warmstart(env_ids) -> None:
    """Drop the solver's cached acceleration for the given environments (Newton worlds)."""
    solver = NewtonManager._solver
    data = getattr(solver, "mjw_data", None) if solver is not None else None
    warmstart = getattr(data, "qacc_warmstart", None) if data is not None else None
    if warmstart is None:
        return
    wp.to_torch(warmstart)[env_ids] = 0.0
