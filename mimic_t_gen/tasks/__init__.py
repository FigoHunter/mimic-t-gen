"""Gym task registrations.

Must be imported after ``AppLauncher`` has started the app: the task modules reach
into Isaac Lab's simulation and sensor configuration.
"""

from __future__ import annotations

from . import mimic  # noqa: F401
