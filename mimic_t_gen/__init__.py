"""Mimic-T-Gen: co-optimization of terrain and a motion-imitation policy.

Nothing is imported at package scope. The terrain geometry, the sculptor and its
objective need only PyTorch; ``runtime``, ``tasks`` and ``terrain.hfield`` reach into
Isaac Lab and Newton and must be imported after ``AppLauncher`` has started the app.
"""
