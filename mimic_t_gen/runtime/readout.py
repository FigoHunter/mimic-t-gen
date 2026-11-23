"""Names and thresholds shared by the terrain registration and the contact readouts."""

from __future__ import annotations

TILE_LABEL_PREFIX = "terrain_tile"
"""Label prefix of the heightfield shapes :mod:`.newton_hfield` registers."""

TERRAIN_SHAPE_EXPR = f"{TILE_LABEL_PREFIX}.*"
"""Matches the tiles' shape labels. Terrain has no rigid body, so a contact filter has to
select it at the shape level."""

LEFT_FOOT = "left_ankle_roll_link"
RIGHT_FOOT = "right_ankle_roll_link"
"""The two bodies expected to carry the robot's weight."""

CONTACT_FORCE_THRESHOLD_N = 1.0
"""Force above which a body counts as touching the terrain: contact rather than numerical
residue."""
