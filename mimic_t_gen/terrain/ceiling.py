"""The geometric ceiling: the highest terrain that is never inside the robot.

At every cell, take the lowest point of every posed collision primitive that projects
onto it over every frame of the reference motion. Terrain at or below that height cannot
intersect the robot at any frame, and terrain above it does at some frame. Cells the
robot never passes over keep the recorded floor, except within ``widen_m`` of a planted
foot, which take that footprint's height. A running median clamped beneath the result
removes the narrow notches left by grazing toes without rounding step edges.

Coverage is by projected axis-aligned box rather than by ray, because the G1's thin sole
cylinders would fall between samples, and the value written is the primitive's lowest
point anywhere in the cell, because the heightfield interpolates across the cell with
flat triangles.

No simulator is needed: this runs from an archive and a URDF alone.
"""

from __future__ import annotations

import importlib.util
import math
import numpy as np
import torch
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .grid import HeightGrid

_SUPPORTED_SHAPES = ("sphere", "cylinder")

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
"""Bodies whose planted footprints are widened."""

HFIELD_MAX_CONTACTS = 50
"""``mujoco.mjMAXCONPAIR``, the contacts one geom may make with one heightfield.

A compile-time constant of MuJoCo. MuJoCo-Warp drops the triangles past it without an
error, so a geom covering this many triangles would lose contacts silently.
"""


@dataclass(frozen=True)
class CollisionPrimitive:
    """One collision shape in the frame of the body that carries it."""

    body_name: str
    kind: str
    local_center_m: tuple[float, float, float]
    local_axis: tuple[float, float, float]
    """The cylinder's axis, rotated out of URDF ``rpy``. Unused for a sphere."""
    radius_m: float
    half_height_m: float


def _parse_vector(raw: str | None, *, default: str, field: str) -> np.ndarray:
    text = default if raw is None else raw
    try:
        value = np.asarray([float(part) for part in text.split()], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"invalid URDF {field}: {text!r}") from exc
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"URDF {field} must be three finite values, got {text!r}")
    return value


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw, ``Rz @ Ry @ Rx``."""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=np.float64,
    )


def load_urdf_collision_primitives(path: str | Path) -> tuple[CollisionPrimitive, ...]:
    """Every collision shape in a robot URDF.

    Meshes, boxes and anything else fail rather than being skipped: an ignored shape
    would produce a ceiling the robot walks into.
    """
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"collision URDF does not exist: {source}")
    root = ET.parse(source).getroot()
    if root.tag != "robot":
        raise ValueError(f"URDF root must be <robot>, got <{root.tag}>: {source}")

    primitives: list[CollisionPrimitive] = []
    for link in root.findall("link"):
        body_name = link.get("name", "")
        if not body_name:
            raise ValueError(f"URDF link without a name in {source}")
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            center = _parse_vector(
                None if origin is None else origin.get("xyz"),
                default="0 0 0",
                field=f"{body_name} collision xyz",
            )
            rpy = _parse_vector(
                None if origin is None else origin.get("rpy"),
                default="0 0 0",
                field=f"{body_name} collision rpy",
            )
            geometry = collision.find("geometry")
            shapes = [] if geometry is None else list(geometry)
            if len(shapes) != 1:
                raise ValueError(f"URDF collision on {body_name} must hold exactly one shape")
            shape = shapes[0]
            if shape.tag == "sphere":
                radius, half_height = float(shape.attrib["radius"]), 0.0
            elif shape.tag == "cylinder":
                radius = float(shape.attrib["radius"])
                half_height = 0.5 * float(shape.attrib["length"])
            else:
                raise ValueError(
                    f"unsupported URDF collision geometry {shape.tag!r} on {body_name}; "
                    f"supported: {', '.join(_SUPPORTED_SHAPES)}"
                )
            axis = _rpy_matrix(rpy) @ np.asarray((0.0, 0.0, 1.0))
            primitives.append(
                CollisionPrimitive(
                    body_name=body_name,
                    kind=shape.tag,
                    local_center_m=tuple(center),
                    local_axis=tuple(axis),
                    radius_m=radius,
                    half_height_m=half_height,
                )
            )
    if not primitives:
        raise ValueError(f"URDF declares no collision shapes: {source}")
    return tuple(primitives)


def _quat_rotate_xyzw(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    axis, angle = quat[..., :3], quat[..., 3:4]
    return vector + 2.0 * np.cross(axis, np.cross(axis, vector) + angle * vector)


def _posed(
    primitive: CollisionPrimitive,
    positions: np.ndarray,
    quaternions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """World centres and axis-aligned half extents of one primitive over every frame.

    For a cylinder with unit axis ``a`` the support along ``e`` is
    ``half_height*|a.e| + radius*sqrt(1 - (a.e)^2)``.
    """
    center = positions + _quat_rotate_xyzw(
        quaternions, np.asarray(primitive.local_center_m, dtype=np.float64)
    )
    if primitive.kind == "sphere":
        return center, np.full_like(center, primitive.radius_m)
    axis = _quat_rotate_xyzw(quaternions, np.asarray(primitive.local_axis, dtype=np.float64))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    projected = np.clip(np.abs(axis), 0.0, 1.0)
    extent = primitive.half_height_m * projected + primitive.radius_m * np.sqrt(
        np.maximum(0.0, 1.0 - projected**2)
    )
    return center, extent


def _seated(heights_m: np.ndarray, grid: HeightGrid, window_m: float) -> np.ndarray:
    """The running median over ``window_m``, clamped beneath the input.

    A median keeps a platform narrower than the window at its own height where an
    average would pull it towards the ground around it.
    """
    span = max(1, int(round(window_m / min(grid.dx, grid.dy))))
    span += 1 - span % 2  # odd, so the window has a middle
    if span == 1:
        return heights_m

    edge = span // 2
    field = torch.from_numpy(heights_m)[None, None]
    padded = torch.nn.functional.pad(field, (edge, edge, edge, edge), mode="replicate")
    windows = padded.unfold(2, span, 1).unfold(3, span, 1).reshape(*heights_m.shape, span * span)
    return np.minimum(windows.median(dim=-1).values.numpy(), heights_m)


def underbody_ceiling(
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    body_names: Sequence[str],
    primitives: Sequence[CollisionPrimitive],
    grid: HeightGrid,
    *,
    clearance_m: float = 0.0,
    floor_m: float = 0.0,
    seat_m: float = 0.56,
    fps: float = 0.0,
    widen_m: float = 0.08,
    feet: Sequence[str] = FEET,
    stance_speed: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Terrain heights that the reference motion never intersects.

    Args:
        body_pos_w: ``(frames, bodies, 3)`` reference body positions.
        body_quat_w: ``(frames, bodies, 4)`` reference body orientations, ``xyzw``.
        body_names: one name per body, in the same order as the two above.
        primitives: collision shapes, named by the body that carries them.
        grid: the tile the heights are sampled on.
        clearance_m: how far below the ceiling to sit.
        floor_m: what cells the robot never passes over keep. Covered cells are not held
            up to it: a motion can dip below its own floor.
        seat_m: window of the running median; zero leaves the raw per-cell bound.
        fps: frame rate of the motion, to tell a planted foot from a swinging one.
        widen_m: how far a planted footprint grows into cells nothing passed over.
        feet: bodies whose footprints are widened.
        stance_speed: metres per second under which a foot counts as planted.

    Returns:
        ``(nrow, ncol)`` heights in metres, and a receipt.
    """
    positions = np.asarray(body_pos_w.detach().cpu(), dtype=np.float64)
    quaternions = np.asarray(body_quat_w.detach().cpu(), dtype=np.float64)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"body_pos_w must be (frames, bodies, 3), got {positions.shape}")
    if quaternions.shape != (*positions.shape[:-1], 4):
        raise ValueError("body_quat_w must be (frames, bodies, 4) matching body_pos_w")
    if len(body_names) != positions.shape[1]:
        raise ValueError(
            f"got {len(body_names)} body names for {positions.shape[1]} motion bodies; "
            "the ceiling has to know which body each collision shape rides on"
        )
    if clearance_m < 0.0:
        raise ValueError(f"clearance must be non-negative, got {clearance_m}")

    index_by_name = {name: index for index, name in enumerate(body_names)}
    missing = sorted({p.body_name for p in primitives} - set(index_by_name))
    if missing:
        raise ValueError(f"collision bodies absent from the motion: {', '.join(missing)}")

    planted: dict[int, np.ndarray] = {}
    if widen_m > 0.0:
        if fps <= 0.0:
            raise ValueError("widening footprints needs the motion's fps to tell a planted foot from a swinging one")
        missing = sorted(set(feet) - set(index_by_name))
        if missing:
            raise ValueError(f"feet absent from the motion: {', '.join(missing)}")
        for name in feet:
            body = index_by_name[name]
            speed = np.linalg.norm(np.diff(positions[:, body], axis=0), axis=-1) * fps
            planted[body] = np.concatenate((speed[:1], speed)) < stance_speed

    ceiling = np.full(grid.shape, np.inf, dtype=np.float64)
    footprint = np.full(grid.shape, np.inf, dtype=np.float64)
    dx, dy, x_min, y_min = grid.dx, grid.dy, grid.x_min, grid.y_min
    last_col, last_row = grid.ncol - 2, grid.nrow - 2
    lowest = math.inf
    highest = -math.inf
    contacts = 0

    for primitive in primitives:
        body = index_by_name[primitive.body_name]
        center, extent = _posed(primitive, positions[:, body], quaternions[:, body])
        support = center[:, 2] - extent[:, 2]
        lowest = min(lowest, float(support.min()))
        highest = max(highest, float(support.max()))
        height = support - clearance_m
        still = planted.get(body)
        # Two triangles for every cell the geom's widest pose covers.
        contacts = max(
            contacts,
            2
            * (int(np.ceil(2.0 * extent[:, 0].max() / dx)) + 1)
            * (int(np.ceil(2.0 * extent[:, 1].max() / dy)) + 1),
        )

        first_col = np.clip(np.floor((center[:, 0] - extent[:, 0] - x_min) / dx), 0, last_col).astype(np.int64)
        stop_col = np.clip(np.floor((center[:, 0] + extent[:, 0] - x_min) / dx), 0, last_col).astype(np.int64) + 2
        first_row = np.clip(np.floor((center[:, 1] - extent[:, 1] - y_min) / dy), 0, last_row).astype(np.int64)
        stop_row = np.clip(np.floor((center[:, 1] + extent[:, 1] - y_min) / dy), 0, last_row).astype(np.int64) + 2

        for frame in range(positions.shape[0]):
            rows, cols = slice(first_row[frame], stop_row[frame]), slice(first_col[frame], stop_col[frame])
            np.minimum(ceiling[rows, cols], height[frame], out=ceiling[rows, cols])
            if still is not None and still[frame]:
                np.minimum(footprint[rows, cols], height[frame], out=footprint[rows, cols])

    covered = np.isfinite(ceiling)
    if not covered.any():
        raise ValueError("the reference motion does not project onto this tile at all")
    if contacts >= HFIELD_MAX_CONTACTS:
        raise ValueError(
            f"a collision geom covers {contacts} heightfield triangles at {dx:.3f} m spacing, "
            f"and MuJoCo drops contacts from {HFIELD_MAX_CONTACTS} silently; coarsen the tile"
        )
    heights = np.where(covered, ceiling, floor_m)
    widened = 0
    cells = int(round(widen_m / min(dx, dy))) if widen_m > 0.0 else 0
    if cells > 0 and np.isfinite(footprint).any():
        source = torch.from_numpy(np.where(np.isfinite(footprint), footprint, -np.inf))[None, None]
        grown = torch.nn.functional.max_pool2d(source, 2 * cells + 1, stride=1, padding=cells)[0, 0].numpy()
        raised = ~covered & (grown > heights)
        heights = np.where(raised, grown, heights)
        widened = int(raised.sum())
    heights = _seated(heights, grid, seat_m)
    receipt = {
        "primitives": len(primitives),
        "frames": int(positions.shape[0]),
        "clearance_m": float(clearance_m),
        "seat_m": float(seat_m),
        "widen_m": float(widen_m),
        "footprint_cells": int(np.isfinite(footprint).sum()),
        "widened_cells": widened,
        "covered_fraction": float(covered.mean()),
        "contact_triangles": contacts,
        "support_min_m": lowest,
        "support_max_m": highest,
        "min_m": float(heights.min()),
        "max_m": float(heights.max()),
        "mean_m": float(heights.mean()),
    }
    return torch.from_numpy(heights).to(torch.float32), receipt


_G1_URDF = Path("assets") / "unitree_description" / "urdf" / "g1" / "main.urdf"


def default_collision_urdf() -> Path:
    """The G1's URDF, wherever the tracking package was installed."""
    # Found without importing the package: its import needs the running app.
    spec = importlib.util.find_spec("whole_body_tracking")
    roots = [Path(entry) for entry in spec.submodule_search_locations or []] if spec is not None else []
    for root in roots:
        for candidate in (root / _G1_URDF, *root.glob(f"**/{_G1_URDF}")):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"no {_G1_URDF} under any of {roots}")


def ceiling_for_tile(
    plan,
    archive,
    *,
    urdf: str | Path | None = None,
    clearance_m: float = 0.0,
    seat_m: float = 0.56,
    widen_m: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One tile's starting heights ``h_0``, from the motion and the robot's collision URDF.

    Args:
        plan: the tile, which supplies the sample grid and the recorded floor.
        archive: the reference motion. Its sidecar must name its body axis: the archive's
            body order is not the articulation's, and a wrong order still produces a
            plausible-looking ceiling.
        urdf: collision URDF; the G1's when omitted.
        clearance_m: how far below the ceiling to sit.
        seat_m: window of the running median. See :func:`_seated`.
        widen_m: how far planted footprints grow into untouched cells.
    """
    names = tuple(archive.body_names)
    if not names:
        raise ValueError(
            f"{archive.path} declares no body names; the ceiling cannot know which body each "
            "collision shape rides on"
        )
    primitives = load_urdf_collision_primitives(default_collision_urdf() if urdf is None else urdf)
    return underbody_ceiling(
        archive.body_pos_w,
        archive.body_quat_w,
        names,
        primitives,
        plan.grid,
        clearance_m=clearance_m,
        floor_m=plan.ground_m,
        seat_m=seat_m,
        fps=float(archive.fps),
        widen_m=widen_m,
    )
