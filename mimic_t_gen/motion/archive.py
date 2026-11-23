"""Reference motion archive: the ``.npz`` contract and its validation.

An archive stores a whole-body reference motion sampled at a fixed rate: per-body
world poses and velocities, and the joint coordinates that produced them. A sidecar
``.json`` beside it names the body and joint axes.

Quaternions are stored ``wxyz``; Isaac Lab 3 is natively ``xyzw``, so they are
converted once, here, at load time.
"""

from __future__ import annotations

import json
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARCHIVE_KEYS: tuple[str, ...] = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)
"""Keys every archive must contain. Extra keys are ignored."""

_ARCHIVE_QUATERNION_ORDER = "wxyz"

_WXYZ_TO_XYZW = (1, 2, 3, 0)


@dataclass(frozen=True)
class MotionArchive:
    """A validated reference motion with ``xyzw`` quaternions.

    Tensors share axis 0 (frame). ``body_*`` tensors share axis 1 (body), ordered as
    ``body_names``; ``joint_*`` likewise for ``joint_names``.
    """

    path: Path
    fps: float
    joint_pos: torch.Tensor
    """Shape ``(T, J)``."""
    joint_vel: torch.Tensor
    """Shape ``(T, J)``."""
    body_pos_w: torch.Tensor
    """Shape ``(T, B, 3)``, world frame."""
    body_quat_w: torch.Tensor
    """Shape ``(T, B, 4)``, world frame, ``xyzw``."""
    body_lin_vel_w: torch.Tensor
    """Shape ``(T, B, 3)``, world frame."""
    body_ang_vel_w: torch.Tensor
    """Shape ``(T, B, 3)``, world frame."""
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    metadata: dict[str, Any]
    """Sidecar contents, empty when there is no sidecar."""


def load_archive(path: str | Path, *, device: str | torch.device = "cpu", require_metadata: bool = False) -> MotionArchive:
    """Load and validate a motion archive.

    Args:
        path: the ``.npz`` archive. A sidecar ``.json`` next to it, if present, supplies
            the archive's axis names and quaternion order.
        device: device for the returned tensors.
        require_metadata: fail when the sidecar is absent.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"motion archive does not exist: {path}")
    metadata = _load_sidecar(path, require_metadata=require_metadata)

    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in ARCHIVE_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"motion archive {path} is missing required keys: {missing}")
        raw = {key: np.asarray(data[key]) for key in ARCHIVE_KEYS}

    fps = _resolve_fps(raw.pop("fps"), path)
    arrays = _validate_shapes(raw, path)
    body_names = _names_from_metadata(metadata, "body_names", arrays["body_pos_w"].shape[1])
    joint_names = _names_from_metadata(metadata, "joint_names", arrays["joint_pos"].shape[1])

    tensors = {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in arrays.items()}
    tensors["body_quat_w"] = tensors["body_quat_w"][..., _WXYZ_TO_XYZW].contiguous()
    _check_unit_quaternions(tensors["body_quat_w"], path)
    return MotionArchive(
        path=path, fps=fps, body_names=body_names, joint_names=joint_names, metadata=metadata, **tensors
    )


def _load_sidecar(path: Path, *, require_metadata: bool) -> dict[str, Any]:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        if require_metadata:
            raise FileNotFoundError(f"motion axis metadata does not exist: {sidecar}")
        return {}
    try:
        metadata = json.loads(sidecar.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid motion axis metadata: {sidecar}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"motion axis metadata root must be an object: {sidecar}")
    order = metadata.get("archive_quaternion_order")
    if order != _ARCHIVE_QUATERNION_ORDER:
        raise ValueError(
            f"motion archive quaternion order must be {_ARCHIVE_QUATERNION_ORDER!r}, sidecar declares {order!r}"
        )
    return metadata


def _resolve_fps(value: np.ndarray, path: Path) -> float:
    flat = np.asarray(value).reshape(-1)
    if flat.size != 1:
        raise ValueError(f"motion archive {path} has fps of size {flat.size}, expected exactly one value")
    fps = float(flat[0])
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"motion archive {path} has non-positive or non-finite fps: {fps}")
    return fps


_EXPECTED_NDIM = {
    "joint_pos": 2,
    "joint_vel": 2,
    "body_pos_w": 3,
    "body_quat_w": 3,
    "body_lin_vel_w": 3,
    "body_ang_vel_w": 3,
}

_EXPECTED_TRAILING = {
    "body_pos_w": 3,
    "body_quat_w": 4,
    "body_lin_vel_w": 3,
    "body_ang_vel_w": 3,
}


def _validate_shapes(arrays: dict[str, np.ndarray], path: Path) -> dict[str, np.ndarray]:
    for key, array in arrays.items():
        if array.ndim != _EXPECTED_NDIM[key]:
            raise ValueError(
                f"motion archive {path} key {key!r} has {array.ndim} dimensions, expected {_EXPECTED_NDIM[key]}"
            )
        expected_trailing = _EXPECTED_TRAILING.get(key)
        if expected_trailing is not None and array.shape[-1] != expected_trailing:
            raise ValueError(
                f"motion archive {path} key {key!r} has trailing dimension {array.shape[-1]}, "
                f"expected {expected_trailing}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"motion archive {path} key {key!r} contains non-finite values")

    frames = {key: array.shape[0] for key, array in arrays.items()}
    if len(set(frames.values())) != 1:
        raise ValueError(f"motion archive {path} keys disagree on frame count: {frames}")
    if next(iter(frames.values())) == 0:
        raise ValueError(f"motion archive {path} is empty")

    bodies = {key: arrays[key].shape[1] for key in _EXPECTED_TRAILING}
    if len(set(bodies.values())) != 1:
        raise ValueError(f"motion archive {path} body arrays disagree on body count: {bodies}")

    if arrays["joint_pos"].shape[1] != arrays["joint_vel"].shape[1]:
        raise ValueError(
            f"motion archive {path} joint_pos has {arrays['joint_pos'].shape[1]} joints but "
            f"joint_vel has {arrays['joint_vel'].shape[1]}"
        )
    return arrays


def _check_unit_quaternions(quat: torch.Tensor, path: Path, *, tol: float = 1e-3) -> None:
    norm = torch.linalg.norm(quat, dim=-1)
    worst = float((norm - 1.0).abs().max())
    if worst > tol:
        raise ValueError(f"motion archive {path} has non-unit body quaternions (worst |1-|q|| = {worst:.3e})")


def _names_from_metadata(metadata: dict[str, Any], key: str, expected_count: int) -> tuple[str, ...]:
    names = metadata.get(key)
    if names is None:
        return ()
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"motion metadata {key} must be a list of non-empty strings")
    if len(names) != expected_count:
        raise ValueError(f"motion metadata {key} has {len(names)} entries but the archive has {expected_count}")
    return tuple(names)
