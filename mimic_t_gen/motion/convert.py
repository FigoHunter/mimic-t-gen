"""A raw G1 motion becomes an archive through the robot's own forward kinematics.

The raw form is ``(T, 36)`` per frame: root position, root quaternion ``xyzw``, then the
29 joint angles in the order the G1's URDF declares them. The archive form is what
:mod:`.archive` loads: every body's world pose and velocity in the articulation's body
and joint order, quaternions ``wxyz``. Nothing here needs the simulator, so a run
converts its motion on the way in, into its own directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
"""Joint order of a raw ``(T, 36)`` file: the URDF's, limb by limb."""

ARCHIVE_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
"""Joint order of the articulation, breadth-first over the tree."""

ARCHIVE_BODY_NAMES: tuple[str, ...] = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
)

ROOT_BODY = "pelvis"


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin_rot: np.ndarray
    origin_pos: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True)
class Robot:
    """The kinematic tree, read once from the URDF."""

    joints: tuple[_Joint, ...]
    """Revolute joints in tree order, parents before children."""
    com_local: dict[str, np.ndarray]
    """Each articulation body's centre of mass in its own frame, fixed children merged in."""
    urdf: Path

    @classmethod
    def from_urdf(cls, path: str | Path) -> Robot:
        path = Path(path)
        root = ET.parse(path).getroot()
        inertial: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
        for link in root.findall("link"):
            block = link.find("inertial")
            if block is None:
                continue
            origin = block.find("origin")
            xyz = _vec(origin.get("xyz") if origin is not None else None)
            rpy = _vec(origin.get("rpy") if origin is not None else None)
            inertial[link.get("name")] = (float(block.find("mass").get("value")), xyz, rpy)

        joints: dict[str, _Joint] = {}
        by_parent: dict[str, list[_Joint]] = {}
        for element in root.findall("joint"):
            origin = element.find("origin")
            axis = element.find("axis")
            joint = _Joint(
                name=element.get("name"),
                kind=element.get("type"),
                parent=element.find("parent").get("link"),
                child=element.find("child").get("link"),
                origin_rot=_rot_rpy(_vec(origin.get("rpy") if origin is not None else None)),
                origin_pos=_vec(origin.get("xyz") if origin is not None else None),
                axis=_vec(axis.get("xyz") if axis is not None else "1 0 0"),
            )
            joints[joint.name] = joint
            by_parent.setdefault(joint.parent, []).append(joint)

        # Walk the tree from the root so that a parent's pose exists before its child's.
        ordered: list[_Joint] = []
        frontier = [ROOT_BODY]
        while frontier:
            link = frontier.pop(0)
            for joint in by_parent.get(link, []):
                if joint.kind == "revolute":
                    ordered.append(joint)
                frontier.append(joint.child)

        # The simulator merges a fixed child into its parent, so its mass moves the
        # parent's centre of mass.
        def merged_com(link: str) -> tuple[float, np.ndarray]:
            mass, xyz, _ = inertial.get(link, (0.0, np.zeros(3), np.zeros(3)))
            total, moment = mass, mass * xyz
            for joint in by_parent.get(link, []):
                if joint.kind != "fixed":
                    continue
                child_mass, child_com = merged_com(joint.child)
                total += child_mass
                moment = moment + child_mass * (joint.origin_pos + joint.origin_rot @ child_com)
            return total, (moment / total if total > 0.0 else np.zeros(3))

        com_local = {body: merged_com(body)[1] for body in ARCHIVE_BODY_NAMES}
        names = {joint.name for joint in ordered}
        missing = set(RAW_JOINT_NAMES) - names
        if missing:
            raise ValueError(f"{path} lacks revolute joints {sorted(missing)}")
        return cls(joints=tuple(ordered), com_local=com_local, urdf=path)


def _vec(text: str | None) -> np.ndarray:
    return np.zeros(3) if not text else np.array([float(v) for v in text.split()], dtype=np.float64)


def _rot_rpy(rpy: np.ndarray) -> np.ndarray:
    """URDF roll-pitch-yaw about fixed axes: ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _rot_axis(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues, vectorised over frames: ``(T,)`` angles to ``(T, 3, 3)``."""
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    return c * np.eye(3) + s * kx + (1.0 - c) * np.outer(k, k)


def _rot_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)


def _quat_wxyz_from_rot(rot: np.ndarray) -> np.ndarray:
    """``(T, 3, 3)`` to ``(T, 4)`` wxyz, picking the numerically largest component first."""
    m = rot
    t = np.trace(m, axis1=-2, axis2=-1)
    q = np.empty((m.shape[0], 4))
    choice = np.argmax(np.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1), axis=-1)
    for which in range(4):
        idx = choice == which
        if not idx.any():
            continue
        r = m[idx]
        if which == 0:
            s = np.sqrt(t[idx] + 1.0) * 2.0
            q[idx] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s,
                               (r[:, 1, 0] - r[:, 0, 1]) / s], -1)
        elif which == 1:
            s = np.sqrt(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2.0
            q[idx] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                               (r[:, 0, 2] + r[:, 2, 0]) / s], -1)
        elif which == 2:
            s = np.sqrt(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2.0
            q[idx] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s,
                               (r[:, 1, 2] + r[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2.0
            q[idx] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                               (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], -1)
    # One hemisphere along time, so a difference between neighbours is a rotation.
    flip = np.cumsum(np.concatenate([[0.0], (np.sum(q[1:] * q[:-1], axis=-1) < 0.0)])) % 2 == 1
    q[flip] *= -1.0
    return q


def _angular_velocity(rot: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity by central differences of the rotation, ``(T, 3)``."""
    T = rot.shape[0]
    if T < 2:
        return np.zeros((T, 3))
    later = np.concatenate([rot[1:], rot[-1:]])
    earlier = np.concatenate([rot[:1], rot[:-1]])
    span = np.full(T, 2.0 * dt)
    span[0] = span[-1] = dt
    delta = np.einsum("tij,tkj->tik", later, earlier)  # R_later @ R_earlier^T
    vec = np.stack([delta[:, 2, 1] - delta[:, 1, 2], delta[:, 0, 2] - delta[:, 2, 0], delta[:, 1, 0] - delta[:, 0, 1]], -1)
    cos = np.clip((np.trace(delta, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    angle = np.arccos(cos)
    sin = np.sin(angle)
    scale = np.where(sin > 1e-8, angle / np.where(sin > 1e-8, 2.0 * sin, 1.0), 0.5)
    return vec * scale[:, None] / span[:, None]


def forward_kinematics(raw: np.ndarray, fps: float, robot: Robot) -> dict[str, np.ndarray]:
    """Archive arrays from raw frames. Positions are link origins; velocities are of the
    merged centre of mass, as the simulator reports them."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 + len(RAW_JOINT_NAMES):
        raise ValueError(f"raw motion must be (T, {7 + len(RAW_JOINT_NAMES)}), got {raw.shape}")
    T = raw.shape[0]
    dt = 1.0 / float(fps)
    angles = {name: raw[:, 7 + i] for i, name in enumerate(RAW_JOINT_NAMES)}

    rot = {ROOT_BODY: _rot_from_quat_xyzw(raw[:, 3:7])}
    pos = {ROOT_BODY: raw[:, 0:3].copy()}
    for joint in robot.joints:
        parent_rot, parent_pos = rot[joint.parent], pos[joint.parent]
        hinge = np.einsum("ij,tjk->tik", joint.origin_rot, _rot_axis(joint.axis, angles[joint.name]))
        rot[joint.child] = np.einsum("tij,tjk->tik", parent_rot, hinge)
        pos[joint.child] = parent_pos + np.einsum("tij,j->ti", parent_rot, joint.origin_pos)

    body_rot = np.stack([rot[b] for b in ARCHIVE_BODY_NAMES], axis=1)  # (T, B, 3, 3)
    body_pos = np.stack([pos[b] for b in ARCHIVE_BODY_NAMES], axis=1)
    com = body_pos + np.einsum("tbij,bj->tbi", body_rot, np.stack([robot.com_local[b] for b in ARCHIVE_BODY_NAMES]))
    joint_pos = np.stack([angles[name] for name in ARCHIVE_JOINT_NAMES], axis=1)
    return {
        "fps": np.array(float(fps)),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": np.gradient(joint_pos, dt, axis=0).astype(np.float32) if T > 1 else np.zeros_like(joint_pos, dtype=np.float32),
        "body_pos_w": body_pos.astype(np.float32),
        "body_quat_w": np.stack([_quat_wxyz_from_rot(body_rot[:, b]) for b in range(len(ARCHIVE_BODY_NAMES))], axis=1).astype(np.float32),
        "body_lin_vel_w": (np.gradient(com, dt, axis=0) if T > 1 else np.zeros_like(com)).astype(np.float32),
        "body_ang_vel_w": np.stack([_angular_velocity(body_rot[:, b], dt) for b in range(len(ARCHIVE_BODY_NAMES))], axis=1).astype(np.float32),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(raw_path: str | Path, fps: float, output: str | Path, *, urdf: str | Path | None = None) -> Path:
    """Write the archive and its sidecar at ``output``; return the archive path."""
    raw_path = Path(raw_path)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if urdf is None:
        from ..terrain.ceiling import default_collision_urdf

        urdf = default_collision_urdf()
    robot = Robot.from_urdf(urdf)
    raw = np.load(raw_path)
    arrays = forward_kinematics(raw, fps, robot)

    tmp = output.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(output)
    sidecar = {
        "schema": "motion-archive/1",
        "source": str(raw_path),
        "source_sha256": _sha256(raw_path),
        "source_quaternion_order": "xyzw",
        "raw_joint_names": list(RAW_JOINT_NAMES),
        "archive_quaternion_order": "wxyz",
        "archive_body_velocity_semantics": "center-of-mass velocity in world frame",
        "body_names": list(ARCHIVE_BODY_NAMES),
        "joint_names": list(ARCHIVE_JOINT_NAMES),
        "root_body_name": ROOT_BODY,
        "input_fps": float(fps),
        "output_fps": float(fps),
        "input_frame_count": int(raw.shape[0]),
        "output_frame_count": int(raw.shape[0]),
        "robot_urdf_path": str(Path(urdf)),
        "robot_urdf_sha256": _sha256(Path(urdf)),
        "fk_backend": "mimic_t_gen.motion.convert (numpy, URDF, fixed links merged for the centre of mass)",
        "processed_motion_sha256": _sha256(output),
    }
    json_tmp = output.with_suffix(".json.tmp")
    json_tmp.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    json_tmp.replace(output.with_suffix(".json"))
    return output


def archive_for(motion: str | Path, fps: float, run_dir: str | Path) -> Path:
    """The run's own copy of its motion, under ``<run_dir>/motion/``.

    A raw ``.npy`` is converted there; an archive is copied there with its sidecar.
    """
    motion = Path(motion)
    target_dir = Path(run_dir) / "motion"
    target_dir.mkdir(parents=True, exist_ok=True)
    if motion.suffix == ".npy":
        return convert(motion, fps, target_dir / motion.with_suffix(".npz").name)
    target = target_dir / motion.name
    shutil.copy2(motion, target)
    sidecar = motion.with_suffix(".json")
    if sidecar.is_file():
        shutil.copy2(sidecar, target.with_suffix(".json"))
    return target
