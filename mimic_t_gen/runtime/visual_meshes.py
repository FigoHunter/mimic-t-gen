"""The robot's visual meshes, added to the Newton model so the Newton viewer can draw it.

The simulated model holds only collision primitives (cylinders and spheres) and the terrain
heightfields. Isaac Lab's viewport draws the robot from USD but cannot draw the Newton
heightfields; the Newton viewer draws both, from the arrays the solver integrates.

The meshes are the ones the URDF's ``<visual>`` elements name. They carry no collision and
no mass, so the physics is unchanged.

Must be imported after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import newton
import warp as wp
from isaaclab.physics import PhysicsEvent
from isaaclab_newton.physics import NewtonManager


def _resolve(urdf: Path, filename: str) -> Path:
    """A URDF mesh path; ``package://<package>/...`` is found in a directory of that name above the URDF."""
    if not filename.startswith("package://"):
        return urdf.parent / filename
    package, _, rest = filename.removeprefix("package://").partition("/")
    for parent in urdf.resolve().parents:
        if parent.name == package:
            return parent / rest
    raise FileNotFoundError(f"{urdf}: no directory {package!r} above it for {filename}")


def _link_visuals(urdf: Path) -> dict[str, tuple[Path, wp.transform]]:
    """Each link's visual mesh file and pose in the link frame, read from the URDF."""
    visuals: dict[str, tuple[Path, wp.transform]] = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        visual = link.find("visual")
        mesh = None if visual is None else visual.find("geometry/mesh")
        if mesh is None or not mesh.get("filename"):
            continue
        origin = visual.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        visuals[link.get("name")] = (
            _resolve(urdf, mesh.get("filename")),
            wp.transform(wp.vec3(*xyz), wp.quat_rpy(*rpy)),
        )
    return visuals


class VisualMeshes:
    """Loads each link's visual mesh onto the body of the same name."""

    def __init__(self, urdf: str | Path, *, color=(0.7, 0.7, 0.75)) -> None:
        """
        Args:
            urdf: the robot's URDF. Links merged into their parent by fixed joints have no
                body in the model and are skipped.
            color: colour of the added shapes.
        """
        self.urdf = Path(urdf)
        if not self.urdf.is_file():
            raise FileNotFoundError(f"no URDF at {self.urdf}")
        self.visuals = _link_visuals(self.urdf)
        self.color = color
        self.added = 0
        self._registered = False

    def register(self) -> None:
        """Hook the lifecycle. Call once, before ``sim.reset()``."""
        if self._registered:
            raise RuntimeError("visual meshes are already registered")
        NewtonManager.register_callback(self._on_model_init, PhysicsEvent.MODEL_INIT, name="visual_meshes")
        self._registered = True

    def _on_model_init(self, payload=None) -> None:
        builder = NewtonManager._builder
        if builder is None:
            raise RuntimeError("MODEL_INIT fired without a builder")
        # No collision and no density: anything a shape added to contact or inertia would change the run.
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, has_shape_collision=False, has_particle_collision=False, is_visible=True
        )
        cache: dict[Path, newton.Mesh] = {}
        for body, key in enumerate(builder.body_label):
            # Bodies are labelled by their full path; the link name is its last component.
            name = Path(str(key)).name
            if name not in self.visuals:
                continue
            path, xform = self.visuals[name]
            if not path.is_file():
                raise FileNotFoundError(f"{self.urdf} names {path} for {name}, which does not exist")
            if path not in cache:
                cache[path] = newton.Mesh.create_from_file(str(path))
            builder.add_shape_mesh(
                body=body, xform=xform, mesh=cache[path], cfg=cfg, color=self.color, label=f"visual_{name}"
            )
            self.added += 1

    def describe(self) -> dict[str, object]:
        return {"urdf": str(self.urdf), "shapes_added": self.added}
