"""Where the robot actually touches the terrain, as the solver sees it.

The contact sensor says which body is loaded and how hard, but not where on the body.
A contact is filed into the height field cell under it, and a body origin is not where
the body touches the ground, so the contact point is read from the solver instead:
Newton copies MuJoCo's contacts into :class:`~newton.Contacts`, where
``rigid_contact_point0`` is the point in the frame of the body behind ``shape0`` -- the
same material point the reference pose places for the comparison.

Selection is index arithmetic on static tables, so it costs no collision query and no
host synchronization. Self-contact drops out of the same test that finds the terrain.
"""

from __future__ import annotations

import torch
import warp as wp
from collections.abc import Sequence
from dataclasses import dataclass

import newton
from isaaclab_newton.physics import NewtonManager

from .readout import CONTACT_FORCE_THRESHOLD_N

_TERRAIN = -2
"""Code for a shape that is part of the ground."""
_IGNORED = -1
"""Code for a shape that is neither ground nor a link with a reference pose."""


@dataclass(frozen=True)
class ContactBatch:
    """One step's robot-terrain contacts, flattened across environments."""

    env: torch.Tensor
    """Which environment, shape ``(n,)``."""
    column: torch.Tensor
    """Which column of the reference pose arrays, shape ``(n,)``."""
    body: torch.Tensor
    """Which body of the articulation, shape ``(n,)``."""
    point_local: torch.Tensor
    """Contact point in the body's own frame, shape ``(n, 3)``, metres."""
    force_n: torch.Tensor
    """Contact force magnitude, shape ``(n,)``; used to tell a contact from a near miss."""


class TerrainContactReader:
    """Reads robot-terrain contacts out of the live Newton contact buffer.

    Newton worlds are clones of one environment, so a shape's world index is its
    environment index and its body resolves to the same link in every one of them.
    """

    def __init__(
        self,
        model: newton.Model,
        body_names: Sequence[str],
        tracked_body_names: Sequence[str],
        *,
        device: torch.device | str,
    ) -> None:
        """
        Args:
            model: a finalized Newton model.
            body_names: the robot's body ordering as Isaac Lab reports it.
            tracked_body_names: bodies the motion command holds a reference pose for, in
                the order of its reference arrays. Contacts on any other body are dropped.
            device: where the lookup tables and the returned batches live.
        """
        shape_body = model.shape_body.numpy()
        shape_world = model.shape_world.numpy()
        heightfield = model.shape_heightfield_index.numpy()

        body_index = {name: index for index, name in enumerate(body_names)}
        column_index = {name: index for index, name in enumerate(tracked_body_names)}
        missing = [name for name in tracked_body_names if name not in body_index]
        if missing:
            raise ValueError(f"tracked bodies are not part of the robot: {missing}")

        count = len(shape_body)
        code = torch.full((count,), _IGNORED, dtype=torch.long)
        body = torch.full((count,), -1, dtype=torch.long)
        env = torch.from_numpy(shape_world.astype("int64"))
        terrain = torch.from_numpy(heightfield.astype("int64")) >= 0
        code[terrain] = _TERRAIN

        for shape in range(count):
            owner = int(shape_body[shape])
            if owner < 0:
                continue
            name = model.body_label[owner].rsplit("/", 1)[-1]
            if name not in body_index:
                continue
            body[shape] = body_index[name]
            if name in column_index:
                code[shape] = column_index[name]

        if not bool(terrain.any()):
            raise ValueError("model has no heightfield shape; terrain contacts cannot be identified")

        self.device = torch.device(device)
        self._code = code.to(self.device)
        self._body = body.to(self.device)
        self._env = env.to(self.device)
        self._num_shapes = count

    def read(self) -> ContactBatch | None:
        """This step's loaded contacts, or ``None`` if there are none.

        Unused slots of the buffer hold whatever the last step left there, so the live
        prefix is masked by the solver's own count, on the device. Pairs merely within
        MuJoCo's margin carry no load and are dropped.
        """
        contacts = NewtonManager.get_contacts()
        if contacts is None or getattr(contacts, "force", None) is None:
            return None

        shape0 = wp.to_torch(contacts.rigid_contact_shape0).long()
        shape1 = wp.to_torch(contacts.rigid_contact_shape1).long()
        total = int(shape0.shape[0])
        # Stale slots can hold anything, so clamp before the table lookup and let the
        # liveness mask throw the row away afterwards.
        shape0 = shape0.clamp_(0, self._num_shapes - 1)
        shape1 = shape1.clamp_(0, self._num_shapes - 1)
        code0 = self._code[shape0]
        code1 = self._code[shape1]
        force = wp.to_torch(contacts.force)[:total, :3].norm(dim=-1)

        robot_first = code0 >= 0
        live = torch.arange(total, device=shape0.device) < wp.to_torch(contacts.rigid_contact_count).long()
        pair = (robot_first & (code1 == _TERRAIN)) | ((code1 >= 0) & (code0 == _TERRAIN))
        rows = torch.nonzero(live & pair & (force > CONTACT_FORCE_THRESHOLD_N)).flatten()
        if rows.numel() == 0:
            return None

        robot_first = robot_first[rows]
        shape = torch.where(robot_first, shape0[rows], shape1[rows])
        point = torch.where(
            robot_first[:, None],
            wp.to_torch(contacts.rigid_contact_point0)[rows],
            wp.to_torch(contacts.rigid_contact_point1)[rows],
        )
        return ContactBatch(
            env=self._env[shape],
            column=torch.where(robot_first, code0[rows], code1[rows]),
            body=self._body[shape],
            point_local=point.to(self.device),
            force_n=force[rows].to(self.device),
        )
