"""Per-cell evidence on the terrain grid, accumulated from the robot's contacts.

The per-tile scores in :mod:`mimic_t_gen.outcome` say how well a terrain did; these
grids say where. Each contact is filed into the cell under its solver contact point, in
tile-local coordinates, so every tile shares one grid.
"""

from __future__ import annotations

import torch

from .grid import HeightGrid


class BodyErrorRaster:
    """Accumulates per-tile, per-cell evidence between two reads.

    Seven grids, each ``(num_members, nrow, ncol)``: the signed height error of bodies
    touching the ground one step after a reset and its sample count; contact counts;
    contact mimic summed with its weight; and the reset window's contact weight and
    weighted height miss. Cells nothing touched stay zero in all of them, which the
    counts distinguish from a cell that is genuinely at the right height.
    """

    def __init__(self, grid: HeightGrid, num_members: int, *, device: torch.device | str) -> None:
        self.grid = grid
        self.num_members = num_members
        shape = (num_members, grid.nrow, grid.ncol)
        self._sum = torch.zeros(shape, device=device)
        self._count = torch.zeros(shape, device=device)
        self._contact = torch.zeros(shape, device=device)
        self._credit = torch.zeros(shape, device=device)
        self._weight = torch.zeros(shape, device=device)
        self._window_weight = torch.zeros(shape, device=device)
        self._window_dz = torch.zeros(shape, device=device)

    def _cells(self, member_index: torch.Tensor, xy_local: torch.Tensor):
        """Flat cell index of every sample that lands on its tile, and the mask."""
        col = ((xy_local[:, 0] - self.grid.x_min) / self.grid.dx).round().long()
        row = ((xy_local[:, 1] - self.grid.y_min) / self.grid.dy).round().long()
        inside = (col >= 0) & (col < self.grid.ncol) & (row >= 0) & (row < self.grid.nrow)
        if not bool(inside.any()):
            return None, inside
        member = member_index[inside].long()
        return (member * self.grid.nrow + row[inside]) * self.grid.ncol + col[inside], inside

    def add(self, member_index: torch.Tensor, xy_local: torch.Tensor, error_m: torch.Tensor) -> None:
        """File signed body height errors, robot minus reference, at their cells."""
        flat, inside = self._cells(member_index, xy_local)
        if flat is None:
            return
        self._sum.view(-1).index_add_(0, flat, error_m[inside].float())
        self._count.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=self._sum.dtype))

    def add_contact(
        self, member_index: torch.Tensor, xy_local: torch.Tensor, credit: torch.Tensor, weight: torch.Tensor
    ) -> None:
        """Count contacts into their cells, with their contact mimic as a weighted sum."""
        flat, inside = self._cells(member_index, xy_local)
        if flat is None:
            return
        self._contact.view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=self._contact.dtype))
        share = credit[inside].to(self._credit.dtype)
        load = weight[inside].to(self._weight.dtype)
        self._credit.view(-1).index_add_(0, flat, share * load)
        self._weight.view(-1).index_add_(0, flat, load)

    def add_window_contact(
        self, member_index: torch.Tensor, xy_local: torch.Tensor, dz_m: torch.Tensor, weight: torch.Tensor
    ) -> None:
        """File contacts of the reset window with their signed height miss, robot minus reference.

        Right after a reset the robot is on the reference pose and velocity, and before the
        policy can move it, where a body lands is decided by the ground.
        """
        flat, inside = self._cells(member_index, xy_local)
        if flat is None:
            return
        load = weight[inside].to(self._window_weight.dtype)
        self._window_weight.view(-1).index_add_(0, flat, load)
        self._window_dz.view(-1).index_add_(0, flat, load * dz_m[inside].to(self._window_dz.dtype))

    def finish(self) -> tuple[torch.Tensor, ...]:
        """The seven grids, in the order :func:`~mimic_t_gen.outcome.aggregate` reads them."""
        return (
            self._sum / self._count.clamp(min=1.0),
            self._count.clone(),
            self._contact.clone(),
            self._credit.clone(),
            self._weight.clone(),
            self._window_weight.clone(),
            self._window_dz.clone(),
        )

    def reset(self, members: torch.Tensor | None = None) -> None:
        buffers = (
            self._sum, self._count, self._contact, self._credit, self._weight, self._window_weight, self._window_dz
        )
        if members is None:
            for buffer in buffers:
                buffer.zero_()
            return
        index = torch.nonzero(members.to(self._sum.device)).flatten()
        for buffer in buffers:
            buffer[index] = 0.0

    def take(self, members: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """Read every grid and clear the given tiles, or all.

        Cleared in part because a tile whose window is still open keeps accumulating;
        the reader ignores its row, which holds no finished episodes.
        """
        fields = self.finish()
        self.reset(members)
        return fields
