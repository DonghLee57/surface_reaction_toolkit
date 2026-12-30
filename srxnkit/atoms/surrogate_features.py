"""What a surrogate compares ASE structures by."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..surrogate.coordinates import CartesianCoordinates, InverseDistances

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..surrogate.coordinates import CoordinateMap
    from .objective import AtomsObjective

__all__ = ["COORDINATES", "surrogate_coordinates"]

#: what the surrogate may measure structures by
COORDINATES = ("cartesian", "inverse_distances")


def surrogate_coordinates(objective: AtomsObjective, images: Sequence[np.ndarray],
                          kind: str, cutoff_A: float | None = None) -> CoordinateMap:
    """The features ``kind`` (:data:`COORDINATES`) for the active atoms of ``objective``.

    Args:
        objective: the structure; its held atoms are partners of the inverse distances.
        images: flat active coordinates, A, along the path expected.
        kind: ``"cartesian"`` or ``"inverse_distances"``.
        cutoff_A: where a pair stops to count; without one 6 A in a cell, none outside.
    """
    if kind not in COORDINATES:
        raise ValueError(f"coordinates must be one of {COORDINATES}")
    if kind == "cartesian":
        return CartesianCoordinates()
    periodic = bool(np.any(objective.atoms.pbc))
    return InverseDistances(
        np.array([objective.positions(x) for x in images]), objective.active,
        cell=np.asarray(objective.atoms.cell.array, float) if periodic else None,
        pbc=objective.atoms.pbc, cutoff_A=6.0 if periodic and cutoff_A is None else cutoff_A)
