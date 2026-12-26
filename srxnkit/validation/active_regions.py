"""Which atoms a partial Hessian displaces: those near a center, or those above
a height."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import ArrayLike

__all__ = [
    "minimum_image_distances",
    "perpendicular_widths",
    "region_above_height",
    "region_within_radius",
]


def perpendicular_widths(cell: ArrayLike) -> np.ndarray:
    """The three distances between opposite faces of a cell, in A.

    Not the lattice-vector lengths: for a sheared cell those overstate how far
    apart the periodic images are, which is the direction in which a
    minimum-image distance quietly stops being the shortest one.
    """
    a = np.asarray(cell, float).reshape(3, 3)
    v = abs(float(np.linalg.det(a)))
    out = np.empty(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        out[i] = v / float(np.linalg.norm(np.cross(a[j], a[k])))
    return out


def minimum_image_distances(positions: ArrayLike, cell: ArrayLike,
                            centers: Iterable[int],
                            periodic: bool = True) -> np.ndarray:
    """Distance from every atom to its nearest of ``centers``, in A."""
    x = np.asarray(positions, float).reshape(-1, 3)
    idx = np.asarray(list(centers), int)
    if idx.size == 0:
        raise ValueError("no center atoms given")
    d = x[:, None, :] - x[idx][None, :, :]
    if periodic:
        d = minimum_image(d, np.asarray(cell, float).reshape(3, 3), (True, True, True))
    return np.linalg.norm(d, axis=2).min(axis=1)


def region_within_radius(positions: ArrayLike, cell: ArrayLike, centers: Iterable[int],
                         radius_A: float, periodic: bool = True) -> tuple:
    """Every atom within ``radius_A`` of any center, the centers included.

    The PHVA region for an adsorbate or a defect: the thing itself plus the
    neighbors whose force constants it shares.  The minimum-image convention
    gives the shortest distance only while the cutoff stays under half the
    smallest perpendicular width, so that is checked rather than assumed -- a
    thin slab is the usual case where it fails, and it fails by selecting atoms
    that are not neighbors at all.
    """
    r = float(radius_A)
    if r <= 0.0:
        raise ValueError(f"radius {r:g} A must be positive")
    if periodic:
        w = perpendicular_widths(cell)
        if r > 0.5 * float(w.min()):
            raise ValueError(
                f"radius {r:g} A exceeds half the smallest perpendicular width "
                f"of the cell ({0.5 * w.min():.3f} A, widths "
                f"{np.round(w, 3).tolist()}). The minimum image is then not the "
                "nearest neighbor and the region would include atoms that are "
                "not neighbors; use a larger cell or a smaller radius.")
    d = minimum_image_distances(positions, cell, centers, periodic)
    return tuple(sorted({int(i) for i in np.where(d <= r)[0]}
                        | {int(i) for i in centers}))


def region_above_height(positions: ArrayLike, offset_A: float, axis: int = 2) -> tuple:
    """Atoms at least ``offset_A`` above the lowest one along ``axis``.

    The other way a slab's PHVA region is drawn: freeze the bottom layers and
    let the surface move.  By height rather than by layer index, because a
    relaxed or reconstructed surface has no exact layers to count.
    """
    x = np.asarray(positions, float).reshape(-1, 3)
    if float(offset_A) < 0.0:
        raise ValueError(f"offset {offset_A:g} A must not be negative")
    lo = float(x[:, axis].min())
    return tuple(int(i) for i in np.where(x[:, axis] >= lo + float(offset_A))[0])
