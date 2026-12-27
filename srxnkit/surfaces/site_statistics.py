"""How the reactive sites of a surface are spread: density, spacing, pair correlation.

Whether neighboring sites can both be taken depends on how far apart they are, next to
the radius of what binds (:func:`~srxnkit.surfaces.sterics.pairwise_exclusion_radius`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import (
    check_cell,
    check_positions,
    check_settings,
    neighbors_within,
    unit_vector,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["SiteSpacing", "site_spacing"]


@dataclass(frozen=True)
class SiteSpacing:
    """Sites in the plane of a surface.

    ``density_nm2`` -- per nm^2; ``nearest_A`` -- from each site to the nearest other, or
    to its own image; ``distances_A``, ``pair_correlation`` -- the middles of the bins and
    ``g(r)``, which is 1 for sites strewn at random.
    """

    density_nm2: float
    nearest_A: tuple[float, ...]
    distances_A: tuple[float, ...]
    pair_correlation: tuple[float, ...]


def site_spacing(positions: ArrayLike, cell: ArrayLike, *, r_max_A: float = 10.0,
                 n_bins: int = 50) -> SiteSpacing:
    """How the sites at ``positions``, ``(n, 3)`` in A, are spread over the plane of the
    first two vectors of ``cell``, in which they repeat.  Distances are along that plane,
    and every periodic image counts, so the cell may be smaller than ``r_max_A``."""
    check_settings(positive=dict(r_max_A=r_max_A, n_bins=n_bins))
    x, cell = check_positions(positions), check_cell(cell, (True, True, False))
    across = np.cross(cell[0], cell[1])
    normal = unit_vector(across, "the normal of the surface")
    flat = x - np.outer(x @ normal, normal)
    plane = np.array([cell[0], cell[1], normal])
    # as far as the own image of each site, so that every one has a neighbor
    cutoff = max(float(r_max_A), 1.001 * float(np.linalg.norm(cell[:2], axis=1).min()))
    i, j, shift = neighbors_within(flat, cutoff, cell=plane, pbc=(True, True, False))
    apart = np.linalg.norm(flat[j] + shift - flat[i], axis=1)
    nearest = np.full(len(x), np.inf)
    np.minimum.at(nearest, i, apart)
    np.minimum.at(nearest, j, apart)
    density = len(x) / float(np.linalg.norm(across))
    edges = np.linspace(0.0, r_max_A, int(n_bins) + 1)
    counts = 2.0 * np.histogram(apart, edges)[0]           # each pair is given once
    rings = np.pi * np.diff(edges**2)
    return SiteSpacing(100.0 * density, tuple(nearest.tolist()),
                       tuple((0.5 * (edges[1:] + edges[:-1])).tolist()),
                       tuple((counts / (len(x) * density * rings)).tolist()))
