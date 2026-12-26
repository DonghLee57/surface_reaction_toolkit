"""Coordination numbers of surface atoms and sites, plain and generalized.

``CN(i)`` counts the nearest neighbors of atom ``i``.  The generalized number
counts each neighbor by how well it is coordinated itself,

    GCN(i) = sum over the neighbors j of i of  CN(j) / CN_max ,

which follows adsorption energies on facets, steps and defects where the plain
number does not (F. Calle-Vallejo et al., Science 350, 185 (2015),
doi:10.1126/science.aab3501; Angew. Chem. Int. Ed. 53, 8316 (2014)).

For a site of several atoms, a bridge or a hollow, the sum runs over the
**union** of their neighbors, each once, the atoms of the site left out, and
``CN_max`` is the size of that union in the bulk: 18 for two neighboring atoms
of a close-packed crystal, 22 for a triangle, 26 for a square.  So a site deep
in the crystal has its atoms' ``CN_max`` again, and on fcc(111) the top is 7.50,
the bridge 7.33, the fcc hollow 6.95 and the hcp hollow 7.50.

A neighbor is counted for each of its periodic images within reach, so the
smallest surface cell gives the numbers of the largest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import radii_of
from ..graphs.elements import is_metal
from ..numerics import (
    check_cell,
    check_positions,
    check_settings,
    neighbors_within,
    reduced_lattice,
)
from .adsorption_sites import LEAST_LOST, NEAREST_SHELL
from .sites import as_site

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms

    from .sites import Site

__all__ = ["CoordinationNumbers", "coordination_numbers"]

#: neighbors of a group of atoms in an fcc or hcp crystal, the group left out, by
#: ``(atoms, pairs of them that are neighbors)``: an atom, a pair, a triangle, a
#: square
CLOSE_PACKED_MAX = {(1, 0): 12, (2, 1): 18, (3, 3): 22, (4, 4): 26}
#: the atoms of a site are those within this of the nearest one, A
SITE_TOLERANCE_A = 0.15


@dataclass
class CoordinationNumbers:
    """``cn`` and ``gcn`` of every atom of a structure (``nan`` for the atoms
    left out, such as adsorbates), and those of any site on it."""

    cn: np.ndarray
    gcn: np.ndarray
    cn_max: int
    neighbors: list              # of each atom: rows (atom, i, j, k), its cell
    positions: np.ndarray
    cell: np.ndarray             # reduced: the images in ``neighbors`` count these
    pbc: np.ndarray

    def site_atoms(self, site: Site, atoms: Atoms | None = None) -> list:
        """``(atom, (i, j, k))`` of the atoms that make up ``site``: the exposed
        ones at the shortest distance from it, each in the periodic image that is
        there.  An atom is exposed when it has lost two neighbors or more, as in
        :func:`.adsorption_sites.find_adsorption_sites`: the atom under a hollow
        of (100) is as near as the four around it, and not one of them.
        ``atoms`` is the slab, for a dangling bond or a group."""
        site = as_site(site, atoms)
        if site.atom is not None:
            return [(int(site.atom), (0, 0, 0))]
        exposed = self.cn <= self.cn_max - LEAST_LOST        # false for nan
        counted = np.flatnonzero(exposed if exposed.any() else np.isfinite(self.cn))
        d = self.positions[counted] - np.asarray(site.position, float)
        steps = _images(self.cell, self.pbc, 1e-9)
        base = np.where(self.pbc, -np.round(d @ np.linalg.inv(self.cell)), 0.0).astype(int)
        r = np.linalg.norm(d[:, None] + (base[:, None] + steps[None]) @ self.cell, axis=-1)
        rows, images = np.nonzero(r < r.min() + SITE_TOLERANCE_A)
        return [(int(counted[i]), tuple((base[i] + steps[k]).tolist()))
                for i, k in zip(rows, images)]

    def of_site(self, site: Site, atoms: Atoms | None = None, *,
                union_max: int | None = None) -> float:
        """The generalized coordination number of a site
        (:mod:`srxnkit.surfaces.coordination` for how several atoms count).

        ``union_max`` is the number of neighbors such a group of atoms has in the
        bulk; known for one atom, and for a neighboring pair, a triangle and a
        square of a close-packed crystal, and to be given for any other group.
        """
        group = self.site_atoms(site, atoms)
        held = {(a, *image) for a, image in group}
        edges = sum((int(j), *(np.array(image) + shift).tolist()) in held
                    for a, image in group for j, *shift in self.neighbors[a].tolist()) // 2
        if union_max is None and len(group) == 1:
            union_max = self.cn_max
        elif union_max is None and self.cn_max == 12:
            union_max = CLOSE_PACKED_MAX.get((len(group), edges))
        if union_max is None:
            raise ValueError(f"give union_max, the neighbors {len(group)} such atoms have in "
                             f"the bulk of a crystal with {self.cn_max} nearest neighbors")
        union = {(int(j), *(np.array(image) + shift).tolist())
                 for atom, image in group for j, *shift in self.neighbors[atom].tolist()}
        union -= held
        return float(sum(self.cn[j] for j, *_ in union)) / union_max


def _images(cell, pbc, reach) -> np.ndarray:
    """Integer steps to every lattice image within ``reach``, one more each way."""
    span = []
    for k in range(3):
        if pbc[k]:
            cross = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
            height = abs(np.linalg.det(cell)) / np.linalg.norm(cross)
            m = 1 + int(np.ceil(reach / height))
            span.append(range(-m, m + 1))
        else:
            span.append(range(1))
    return np.array(np.meshgrid(*span, indexing="ij")).reshape(3, -1).T


def _nearest_shell(x, radius, cell, pbc) -> tuple:
    """``(i, j, shift, whether they are nearest neighbors)`` of the pairs within
    reach: nearer than :data:`~.adsorption_sites.NEAREST_SHELL` times the usual
    shortest distance, in units of the radii of the two."""
    widest = 2.0 * float(radius.max())
    reach, everything = NEAREST_SHELL * widest, np.ptp(x, axis=0).sum() + np.abs(cell).sum()
    while True:
        i, j, shift = neighbors_within(x, reach, cell=cell, pbc=pbc)
        ratio = np.linalg.norm(x[j] - x[i] + shift, axis=1) / (radius[i] + radius[j])
        shortest = np.full(len(x), np.inf)
        np.minimum.at(shortest, i, ratio)
        np.minimum.at(shortest, j, ratio)
        found = np.isfinite(shortest)
        # further only while an atom has seen none, or the shell is wider than looked
        limit = NEAREST_SHELL * np.median(shortest[found]) if found.any() else 0.0
        needed = limit * widest if found.all() else 2.0 * reach
        if needed <= reach or reach > everything:
            return i, j, shift, ratio < limit
        reach = needed


def coordination_numbers(atoms: Atoms, *, cutoff_A: float | None = None,
                         cn_max: int = 12,
                         elements: Iterable[str] | None = None) -> CoordinationNumbers:
    """Plain and generalized coordination numbers of the atoms of a slab, a
    crystal or a cluster.

    The metal atoms are counted, among themselves, so that an adsorbate changes
    nothing; every atom when there is no metal, and those of ``elements`` when
    given.  Nearest neighbors are nearer than ``cutoff_A``; when it is not given,
    nearer than :data:`~.adsorption_sites.NEAREST_SHELL` times the usual shortest
    distance, in units of the covalent radii of the two.  ``cn_max`` is the
    number in the bulk: 12 for fcc and hcp, 8 for bcc.
    """
    check_settings(positive=dict(cn_max=cn_max, cutoff_A=1.0 if cutoff_A is None else cutoff_A))
    symbols = atoms.get_chemical_symbols()
    x = check_positions(atoms.get_positions(), len(symbols))
    pbc = np.asarray(atoms.get_pbc(), bool)
    cell = np.asarray(atoms.get_cell(), float)
    if pbc.any():
        cell = reduced_lattice(check_cell(cell, pbc), pbc)
    # axes without a cell vector get one, only to have an inverse
    for k in range(3):
        if not pbc[k]:
            cell[k] = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
            if np.linalg.norm(cell[k]) < 1e-9:
                cell[k] = np.eye(3)[k]
            cell[k] /= np.linalg.norm(cell[k])
    if elements is not None:
        counted = np.array([s in set(elements) for s in symbols])
    else:
        counted = np.array([is_metal(s) for s in symbols])
        counted |= not counted.any()
    index = np.flatnonzero(counted)
    if not len(index):
        raise ValueError(f"no atom of {sorted(set(elements))} in the structure")
    radius = radii_of(symbols)[index]
    if cutoff_A is None:
        a, b, shift, near = _nearest_shell(x[index], radius, cell, pbc)
    else:
        a, b, shift = neighbors_within(x[index], cutoff_A, cell=cell, pbc=pbc)
        near = np.linalg.norm(x[index][b] - x[index][a] + shift, axis=1) < cutoff_A
    a, b, shift = a[near], b[near], shift[near]
    # each pair once: here from either side
    a, b, shift = np.r_[a, b], np.r_[b, a], np.r_[shift, -shift]
    steps = np.where(pbc, np.round(shift @ np.linalg.inv(cell)), 0.0).astype(int)
    order = np.lexsort((*steps.T[::-1], b, a))
    a, b, steps = a[order], b[order], steps[order]
    number = np.bincount(a, minlength=len(index))
    cn, gcn = np.full(len(x), np.nan), np.full(len(x), np.nan)
    cn[index] = number
    gcn[index] = np.bincount(a, number[b], len(index)) / cn_max
    neighbors: list = [np.zeros((0, 4), int) for _ in range(len(x))]
    for i, rows in zip(index, np.split(np.column_stack([index[b], steps]),
                                       np.cumsum(number)[:-1])):
        neighbors[i] = rows
    return CoordinationNumbers(cn, gcn, int(cn_max), neighbors, x, cell, pbc)
