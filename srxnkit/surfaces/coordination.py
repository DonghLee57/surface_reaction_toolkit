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

import numpy as np

from ..graphs.bonds import radii_of
from ..graphs.elements import is_metal
from ..numerics import check_cell, check_positions, check_settings, reduced_lattice
from .adsorption_sites import LEAST_LOST, NEAREST_SHELL
from .sites import as_site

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

    def site_atoms(self, site, atoms=None) -> list:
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

    def of_site(self, site, atoms=None, *, union_max: int | None = None) -> float:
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


def coordination_numbers(atoms, *, cutoff_A: float | None = None, cn_max: int = 12,
                         elements=None) -> CoordinationNumbers:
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
    scale = radius[:, None] + radius[None]
    d = x[index][None] - x[index][:, None]
    base = np.where(pbc, -np.round(d @ np.linalg.inv(cell)), 0.0).astype(int)
    d = d + base @ cell
    longest = 2.0 * NEAREST_SHELL * float(scale.max()) if cutoff_A is None else cutoff_A
    steps = _images(cell, pbc, longest)
    r = np.linalg.norm(d[:, :, None] + (steps @ cell)[None, None], axis=-1)
    r[r < 1e-6] = np.inf
    if cutoff_A is None:
        ratio = r / scale[..., None]
        shortest = ratio.min(axis=(1, 2))
        if not np.isfinite(shortest).any():
            near = np.zeros(r.shape, bool)
        else:
            near = ratio < NEAREST_SHELL * np.median(shortest[np.isfinite(shortest)])
    else:
        near = r < cutoff_A
    cn = np.full(len(x), np.nan)
    cn[index] = near.sum(axis=(1, 2))
    neighbors: list = [np.zeros((0, 4), int) for _ in range(len(x))]
    gcn = np.full(len(x), np.nan)
    for row, i in enumerate(index):
        j, k = np.nonzero(near[row])
        neighbors[i] = np.column_stack([index[j], base[row, j] + steps[k]])
        gcn[i] = cn[index[j]].sum() / cn_max
    return CoordinationNumbers(cn, gcn, int(cn_max), neighbors, x, cell, pbc)
