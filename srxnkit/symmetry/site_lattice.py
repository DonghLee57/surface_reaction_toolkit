"""The lattice of adsorption sites on a surface, and what the surface's
symmetry does to it.

Sites are a 2D Bravais lattice with a basis -- any set of adsorption sites of
any facet.
The surface's operations -- any objects with a Cartesian ``rotation`` and
``translation``, as :func:`~srxnkit.symmetry.layer_operations` returns them,
applied about the frame the sites are given in -- act on it as data:

* **pair classes** are orbits of site pairs under the operations, not
  distance shells: on fcc(111) with both hollows, fcc-fcc and hcp-hcp pairs
  at the same distance are different classes, and two pairs at the same
  distance in inequivalent directions on (110) are too.  Without operations,
  only the identity: every direction is its own class.
* **supercell permutations** are the site permutations of a periodic
  supercell under the operations compatible with it, composed with its
  translations: what reduces arrangements of adsorbates to orbits, each with
  its multiplicity.

:func:`distinct_arrangements` puts given numbers of adsorbates on the sites, one
arrangement of every orbit.  A lattice gas (energies, fits, Monte Carlo) is built on it, not here.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import ArrayLike

    from .operations import SymmetryOperation

__all__ = ["PairClass", "SurfaceLattice", "distinct_arrangements"]

_TOL_A = 1e-3


@dataclass
class PairClass:
    """One kind of pair of sites: pairs that a symmetry operation takes onto each other."""

    distance_A: float
    basis_pair: tuple             # (b, c) of the representative
    representative: tuple         # (b, c, n1, n2): site b in cell 0 to c in cell n
    members: list = field(default_factory=list)   # every ordered (b, c, n1, n2)

    @property
    def coordination(self) -> dict:
        """Partners of each basis site in this class: ``{b: count}``."""
        out = {}
        for b, *_ in self.members:
            out[b] = out.get(b, 0) + 1
        return out


class SurfaceLattice:
    """A 2D Bravais lattice of adsorption sites and the surface's symmetry.

    ``a1``, ``a2``: in-plane lattice vectors (A); ``basis``: site positions
    (A, x and y used); ``operations``: objects with ``rotation`` (3x3 or 2x2)
    and ``translation``, in the frame of ``basis``.  An operation that does not
    map the basis onto itself, kind for kind, is refused: it is a symmetry of
    a different structure.
    """

    def __init__(self, a1, a2, basis, basis_names=None, operations=None):
        self.a = np.array([np.asarray(a1, float)[:2], np.asarray(a2, float)[:2]]).T
        self.a_inv = np.linalg.inv(self.a)
        self.basis = np.array([np.asarray(p, float)[:2] for p in basis])
        self.basis_names = tuple(basis_names or [f"s{i}" for i in range(len(self.basis))])
        if len(self.basis_names) != len(self.basis):
            raise ValueError("one name per basis site")
        ops = operations if operations is not None else [_Identity()]
        self._maps = [self._op_map(op) for op in ops]
        self.basis_orbit = self._basis_orbits()

    @classmethod
    def from_sites(cls, cell: ArrayLike, sites: Iterable,
                   operations: Iterable[SymmetryOperation] | None = None) -> SurfaceLattice:
        """From site records -- anything with ``position`` and ``label``, as
        a site record has -- and the slab cell."""
        c = np.asarray(cell, float)
        return cls(c[0], c[1], [s.position for s in sites],
                   [s.label for s in sites], operations)

    # -- geometry ----------------------------------------------------------------
    @property
    def n_basis(self) -> int:
        """Sites in a cell."""
        return len(self.basis)

    @property
    def n_operations(self) -> int:
        """Operations it was given, or the identity alone."""
        return len(self._maps)

    @property
    def cell_area_A2(self) -> float:
        """Of one cell."""
        return float(abs(np.linalg.det(self.a)))

    def position(self, n1: int, n2: int, b: int) -> np.ndarray:
        """In the plane, of site ``b`` in cell ``(n1, n2)``."""
        return self.basis[b] + self.a @ np.array([n1, n2], float)

    def locate(self, xy: ArrayLike) -> tuple:
        """``(n1, n2, b)`` of the site at ``xy``."""
        for b, p in enumerate(self.basis):
            f = self.a_inv @ (np.asarray(xy, float)[:2] - p)
            if np.abs(f - np.round(f)).max() < 1e-4:
                return int(round(f[0])), int(round(f[1])), b
        raise ValueError(f"no site at {np.round(xy, 4)}")

    def _op_map(self, op):
        r = np.asarray(op.rotation, float)[:2, :2]
        t = np.asarray(op.translation, float)[:2]
        m = self.a_inv @ r @ self.a
        if np.abs(m - np.round(m)).max() > 1e-6:
            raise ValueError("an operation does not preserve the lattice")
        images = [self.locate(r @ p + t) for p in self.basis]
        if any(self.basis_names[b] != self.basis_names[c[2]]
               for b, c in enumerate(images)):
            raise ValueError("an operation maps a site onto a site of another kind")
        return np.round(m).astype(int), [((i, j), b) for i, j, b in images]

    def _basis_orbits(self):
        parent = list(range(self.n_basis))
        for _, images in self._maps:
            for b, (_, c) in enumerate(images):
                rb, rc = parent[b], parent[c]
                while parent[rb] != rb:
                    rb = parent[rb]
                while parent[rc] != rc:
                    rc = parent[rc]
                if rb != rc:
                    parent[max(rb, rc)] = min(rb, rc)
        roots = []
        for b in range(self.n_basis):
            r = b
            while parent[r] != r:
                r = parent[r]
            roots.append(r)
        label = {}
        return np.array([label.setdefault(r, len(label)) for r in roots])

    @property
    def n_orbits(self) -> int:
        """Sites of a cell that no operation takes onto each other."""
        return int(self.basis_orbit.max()) + 1

    def _image(self, op_map, n, b):
        m, images = op_map
        (d, c) = images[b]
        return tuple(m @ np.asarray(n) + np.asarray(d)), c

    # -- pair classes ------------------------------------------------------------
    def pair_classes(self, cutoff_A: float) -> list:
        """Orbits of site pairs closer than ``cutoff_A``, sorted by distance."""
        reach = int(math.ceil(cutoff_A / min(np.linalg.norm(self.a[:, 0]),
                                             np.linalg.norm(self.a[:, 1])))) + 2
        classes = {}
        for b, c in itertools.product(range(self.n_basis), repeat=2):
            for n in itertools.product(range(-reach, reach + 1), repeat=2):
                r = np.linalg.norm(self.position(*n, c) - self.position(0, 0, b))
                if r <= _TOL_A or r > cutoff_A + _TOL_A:
                    continue
                key = self._pair_key(b, c, n)
                cls_ = classes.setdefault(key, PairClass(float(r), (b, c), (b, c, *n)))
                cls_.members.append((b, c, *n))
        return sorted(classes.values(), key=lambda k: (round(k.distance_A, 3),
                                                       k.representative))

    def _pair_key(self, b, c, n):
        best = None
        for op_map in self._maps:
            nb, bb = self._image(op_map, (0, 0), b)
            nc, cc = self._image(op_map, n, c)
            d = (nc[0] - nb[0], nc[1] - nb[1])
            for key in ((bb, cc, *d), (cc, bb, -d[0], -d[1])):
                if best is None or key < best:
                    best = key
        return best

    # -- supercells --------------------------------------------------------------
    def site_index(self, size: Sequence[int], n1: int, n2: int, b: int) -> int:
        """The number of site ``b`` of cell ``(n1, n2)`` in a periodic supercell of
        ``size``; :meth:`unravel` is the way back.
        """
        l1, l2 = size
        return ((n1 % l1) * l2 + n2 % l2) * self.n_basis + b

    def neighbors(self, size: Sequence[int], classes: Iterable[PairClass]) -> list:
        """For each site of a periodic ``size`` supercell, ``(site, class)``
        for every partner, periodic images included (a small cell can list a
        neighbor, or the site itself, more than once -- which is what the
        periodic structure contains)."""
        l1, l2 = size
        by_basis = {b: [] for b in range(self.n_basis)}
        for k, cls_ in enumerate(classes):
            for b, c, d1, d2 in cls_.members:
                by_basis[b].append((c, d1, d2, k))
        table = []
        for n1 in range(l1):
            for n2 in range(l2):
                for b in range(self.n_basis):
                    table.append([(self.site_index(size, n1 + d1, n2 + d2, c), k)
                                  for c, d1, d2, k in by_basis[b]])
        return table

    def supercell_permutations(self, size: Sequence[int]) -> np.ndarray:
        """Site permutations of a ``size`` supercell under the operations that
        are compatible with it, composed with its translations."""
        l1, l2 = size
        ns = l1 * l2 * self.n_basis
        perms = []
        for op_map in self._maps:
            m = op_map[0]
            # the supercell lattice diag(L) must map onto itself
            if any((m[i, j] * size[j]) % size[i] for i in range(2) for j in range(2)):
                continue
            base = np.empty(ns, int)
            for n1, n2, b in itertools.product(range(l1), range(l2), range(self.n_basis)):
                (i, j), c = self._image(op_map, (n1, n2), b)
                base[self.site_index(size, n1, n2, b)] = self.site_index(size, i, j, c)
            for t1, t2 in itertools.product(range(l1), range(l2)):
                shift = np.empty(ns, int)
                for n1, n2, b in itertools.product(range(l1), range(l2),
                                                   range(self.n_basis)):
                    shift[self.site_index(size, n1, n2, b)] = \
                        self.site_index(size, n1 + t1, n2 + t2, b)
                perms.append(shift[base])
        return np.unique(np.array(perms), axis=0)

    def unravel(self, size: Sequence[int], s: int) -> tuple:
        """``(n1, n2, b)`` of site number ``s`` of a supercell of ``size``."""
        _l1, l2 = size
        cell, b = divmod(int(s), self.n_basis)
        return cell // l2, cell % l2, b


def distinct_arrangements(permutations: Iterable[Sequence[int]], counts: Sequence[int],
                          *, allowed: Sequence[Sequence[int]] | None = None,
                          apart: np.ndarray | None = None, limit: int = 20000) -> list:
    """``[(sites, multiplicity), ...]``: one arrangement of every orbit of the
    ways to put ``counts[k]`` adsorbates of kind ``k`` on different sites.

    ``permutations`` (group elements, sites) are the whole group, as
    :meth:`SurfaceLattice.supercell_permutations` gives it; ``sites`` lists the
    sites of kind 0, then of kind 1, ....  ``allowed[k]`` are the sites kind
    ``k`` may take (default all) and ``apart[i, j]`` tells whether sites ``i``
    and ``j`` may both be taken; both must be the same for equivalent sites.

    One adsorbate is added at a time to one arrangement of every orbit, so the
    work follows the number of orbits and not of arrangements.  An orbit has as
    many members as the group over the operations that leave the arrangement
    as it is, so the multiplicities add up to every arrangement there is.
    More than ``limit`` orbits are refused.
    """
    perms = np.asarray(permutations, int)
    order, n = perms.shape
    counts = [int(c) for c in counts]
    if min(counts, default=0) < 0 or sum(counts) < 1:
        raise ValueError(f"numbers of adsorbates {counts}: one or more in all")
    if sum(counts) > n:
        raise ValueError(f"{sum(counts)} adsorbates for {n} sites")
    allowed = [np.ones(n, bool) if a is None else np.isin(np.arange(n), list(a))
               for a in (allowed or [None] * len(counts))]
    apart = np.ones((n, n), bool) if apart is None else np.asarray(apart, bool)
    kinds = [k for k, c in enumerate(counts) for _ in range(c)]
    level = {(): 1}
    for step, kind in enumerate(kinds):
        found: dict = {}
        mark = np.array(kinds[:step + 1]) * n
        for sites in level:
            free = allowed[kind].copy()
            for s in sites:
                free &= apart[s]
                free[s] = False
            for s in np.flatnonzero(free):
                taken = np.array([*sites, s])
                images = np.sort(perms[:, taken] + mark, axis=1)
                first = np.lexsort(images.T[::-1])[0]
                key = tuple((images[first] % n).tolist())
                if key not in found:
                    same = int((images == images[first]).all(axis=1).sum())
                    found[key] = order // same
            if len(found) > limit:
                raise ValueError(f"more than {limit} distinct arrangements: fewer kinds of "
                                 "sites or a distance to keep them apart would narrow them")
        level = found
    return sorted(level.items())


class _Identity:
    rotation = np.eye(3)
    translation = np.zeros(3)
