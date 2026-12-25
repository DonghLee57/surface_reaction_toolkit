"""Adsorption sites of an arbitrary slab, grouped by symmetry.

Sites are found from the geometry of the exposed atoms alone, so any facet
of any lattice -- (111), (100), (110), a stepped or an alloy surface -- is
treated the same way.  Exposed are the outermost layer and, on a stepped
facet, every metal atom below it that has lost at least two nearest neighbors
on its outer side: the terrace and the foot of the step, not the second layer
of an open facet such as fcc(110), which has lost one.

* **top** -- an outermost atom;
* **bridge** -- the midpoint of a Delaunay edge between outermost atoms;
* **hollow** -- the circumcenter of a Delaunay triangle, the point
  equidistant from three outermost atoms.  A square or rectangular net splits
  each cell into two triangles with a common circumcenter, so the four-fold
  hollow comes out once, and its diagonal is no bridge; nor are those of the
  hexagon around a missing atom.

Each site carries what distinguishes it chemically -- its coordination to the
outermost layer, and which layer is directly beneath it (on fcc(111), the hcp
hollow has a second-layer atom beneath it and the fcc hollow a third-layer
one; "beneath" is along the normal of the terrace the hollow is on) -- and, given the slab's :func:`srxnkit.symmetry.layer_operations`, the orbit it
belongs to.  Equivalent sites need one calculation; the multiplicity says how
many there are per cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.elements import is_metal
from ..numerics import (
    check_cell,
    check_positions,
    check_settings,
    minimum_image,
    reduced_lattice,
)
from ..symmetry import in_plane_lattice

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import ArrayLike

    from ..symmetry.operations import SymmetryOperation

#: nearest neighbors: within this of an element's shortest distance.  Below the
#: second shell of bcc, 1.155.
NEAREST_SHELL = 1.1
#: nearest neighbors an atom below the outer layer has lost when it is exposed
LEAST_LOST = 2
#: an atom farther than this is not looked for beneath a hollow, A
BENEATH_A = 8.0

__all__ = ["AdsorptionSite", "find_adsorption_sites", "site_orbits"]


@dataclass
class AdsorptionSite:
    """A top, bridge or hollow site of one surface cell, and its orbit."""

    position: np.ndarray          # (3,) Cartesian, at the height of the exposed atoms
    kind: str                     # top | bridge | hollow
    coordination: int             # outermost atoms at the shortest distance
    beneath_layer: int | None     # 0 outermost, 1 next ... ; None if nothing below
    beneath_symbol: int | None    # atomic number of that atom
    orbit: int = -1
    multiplicity: int = 1         # equivalent sites per cell, this one included
    reach_A: float = 0.0          # in-plane distance to the coordinating atoms
    qualifier: str = ""           # set only where two orbits share a label

    @property
    def label(self) -> str:
        """``kind`` + coordination, + the layer beneath for hollows:
        ``top1``, ``bridge2``, ``hollow3-L1`` (hcp on fcc(111)), ``hollow3-L2``
        (fcc), ``hollow4-L1`` ((100)).  Where two orbits would share a label
        -- the short and the long bridge of fcc(110) -- each carries its
        ``qualifier``: the length a bridge spans, ``bridge2-2.55A`` and
        ``bridge2-3.61A``, the reach of any other site, ``-r1.47A``, and an
        ordinal when even that is shared."""
        s = f"{self.kind}{self.coordination}"
        if self.kind == "hollow" and self.beneath_layer is not None:
            s += f"-L{self.beneath_layer}"
        return s + (f"-{self.qualifier}" if self.qualifier else "")


def slab_layers(z: np.ndarray, tol: float = 0.5) -> np.ndarray:
    """The layer of each atom from its height ``z``, 0 the outermost: a new
    layer starts more than ``tol`` below the top of the last."""
    z = np.asarray(z, float)
    order = np.argsort(-z)
    layer = np.empty(len(z), int)
    current, top = 0, z[order[0]]
    for i in order:
        if top - z[i] > tol:
            current += 1
            top = z[i]
        layer[i] = current
    return layer


def _fold(xy, a, a_inv):
    f = (a_inv @ np.asarray(xy, float).T).T % 1.0
    f[np.abs(f - 1.0) < 1e-6] = 0.0
    return (a @ f.T).T


def _dedupe(points, a, tol):
    points = np.asarray(points, float).reshape(-1, 2)
    return list(points[_first_of_each(points, a, tol)])


def _first_of_each(xy, a, tol) -> list:
    """The rows of ``xy`` not within ``tol`` of an earlier one that is kept."""
    kept: list = []
    free = np.ones(len(xy), bool)
    for i in range(len(xy)):
        if free[i]:
            kept.append(i)
            free[i:] &= np.linalg.norm(_min2(xy[i:] - xy[i], a), axis=1) >= tol
    return kept


def _min2(d, a):
    return minimum_image(d, a.T, (True, True))


def _exposed_below(x, cell, numbers, layer) -> list:
    """The metal atoms below the outer layer that have lost
    :data:`LEAST_LOST` nearest neighbors or more, on their outer side."""
    from ase.data import chemical_symbols
    metal = [k for k in range(len(x)) if is_metal(chemical_symbols[numbers[k]])]
    if not metal:
        return []
    shifts = np.array([[i, j, 0] for i in range(-2, 3) for j in range(-2, 3)]) @ cell
    d = x[metal][None, :, None] + shifts[None, None] - x[metal][:, None, None]
    r = np.linalg.norm(d, axis=-1)
    r[r < 1e-6] = np.inf
    near = r < NEAREST_SHELL * r.min(axis=(1, 2))[:, None, None]
    count = near.sum(axis=(1, 2))
    toward = np.where(near[..., None], d, 0.0).sum(axis=(1, 2))
    out = []
    for n, k in enumerate(metal):
        full = max(count[m] for m, j in enumerate(metal) if numbers[j] == numbers[k])
        if layer[k] > 0 and full - count[n] >= LEAST_LOST and toward[n, 2] < -1e-3:
            out.append(k)
    return out


def _triangles(tri, a) -> np.ndarray:
    """The triangles of a replicated net ``tri`` that are triangles of the net
    without an edge: no atom of it lies inside their circumcircle.  Along the
    hull of the replica there are others, slivers that come and go with
    round-off.  Every triangle of the central cell is in a 5x5 replica, so
    nothing real is lost."""
    corner = tri.points[tri.simplices]
    b, c = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    d = 2.0 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    flat = np.abs(d) < 1e-9
    b2, c2 = (b**2).sum(axis=1), (c**2).sum(axis=1)
    off = np.column_stack([c[:, 1] * b2 - b[:, 1] * c2, b[:, 0] * c2 - c[:, 0] * b2])
    off /= np.where(flat, 1.0, d)[:, None]
    # one image of each atom is enough: the shortest displacement is taken
    atoms = tri.points[_first_of_each(tri.points, a, 1e-6)]
    nearest = np.linalg.norm(_min2(atoms[None] - (corner[:, 0] + off)[:, None], a),
                             axis=-1).min(axis=1)
    empty = nearest > np.linalg.norm(off, axis=1) - 1e-6
    return tri.simplices[~flat & empty]


def _edges(faces, tol) -> list:
    """The edges between two of the triangles ``(corners, center)``, but for
    those between two with one center: diagonals of a larger polygon."""
    beside: dict = {}
    for corners, center in faces:
        i, j, k = sorted(corners.tolist())
        for edge in ((i, j), (j, k), (i, k)):
            beside.setdefault(edge, []).append(center)
    return [edge for edge, c in beside.items()
            if len(c) == 2 and np.linalg.norm(c[0] - c[1]) > tol]


def _steps_below(p, normal, x, cell, tol) -> tuple:
    """``(layers down, atom)`` of the first atom under ``p`` along ``normal``,
    no farther than :data:`BENEATH_A`."""
    height = abs(np.linalg.det(cell[:2, :2])) / np.linalg.norm(cell[:2], axis=1)
    m, n = 1 + np.ceil(BENEATH_A / height[::-1]).astype(int)
    shifts = np.array([[i, j, 0] for i in range(-m, m + 1) for j in range(-n, n + 1)]) @ cell
    d = (x[:, None] + shifts[None] - p).reshape(-1, 3)
    depth = -d @ normal
    beside = np.linalg.norm(d + depth[:, None] * normal, axis=1)
    near = np.linalg.norm(d, axis=1) < BENEATH_A
    under = np.flatnonzero((depth > tol) & (beside < tol) & near)
    if not len(under):
        return None, None
    first = under[np.argmin(depth[under])]
    # the layers of the terrace: the depths at which there are atoms at all
    levels = np.unique(np.round(depth[(depth > tol) & near
                                      & (depth <= depth[first] + tol)] / tol).astype(int))
    count = 1 + int(np.sum(np.diff(levels) > 5))
    return count, int(first // len(shifts))


def find_adsorption_sites(positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                          layer_tol_A: float = 0.5, site_tol_A: float = 0.1,
                          operations: Iterable[SymmetryOperation] | None = None) -> list:
    """Top, bridge and hollow sites in one surface cell of a clean slab.

    ``operations`` -- the slab's layer operations, found from the slab when
    not given -- assign orbits and multiplicities; ``()`` makes each site its
    own orbit.
    """
    from scipy.spatial import Delaunay

    numbers = np.asarray(numbers, int)
    x = check_positions(positions, len(numbers))
    check_cell(cell, (True, True, False))
    check_settings(positive=dict(layer_tol_A=layer_tol_A, site_tol_A=site_tol_A))
    # five cells each way are enough of the plane when the cell is compact and
    # the atoms are in it
    cell = reduced_lattice(cell, (True, True, False))
    a = in_plane_lattice(cell)
    a_inv = np.linalg.inv(a)
    x = np.column_stack([_fold(x[:, :2], a, a_inv), x[:, 2]])
    layer = slab_layers(x[:, 2], layer_tol_A)
    lower = _exposed_below(x, np.asarray(cell, float), numbers, layer)
    if lower:
        return _stepped_sites(x, np.asarray(cell, float), numbers,
                              np.sort([*np.flatnonzero(layer == 0), *lower]),
                              site_tol_A, operations)
    top = np.flatnonzero(layer == 0)
    z_top = float(x[top, 2].max())

    # the outermost layer, replicated so every cell triangle is interior
    shifts = [a @ np.array([i, j]) for i in range(-2, 3) for j in range(-2, 3)]
    pts = np.array([x[k, :2] + s for s in shifts for k in top])
    hollows, faces = [], []
    for simplex in _triangles(Delaunay(pts), a):
        p = pts[simplex]
        # circumcenter of the triangle
        b, c = p[1] - p[0], p[2] - p[0]
        d = 2.0 * (b[0] * c[1] - b[1] * c[0])
        if abs(d) < 1e-9:
            continue
        ux = (c[1] * (b @ b) - b[1] * (c @ c)) / d
        uy = (b[0] * (c @ c) - c[0] * (b @ b)) / d
        hollows.append(p[0] + np.array([ux, uy]))
        faces.append((simplex, hollows[-1]))
    bridges = [0.5 * (pts[i] + pts[j]) for i, j in _edges(faces, site_tol_A)]
    hollows = _dedupe(_fold(hollows, a, a_inv), a, site_tol_A)
    bridges = [q for q in _dedupe(_fold(bridges, a, a_inv), a, site_tol_A)
               if np.all(np.linalg.norm(_min2(q - np.array(hollows), a), axis=1)
                         > site_tol_A)]
    tops = _dedupe(_fold(x[top, :2], a, a_inv), a, site_tol_A)

    sites = []
    for kind, group in (("top", tops), ("bridge", bridges), ("hollow", hollows)):
        for q in group:
            # coordination: outermost atoms, images included, at the shortest
            # in-plane distance
            d = np.linalg.norm(pts - q, axis=1)
            coord = int(np.sum(d < d.min() + site_tol_A)) if kind != "top" else 1
            # the first atom directly beneath, outermost layer excluded for
            # bridges and hollows (it is the site itself for a top)
            beside = np.linalg.norm(_min2(x[:, :2] - q, a), axis=1)
            below = [k for k in np.flatnonzero(beside < site_tol_A)
                     if kind == "top" or layer[k] > 0]
            k = min(below, key=lambda i: layer[i]) if below else None
            sites.append(AdsorptionSite(
                np.array([q[0], q[1], z_top]), kind, coord,
                None if k is None else int(layer[k]),
                None if k is None else int(numbers[k]),
                reach_A=float(d.min())))
    if operations is None:
        from ..symmetry import layer_operations
        operations = layer_operations(x, np.asarray(cell, float), numbers)
    site_orbits(sites, cell, operations, site_tol_A)
    _distinguish(sites)
    return sites


def _stepped_sites(x, cell, numbers, exposed, tol, operations) -> list:
    """The sites between ``exposed`` atoms at several heights: triangulated as
    seen from above, placed where they are in space."""
    from scipy.spatial import Delaunay

    a = in_plane_lattice(cell)
    a_inv = np.linalg.inv(a)
    shifts = np.array([[i, j, 0] for i in range(-2, 3) for j in range(-2, 3)]) @ cell
    pts = np.array([x[k] + s for s in shifts for k in exposed])
    hollows, faces = [], []
    for simplex in _triangles(Delaunay(pts[:, :2]), a):
        p = pts[simplex]
        b, c = p[1] - p[0], p[2] - p[0]
        n = np.cross(b, c)
        if abs(n[2]) < 1e-9:
            continue
        # circumcenter in the plane of the three atoms
        center = p[0] + np.cross(n, (c @ c) * b - (b @ b) * c) / (2.0 * n @ n)
        hollows.append((center, n * np.sign(n[2]) / np.linalg.norm(n)))
        faces.append((simplex, center))
    bridges = [(0.5 * (pts[i] + pts[j]), None) for i, j in _edges(faces, tol)]

    def once(points, taken=()):
        inside = []
        for q, n in points:
            cell_of = np.floor(a_inv @ q[:2] + 1e-6)
            inside.append((q - np.array([*cell_of, 0.0]) @ cell, n))
        every = [*taken, *inside]
        kept = _first_of_each(np.array([q[:2] for q, _ in every]).reshape(-1, 2), a, tol)
        return [every[k] for k in kept if k >= len(taken)]

    hollows = once(hollows)
    bridges = once(bridges, hollows)
    tops = once([(x[k], None) for k in exposed])
    sites = []
    for kind, group in (("top", tops), ("bridge", bridges), ("hollow", hollows)):
        for q, n in group:
            d = np.linalg.norm(pts - q, axis=1)
            down, k = (None, None) if n is None else _steps_below(q, n, x, cell, 2.0 * tol)
            sites.append(AdsorptionSite(
                q, kind, 1 if kind == "top" else int(np.sum(d < d.min() + tol)), down,
                None if k is None else int(numbers[k]), reach_A=float(d.min())))
    if operations is None:
        from ..symmetry import layer_operations
        operations = layer_operations(x, cell, numbers)
    site_orbits(sites, cell, operations, tol)
    _distinguish(sites)
    return sites


def _distinguish(sites) -> None:
    """Give orbits that share a label a qualifier, in place: the bridge's
    span or the site's reach, then an ordinal if that is shared too."""
    reps = {}
    for s in sites:
        reps.setdefault(s.orbit, s)
    by_label = {}
    for orbit, s in reps.items():
        by_label.setdefault(s.label, []).append(orbit)
    for orbits in by_label.values():
        if len(orbits) < 2:
            continue
        orbits.sort(key=lambda o: (reps[o].reach_A, o))
        named = {}
        for o in orbits:
            r = reps[o]
            q = (f"{2.0 * r.reach_A:.2f}A" if r.kind == "bridge"
                 else f"r{r.reach_A:.2f}A")
            named.setdefault(q, []).append(o)
        for q, group in named.items():
            for i, o in enumerate(group):
                tag = q if len(group) == 1 else f"{q}-{i + 1}"
                for s in sites:
                    if s.orbit == o:
                        s.qualifier = tag


def site_orbits(sites: Iterable[AdsorptionSite], cell: ArrayLike,
                operations: Iterable[SymmetryOperation], tol_A: float = 0.1) -> list:
    """Assign ``orbit`` and ``multiplicity`` in place; returns one
    representative per orbit.  The operations are applied about the slab's
    own origin, so sites must be in the frame the operations were found in."""
    a = in_plane_lattice(cell)
    n = len(sites)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    xy = np.array([s.position[:2] for s in sites])
    for op in operations:
        r, t = np.asarray(op.rotation)[:2, :2], np.asarray(op.translation)[:2]
        img = xy @ r.T + t
        away = np.linalg.norm(_min2(img[:, None] - xy[None], a), axis=-1)
        for i, d in enumerate(away):
            j = int(np.argmin(d))
            if d[j] < tol_A and sites[i].kind == sites[j].kind:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(n)]
    label = {}
    for s, r in zip(sites, roots):
        s.orbit = label.setdefault(r, len(label))
    for s in sites:
        s.multiplicity = sum(1 for o in sites if o.orbit == s.orbit)
    seen, reps = set(), []
    for s in sites:
        if s.orbit not in seen:
            seen.add(s.orbit)
            reps.append(s)
    return reps
