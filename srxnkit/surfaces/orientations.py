"""How a molecule can sit on a site, reduced by symmetry before anything is relaxed.

A start is a conformer, the atom put down on the site, and an orientation:

    R = R_z(azimuth) R_y(tilt) R_z(spin)

applied to the molecule in its *site frame*: binding atom at the origin, the
rest of the molecule along +z, which is then turned onto the site's direction
(the surface normal on a top, bridge or hollow site, the bond on a dangling
bond).  Tilt 0 points along that direction, tilt 90 lies across it; spin is
the turn about the molecule's own axis and azimuth the turn about the site's
direction.

Two starts are the same start when an operation that keeps the site in place
(its stabilizer in the slab's layer group, a rotation about the site's normal
or a mirror through it; for a dangling bond, those that keep the bond) maps one molecule onto the other with like atoms
exchanged.  Exchange of like atoms is found by assignment, so the molecule's
own symmetry -- either H of H2 put down, NH3 turned by 120 degrees -- needs no
point group: it falls out of the comparison.  The same test, on relaxed
geometries, finds relaxations that ended in one state.

A single binding atom points the way its lone pair does, away from the
site: the rest of the molecule along the mean of its bond directions (the O
of H2O), and for an atom with three neighbors along the normal of their
plane, the lone pair's axis whether the atom is pyramidal (the N of NH3) or
planar (the N of an aminosilane, whose lone pair is a p orbital; then turned
toward the rest of the molecule).  Without bonds to go by, the rest's
centroid sets the axis.

A molecule may also bind through a group of atoms at once -- the five carbons
of a cyclopentadienyl ring (eta-5), the two of an olefin (eta-2).  The group's
centroid is then the origin and the normal of its plane the axis, turned so
the rest of the molecule lies on +z: a pi system binds across its plane.  Two
atoms, or any group on one line, have no plane of their own; theirs is the
plane through them and the atoms bonded to them (the olefin's plane).  Only a
group whose neighbors are on the same line too -- an alkyne, H2 bound
side-on -- takes an arbitrary perpendicular, which its own symmetry makes
immaterial.  A group on one line is then turned to lie along +x of the
frame, so an azimuth says where its line points: azimuth 0 along +x, and a
tilt of 90 degrees stands it on end.  A group is written as a tuple of atom
indices (:func:`binding_indices`).

The azimuths are a grid in a fixed step, or the directions from the site
toward its nearest neighbor of every other site orbit
(:func:`site_azimuths`): the lines the literature names a start by -- top to
bridge, bridge to hollow -- which a fixed step misses on a lattice that is
not hexagonal (the close-packed rows of bcc(110) run at 54.7 degrees).

Nothing here knows a crystal, a surface or a molecule: the operations come
from :func:`srxnkit.symmetry.layer_operations` as data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import rotation_about, rotation_onto

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import ArrayLike

    from ..symmetry.operations import SymmetryOperation
    from .sites import Site

__all__ = [
    "SAME_START_A",
    "Orientation",
    "angle_grid",
    "binding_indices",
    "in_plane_images",
    "mirror_image",
    "on_one_line",
    "orientations",
    "same_arrangement",
    "site_azimuths",
    "site_frame",
    "site_rotations",
]

#: two starts whose molecules agree to this after a site operation are one, A
SAME_START_A = 0.05


@dataclass(frozen=True)
class Orientation:
    """How a molecule is turned, from upright on its site: by ``spin_deg`` about its
    own axis, tilted, and by ``azimuth_deg`` about the site's.
    """

    tilt_deg: float
    azimuth_deg: float
    spin_deg: float

    def rotation(self) -> np.ndarray:
        """The three turns as one matrix."""
        return (_rz(self.azimuth_deg) @ _ry(self.tilt_deg) @ _rz(self.spin_deg))


def _rz(deg):
    return rotation_about((0.0, 0.0, 1.0), math.radians(deg))


def _ry(deg):
    return rotation_about((0.0, 1.0, 0.0), math.radians(deg))


def site_rotations(site: Site, operations: Iterable[SymmetryOperation], cell: ArrayLike,
                   onto: Site | None = None, tol_A: float = 0.05) -> list:
    """The rotations ``W`` of the slab's operations that take ``site`` to ``onto``.

    An operation ``x -> W x + t`` takes site ``s`` to ``s'`` when ``W s + t`` is
    ``s'`` up to an in-plane lattice vector; a molecule at ``s + r`` then goes
    to ``s' + W r``.  With ``onto`` left out (``s' = s``) these are the site's
    own operations, its stabilizer, and the identity is first.
    """
    a = np.asarray(cell, float)[:2, :2].T
    a_inv = np.linalg.inv(a)
    s = np.asarray(site.position, float)
    target = s if onto is None else np.asarray(onto.position, float)
    out = []
    for op in operations:
        image = op.rotation @ s + op.translation
        f = a_inv @ (image[:2] - target[:2])
        if np.linalg.norm(a @ (f - np.round(f))) > tol_A:
            continue
        if not any(np.allclose(op.rotation, w, atol=1e-6) for w in out):
            out.append(np.asarray(op.rotation, float))
    if onto is None and (not out or not np.allclose(out[0], np.eye(3))):
        out = [np.eye(3)] + [w for w in out if not np.allclose(w, np.eye(3))]
    return out


def binding_indices(binding: int | Sequence[int], n_atoms: int | None = None) -> tuple:
    """``binding`` as a sorted tuple of atom indices: one atom, or a group
    bound eta-n.

    An integer is one binding atom; a tuple or list of integers is a group
    that binds as a whole.  Indices are checked against ``n_atoms`` when it
    is given.
    """
    if np.isscalar(binding):
        group = (int(binding),)
    else:
        group = tuple(sorted({int(b) for b in binding}))
        if not group:
            raise ValueError("a binding group needs at least one atom")
    if n_atoms is not None:
        for b in group:
            if not 0 <= b < n_atoms:
                raise ValueError(f"binding atom {b} is not in the molecule")
    return group


def _plane_normal(points):
    """Normal of the best-fit plane, or ``None`` when the points are on a line."""
    centered = points - points.mean(axis=0)
    _, s, vt = np.linalg.svd(centered)
    if len(points) >= 3 and s[1] > 1e-6 * max(s[0], 1e-12):
        return vt[2]
    return None


def on_one_line(points: np.ndarray) -> bool:
    """Whether the points -- a binding group -- lie on one line (two atoms
    always do): such a group has a direction of its own, a plane does not."""
    return _plane_normal(np.asarray(points, float)) is None


def _group_axis(group, neighbors, rest) -> np.ndarray:
    """Unit axis of a binding group: the normal of its plane, or of the plane
    through it and its bonded ``neighbors`` when it is on one line; turned
    toward ``rest``, the centroid of the rest of the molecule."""
    axis = _plane_normal(group)
    if axis is None and len(neighbors):
        axis = _plane_normal(np.vstack([group, neighbors]))
    if axis is None:
        # an alkyne: everything on one line, so any perpendicular will do
        line = group[-1] - group[0]
        line = line / np.linalg.norm(line)
        if abs(line[0]) < 0.9:
            trial = np.array([1.0, 0.0, 0.0])
        else:
            trial = np.array([0.0, 1.0, 0.0])
        axis = np.cross(line, trial)
    axis = axis / np.linalg.norm(axis)
    if axis @ rest < -1e-12:
        axis = -axis
    return axis


#: an atom with three neighbors whose mean unit bond leaves their plane by
#: less than this is planar, its lone pair on either side
PYRAMIDAL_SIDE = 0.05


def _atom_axis(x, atom, symbols, rest):
    """Where the rest of the molecule lies from a single binding atom at the
    origin: along its bonds, or the normal of the plane of three neighbors it
    sits in; the centroid ``rest`` without symbols.  ``None`` for a lone atom."""
    fallback = rest if np.linalg.norm(rest) > 1e-8 else None
    if symbols is None:
        return fallback
    from ..graphs.bonds import bond_pairs
    bonded = sorted({j if i == atom else i for i, j in bond_pairs(x, list(symbols))
                     if atom in (i, j)})
    if not bonded:
        return fallback
    units = x[bonded] / np.linalg.norm(x[bonded], axis=1)[:, None]
    mean = units.mean(axis=0)
    if len(bonded) == 3:
        normal = np.cross(x[bonded[1]] - x[bonded[0]], x[bonded[2]] - x[bonded[0]])
        if np.linalg.norm(normal) > 1e-8:
            normal = normal / np.linalg.norm(normal)
            side = mean @ normal
            if abs(side) < PYRAMIDAL_SIDE:           # planar: toward the rest
                side = normal @ rest
            return normal if side >= 0 else -normal
    if np.linalg.norm(mean) < 1e-8:
        return fallback
    return mean


def mirror_image(x: np.ndarray, y: np.ndarray, symbols: Sequence[str],
                 tol_A: float = SAME_START_A * 4, max_maps: int = 256) -> bool:
    """Whether molecule ``y`` is the mirror image of ``x``, up to a rotation
    and a relabeling the bonds allow (two isopropyls exchanged, their
    methyls).  Two enantiomeric conformers are one on a site with a mirror.

    The heavy atoms are matched through their bond graph
    (:func:`~srxnkit.graphs.bonds.bond_graph_isomorphisms`, at most
    ``max_maps`` maps), the hydrogens by assignment after the alignment.
    """
    from scipy.optimize import linear_sum_assignment

    from ..graphs.bonds import bond_graph_isomorphisms, bond_pairs
    from ..numerics import kabsch_rotation
    x = np.asarray(x, float) * np.array([1.0, 1.0, -1.0])
    y = np.asarray(y, float)
    symbols = np.asarray(symbols)
    heavy = np.flatnonzero(symbols != "H")
    if len(heavy) < 3:
        heavy = np.arange(len(x))
    names = list(symbols[heavy])
    maps = bond_graph_isomorphisms(names, bond_pairs(x[heavy], names),
                                   names, bond_pairs(y[heavy], names))
    for count, m in enumerate(maps):
        if count >= max_maps:
            break
        target = y[heavy][list(m)]
        xc, yc = x[heavy].mean(axis=0), target.mean(axis=0)
        rotation, _ = kabsch_rotation(x[heavy] - xc, target - yc)
        image = (x - xc) @ rotation.T + yc
        worst = float(np.linalg.norm(image[heavy] - target, axis=1).max())
        for el in np.unique(symbols):
            g = np.flatnonzero(symbols == el)
            if worst > tol_A:
                break
            d = np.linalg.norm(image[g][:, None, :] - y[g][None, :, :], axis=2)
            rows, cols = linear_sum_assignment(d)
            worst = max(worst, float(d[rows, cols].max()))
        if worst <= tol_A:
            return True
    return False


def site_frame(positions: ArrayLike, binding: int | Sequence[int],
               symbols: Sequence[str] | None = None) -> np.ndarray:
    """Positions with the binding atom -- or the centroid of a binding group
    (:func:`binding_indices`) -- at the origin and the rest along +z.

    ``symbols`` find the atoms bonded to a group on one line (the bond rule of
    :mod:`srxnkit.graphs.bonds`); without them the rest of the molecule
    stands in for those neighbors.
    """
    x = np.asarray(positions, float).copy()
    group = binding_indices(binding, len(x))
    rest_index = [i for i in range(len(x)) if i not in group]
    x -= x[list(group)].mean(axis=0)
    rest = x[rest_index].mean(axis=0) if rest_index else np.zeros(3)
    if len(group) == 1:
        axis = _atom_axis(x, group[0], symbols, rest)
        if axis is not None:
            x = x @ rotation_onto(axis, np.array([0.0, 0.0, 1.0])).T
        return x
    if symbols is not None:
        from ..graphs.bonds import bond_pairs
        bonded = set()
        for i, j in bond_pairs(x, list(symbols)):
            if i in group:
                bonded.add(j)
            if j in group:
                bonded.add(i)
        neighbors = x[sorted(bonded - set(group))]
    else:
        neighbors = x[rest_index]
    axis = _group_axis(x[list(group)], neighbors, rest)
    x = x @ rotation_onto(axis, np.array([0.0, 0.0, 1.0])).T
    if _plane_normal(x[list(group)]) is None:            # on one line: along +x
        line = x[list(group)][-1] - x[list(group)][0]
        x = x @ _rz(-math.degrees(math.atan2(line[1], line[0]))).T
    return x


def angle_grid(step_deg: float | None) -> list:
    """Angles 0, step, 2 step, ... below 360 degrees; ``[0]`` for ``None``."""
    if step_deg is None:
        return [0.0]
    if not 0.0 < step_deg <= 360.0:
        raise ValueError(f"angle step {step_deg} deg: must be in (0, 360]")
    n = max(1, round(360.0 / step_deg))
    return [k * 360.0 / n for k in range(n)]


def orientations(tilts_deg: Sequence[float] = (0.0,),
                 azimuth_step_deg: float | None = None,
                 azimuths_deg: Sequence[float] | None = None) -> list:
    """Every ``Orientation`` on the grid; spin is turned only off upright.

    ``azimuths_deg`` replaces the grid of azimuths by the given ones (those of
    :func:`site_azimuths`); the molecule is then not spun about its own axis.
    """
    out = []
    for tilt in tilts_deg:
        if not 0.0 <= float(tilt) <= 90.0:
            raise ValueError(f"tilt {tilt} deg: must be in [0, 90] (0 upright, "
                             f"90 flat); below flat the molecule points into "
                             f"the surface")
        if azimuths_deg is not None:
            azimuths, spins = [float(a) % 360.0 for a in azimuths_deg], [0.0]
        else:
            azimuths = angle_grid(azimuth_step_deg)
            spins = [0.0] if float(tilt) == 0.0 else angle_grid(azimuth_step_deg)
        for azimuth in azimuths:
            for spin in spins:
                out.append(Orientation(float(tilt), azimuth, spin))
    return out


def in_plane_images(d: np.ndarray, cell: ArrayLike) -> np.ndarray:
    """The images of the displacement ``d`` (2,) up to two lattice vectors of
    the surface ``cell`` from the rounded one, ``(25, 2)``.

    A direction needs them all: in a small cell several images of one site
    are equally near, and in a skewed one the rounded image need not be the
    nearest (:func:`srxnkit.numerics.minimum_image`).
    """
    a = np.asarray(cell, float)[:2, :2]
    f = np.asarray(d, float) @ np.linalg.inv(a)
    steps = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 2), axis=-1).reshape(-1, 2)
    return (f - np.round(f) + steps) @ a


def site_azimuths(site: Site, every_site: Sequence[Site], cell: ArrayLike,
                  axis: np.ndarray | None = None, tol_A: float = 0.1) -> list:
    """Azimuths (degrees, in the site's frame) from ``site`` toward the
    nearest sites of every orbit label in ``every_site``, itself included.

    Each label's nearest copies, to within ``tol_A``, give one direction each;
    directions are kept once to 0.5 degree.  ``axis`` is the rotation taking
    +z onto the site's direction (the identity for a site on the normal).
    """
    inverse = np.eye(3) if axis is None else np.asarray(axis, float).T
    s = np.asarray(site.position, float)
    by_label = {}
    for other in every_site:
        d = np.asarray(other.position, float) - s
        for image in in_plane_images(d[:2], cell):
            local = inverse @ np.array([*image, d[2]])
            length = float(np.hypot(local[0], local[1]))
            if length >= tol_A:
                by_label.setdefault(other.label, []).append((length, local))
    azimuths = []
    for found in by_label.values():
        nearest = min(length for length, _ in found)
        for length, local in found:
            if length <= nearest + tol_A:
                azimuth = math.degrees(math.atan2(local[1], local[0])) % 360.0
                if not any(abs((azimuth - b + 180.0) % 360.0 - 180.0) < 0.5
                           for b in azimuths):
                    azimuths.append(azimuth)
    return sorted(azimuths)


def same_arrangement(x: np.ndarray, y: np.ndarray, symbols: Sequence[str],
                     rotations: Iterable[ArrayLike],
                     tol_A: float = SAME_START_A) -> bool:
    """Whether some site rotation, with like atoms exchanged, maps ``y`` onto ``x``.

    ``x`` and ``y`` are molecule positions relative to the same site.
    """
    from scipy.optimize import linear_sum_assignment
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    symbols = np.asarray(symbols)
    groups = [np.flatnonzero(symbols == s) for s in np.unique(symbols)]
    for w in rotations:
        image = y @ np.asarray(w).T
        worst = 0.0
        for g in groups:
            d = np.linalg.norm(x[g][:, None, :] - image[g][None, :, :], axis=2)
            rows, cols = linear_sum_assignment(d)
            worst = max(worst, float(d[rows, cols].max()))
            if worst > tol_A:
                break
        if worst <= tol_A:
            return True
    return False
