"""Does a molecule fit on a site, beside everything that is already there.

A site is an :class:`Anchor`: the atom that holds what binds there, the direction
of that bond, and what leaves when something binds (the H of a silanol).
A molecule is a rigid :class:`Body`, its binding atom at the origin and the rest
along +z; held by two atoms, the middle of the two at the origin and both along x.
:func:`random_turns` and :func:`random_pair_turns` draw how it stands, from a continuous
distribution, and :meth:`Surroundings.fits` says which of those keep every pair of
atoms apart by a scale times their van der Waals radii
(:func:`~srxnkit.graphs.contacts.contact_radius`), periodic images included.

Atoms joined by one or two bonds, across the bond to the site too, are never a
contact.  Nothing here needs the sites to repeat: they are looked at one by one.

Which of 24 orientations of ``fragment`` have room on the first of ``groups``::

    anchor = anchors_of(atoms, groups)[0]
    body, x = Body.of(fragment), atoms.get_positions()
    around = Surroundings(atoms.get_chemical_symbols(), atoms.cell[:], atoms.pbc)
    there = np.ones(len(atoms), bool)
    there[list(anchor.leaving)] = False
    turns = random_turns(np.random.default_rng(0), 24, 60.0)
    poses = body.x @ (anchor.axis @ turns).transpose(0, 2, 1)
    center = x[anchor.parent] + anchor.offset(atoms, body.symbols[body.binding[0]])
    clear = around.fits(body, poses, center, x, there,
                        Surroundings.bonds_from(atoms, [anchor]), CONTACT_SCALE)

``center + poses[k]`` is where the atoms go.  The functions choose nothing by energy
and keep no state: whoever fills a surface decides what comes next.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bond_pairs,
    bonded_neighbors,
    covalent_distance,
    radii_of,
)
from ..graphs.contacts import contact_distance, contact_radius
from ..numerics import (
    minimum_image,
    neighbors_within,
    reduced_lattice,
    rotation_about,
    rotation_onto,
    spanning_cell,
    unit_vector,
)
from .functional_groups import ReactiveGroup
from .orientations import binding_indices, site_frame
from .placement import binding_position
from .sites import as_site

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

    from .sites import Site

__all__ = ["Anchor", "Body", "Surroundings", "anchors_of", "perpendicular_to",
           "random_pair_turns", "random_turns"]

#: more bonds away than any pair that is let come near
FAR = 9
#: bonds between two atoms up to which they are no contact
BONDED_WITHIN = 2
_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True, eq=False)
class Anchor:
    """A site as something binds to it.

    ``site`` -- the place; ``parent`` -- the atom the bond is to, or ``None`` over a
    top, bridge or hollow; ``leaving`` -- the atoms that leave when something binds, the
    one bonded to ``parent`` first; ``held_by`` -- the atoms the binding atom touches;
    ``axis`` -- the rotation of +z onto the direction of the bond.
    """

    site: Site
    parent: int | None
    leaving: tuple
    held_by: tuple
    axis: np.ndarray

    def offset(self, atoms: Atoms, element: str, distance_A: float | None = None, *,
               bonded: bool = True) -> np.ndarray:
        """Where a binding atom of ``element`` goes, from the parent, or from the
        origin of the cell without one.  ``distance_A`` from what holds it; by default
        a covalent bond, or, not ``bonded``, as near as two atoms that are not come."""
        length = distance_A
        if self.parent is None:
            if length is None and not bonded:
                length = max(contact_distance(atoms[i].symbol, element) for i in self.held_by)
            return binding_position(atoms, self.site, element, height_A="bonded",
                                    bond_length_A=length)
        if length is None:
            length = (covalent_distance if bonded else contact_distance)(
                atoms[self.parent].symbol, element)
        return float(length) * self.site.direction


def anchors_of(atoms: Atoms, sites: Iterable) -> list:
    """An :class:`Anchor` for each of ``sites``: reactive groups, dangling bonds, or
    any other place :func:`~srxnkit.surfaces.sites.as_site` takes.  No two may let go
    of the same atom."""
    x, symbols = atoms.get_positions(), atoms.get_chemical_symbols()
    cell, pbc, radii = atoms.cell[:], atoms.pbc, radii_of(symbols)
    out = []
    for given in sites:
        site, leaving = as_site(given, atoms), ()
        if isinstance(given, ReactiveGroup):
            leaving = (given.terminal, *given.rest)
        elif site.kind == "group":
            away = np.linalg.norm(minimum_image(x - site.position, cell, pbc), axis=1)
            leaving = (int(away.argmin()),)
            if away[leaving[0]] > 0.1:
                raise ValueError(f"no atom is where the group {site.label} ends")
        if site.atom is not None:
            held_by = (int(site.atom),)
        else:
            place = binding_position(atoms, site, "H", height_A="bonded")
            away = np.linalg.norm(minimum_image(x - place, cell, pbc), axis=1)
            held_by = tuple(np.flatnonzero(
                away < BOND_SCALE * (radii + radii_of(["H"])[0])).tolist())
            if not held_by:
                raise ValueError(f"site {site.label} touches no atom of the surface")
        out.append(Anchor(site, None if site.atom is None else int(site.atom), leaving,
                          held_by, rotation_onto(_UP, site.direction)))
    gone = [i for a in out for i in a.leaving]
    if len(set(gone)) < len(gone):
        raise ValueError("two sites end in the same atom")
    return out


@dataclass(frozen=True, eq=False)
class Body:
    """A rigid molecule to put on a site; made by :meth:`of`.

    ``binding`` -- the atom that binds, or the two; ``x`` -- that atom, or the middle of
    the two, at the origin, the outward axis along +z and the line of the two along +x;
    ``radii`` -- of van der Waals; ``bonds_away`` -- from the nearest binding atom.
    """

    symbols: tuple
    x: np.ndarray
    binding: tuple
    radii: np.ndarray = field(repr=False)
    bonds_away: np.ndarray = field(repr=False)

    @classmethod
    def of(cls, molecule: Atoms, binding: int | tuple = 0,
           axis: ArrayLike | None = None) -> Body:
        """From an ASE ``Atoms`` bound by atom ``binding``.  ``axis`` is the direction in
        the molecule that points away from the surface; by default the one along
        which the rest of the molecule lies from what binds."""
        symbols, x = molecule.get_chemical_symbols(), molecule.get_positions()
        by = binding_indices(binding, len(x))
        if len(by) == 2:
            x = _on_two_atoms(x, by, axis)
        elif len(by) > 2:
            raise ValueError(f"one atom binds, or two, not {len(by)}")
        elif axis is None:
            x = site_frame(x, by[0], symbols)
        else:
            x = (x - x[by[0]]) @ rotation_onto(np.asarray(axis, float), _UP).T
        return cls(tuple(symbols), x, by, np.array([contact_radius(s) for s in symbols]),
                   _bonds_away(len(x), bond_pairs(x, symbols), by))

    @property
    def span_A(self) -> float:
        """How far the two binding atoms are apart, 0 for one."""
        return float(np.linalg.norm(self.x[self.binding[-1]] - self.x[self.binding[0]]))

    @property
    def reach(self) -> float:
        """How far its outermost atom is from the origin, A."""
        return float(np.linalg.norm(self.x, axis=1).max())


def _on_two_atoms(x: np.ndarray, by: tuple, axis) -> np.ndarray:
    """``x`` from the middle of the two atoms ``by``: the second toward +x, and ``axis``,
    or where the rest lies, as near +z as that allows."""
    x = x - x[list(by)].mean(axis=0)
    along = unit_vector(x[by[1]] - x[by[0]], "the line of the two binding atoms")
    out = x.mean(axis=0) if axis is None else np.asarray(axis, float)
    out = perpendicular_to(along, out)
    return x @ np.array([along, np.cross(out, along), out]).T


def perpendicular_to(axis: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """The unit vector across the unit vector ``axis`` nearest to ``vector``; when that
    has no part across, nearest to +z, or else to +x."""
    for some in (vector, _UP, np.array([1.0, 0.0, 0.0])):
        across = some - (some @ axis) * axis
        if np.linalg.norm(across) > 1e-3:
            return unit_vector(across)
    raise ValueError("no direction across the axis")


def _bonds_away(n: int, bonds, start: Sequence[int], most: int = FAR) -> np.ndarray:
    """How many bonds each of ``n`` atoms is from the nearest of ``start``."""
    near = bonded_neighbors(range(n), bonds)
    out = np.full(n, FAR, np.int8)
    shell = list(start)
    for away in range(most):
        for i in shell:
            out[i] = min(out[i], away)
        shell = [j for i in shell for j in near[i] if out[j] == FAR]
    return out


def random_turns(rng: np.random.Generator, count: int, max_tilt_deg: float) -> np.ndarray:
    """``count`` rotations drawn uniformly from all that tilt +z by at most
    ``max_tilt_deg``: any turn about the axis, any direction of the tilt."""
    spin, toward = 2.0 * np.pi * rng.random((2, count))
    c = 1.0 - rng.random(count) * (1.0 - np.cos(np.deg2rad(max_tilt_deg)))
    s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    cs, ss, ct, st = np.cos(spin), np.sin(spin), np.cos(toward), np.sin(toward)
    return np.array([[ct * c * cs - st * ss, -ct * c * ss - st * cs, ct * s],
                     [st * c * cs + ct * ss, -st * c * ss + ct * cs, st * s],
                     [-s * cs, s * ss, c]]).transpose(2, 0, 1)


def random_pair_turns(rng: np.random.Generator, count: int, max_tilt_deg: float, *,
                      spins: bool) -> np.ndarray:
    """``count`` rotations of a body held at two places along x: rocked about that line
    by an angle uniform up to ``max_tilt_deg`` either way, after half a turn about +z or
    none; with ``spins``, for a body that binds by one atom, any turn about +z."""
    spin = (2.0 * np.pi * rng.random(count) if spins
            else np.pi * rng.integers(0, 2, count).astype(float))
    rock = np.deg2rad(max_tilt_deg) * rng.uniform(-1.0, 1.0, count)
    return rotation_about([1.0, 0.0, 0.0], rock) @ rotation_about(_UP, spin)


class Surroundings:
    """The atoms a body has to keep clear of, in one cell.

    ``symbols`` are of all atoms that may be there; where they are, and which are
    there, is given with each question.
    """

    def __init__(self, symbols: Sequence[str], cell: ArrayLike, pbc: Sequence[bool]):
        self.radii = np.array([contact_radius(s) for s in symbols])
        self.pbc = np.asarray(pbc, bool)
        self.cell = reduced_lattice(spanning_cell(cell, self.pbc), self.pbc)
        self.repeats_A = min(np.linalg.norm(self.cell[self.pbc], axis=1), default=np.inf)

    @staticmethod
    def bonds_from(atoms: Atoms, anchors: Sequence[Anchor]) -> np.ndarray:
        """``(anchors, atoms)``: bonds from what holds each anchor, 0 for that itself,
        as far as two bonds, and :data:`FAR` beyond."""
        bonds = bond_pairs(atoms.get_positions(), atoms.get_chemical_symbols(),
                           atoms.cell[:], atoms.pbc)
        return np.array([_bonds_away(len(atoms), bonds, a.held_by, BONDED_WITHIN + 1)
                         for a in anchors], np.int8).reshape(len(anchors), len(atoms))

    def fits(self, body: Body, poses: np.ndarray, center: np.ndarray, x: np.ndarray,
             there: np.ndarray, bonds_away: np.ndarray, scale: float, *,
             held_at: np.ndarray | None = None) -> np.ndarray:
        """Which of ``poses``, ``(k, atoms, 3)`` about the origin of the body at ``center``,
        come no nearer to an atom at ``x`` that is ``there`` than ``scale`` times the
        sum of radii, nor to their own periodic images.  ``bonds_away``, ``(sites, atoms)``,
        are the bonds from what holds each site to each atom at ``x``, and ``held_at`` where
        that is, from ``center``, which it is near when not given."""
        if scale <= 0.0:
            return np.ones(len(poses), bool)
        index = np.flatnonzero(there)
        reach = float(np.sqrt((poses**2).sum(axis=2).max()))
        cutoff = reach + scale * (body.radii.max() + self.radii.max())
        across = 2.0 * (reach + scale * body.radii.max())
        if self.repeats_A < across:                 # near enough to meet its own image
            cutoff = max(cutoff, across)
        _, j, shift = neighbors_within(np.vstack([x[index], center]), cutoff, cell=self.cell,
                                       pbc=self.pbc, of=[len(index)])
        own = j == len(index)
        clear = np.ones(len(poses), bool)
        for step in shift[own]:                     # one of a step and its opposite
            apart = ((poses[:, :, None] - poses[:, None] - step) ** 2).sum(axis=3)
            clear &= (apart >= (scale * (body.radii[:, None] + body.radii)) ** 2).all(axis=(1, 2))
        j, shift = index[j[~own]], shift[~own]
        if not len(j):
            return clear
        y = x[j] + shift - center
        least = (scale * (body.radii[:, None] + self.radii[j])) ** 2
        if held_at is None:
            held_at = np.zeros((len(bonds_away), 3))
        for row, at in zip(bonds_away, held_at):
            least[body.bonds_away[:, None] + 1 + self._along_bonds(j, y - at, row[j])
                  <= BONDED_WITHIN] = 0.0
        apart = ((poses[:, :, None] - y) ** 2).sum(axis=3)
        return clear & (apart >= least).all(axis=(1, 2))

    @staticmethod
    def _along_bonds(j: np.ndarray, y: np.ndarray, away: np.ndarray) -> np.ndarray:
        """``away`` for the image of each atom that the bonds lead to, the nearest; its
        other images are as far as any stranger."""
        out = away.astype(int)
        for atom in np.unique(j[away < FAR]):
            images = np.flatnonzero(j == atom)
            if len(images) > 1:
                nearest = images[np.linalg.norm(y[images], axis=1).argmin()]
                out[images[images != nearest]] = FAR
        return out
