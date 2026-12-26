"""Does a molecule fit on a site, beside everything that is already there.

A site is an :class:`Anchor`: the atom that holds what binds there, the direction
of that bond, and the atom that leaves when something binds (the H of a silanol).
A molecule is a rigid :class:`Body`, its binding atom at the origin and the rest
along +z.  :func:`random_turns` draws how it stands, from a continuous
distribution, and :meth:`Surroundings.fits` says which of those keep every pair of
atoms apart by a scale times their van der Waals radii
(:func:`~srxnkit.graphs.contacts.contact_radius`), periodic images included.

Atoms joined by one or two bonds, across the bond to the site too, are never a
contact.  Nothing here needs the sites to repeat: they are looked at one by one.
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
    rotation_onto,
    spanning_cell,
)
from .functional_groups import ReactiveGroup
from .orientations import site_frame
from .placement import binding_position
from .sites import as_site

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

    from .sites import Site

__all__ = ["Anchor", "Body", "Surroundings", "anchors_of", "random_turns"]

#: more bonds away than any pair that is let come near
FAR = 9
#: bonds between two atoms up to which they are no contact
BONDED_WITHIN = 2
_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True, eq=False)
class Anchor:
    """A site as something binds to it.

    ``site`` -- the place; ``parent`` -- the atom the bond is to, or ``None`` over a
    top, bridge or hollow; ``terminal`` -- the atom that leaves when something binds,
    if one does; ``held_by`` -- the atoms the binding atom touches; ``axis`` -- the
    rotation of +z onto the direction of the bond.
    """

    site: Site
    parent: int | None
    terminal: int | None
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
        site, terminal = as_site(given, atoms), None
        if isinstance(given, ReactiveGroup):
            terminal = given.terminal
        elif site.kind == "group":
            away = np.linalg.norm(minimum_image(x - site.position, cell, pbc), axis=1)
            terminal = int(away.argmin())
            if away[terminal] > 0.1:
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
        out.append(Anchor(site, None if site.atom is None else int(site.atom), terminal,
                          held_by, rotation_onto(_UP, site.direction)))
    leaving = [a.terminal for a in out if a.terminal is not None]
    if len(set(leaving)) < len(leaving):
        raise ValueError("two sites end in the same atom")
    return out


@dataclass(frozen=True, eq=False)
class Body:
    """A rigid molecule to put on a site; made by :meth:`of`.

    ``x`` -- the binding atom at the origin, the outward axis along +z; ``radii`` --
    of van der Waals; ``bonds_away`` -- from the binding atom, by atom.
    """

    symbols: tuple
    x: np.ndarray
    binding: int
    radii: np.ndarray = field(repr=False)
    bonds_away: np.ndarray = field(repr=False)

    @classmethod
    def of(cls, molecule: Atoms, binding: int = 0,
           axis: ArrayLike | None = None) -> Body:
        """From an ASE ``Atoms`` bound by atom ``binding``.  ``axis`` is the direction in
        the molecule that points away from the surface; by default the one along
        which the rest of the molecule lies from that atom."""
        symbols, x = molecule.get_chemical_symbols(), molecule.get_positions()
        if isinstance(binding, bool) or not 0 <= binding < len(x):
            raise ValueError(f"binding must be an atom of the {len(x)}, not {binding!r}")
        if axis is None:
            x = site_frame(x, binding, symbols)
        else:
            x = (x - x[binding]) @ rotation_onto(np.asarray(axis, float), _UP).T
        return cls(tuple(symbols), x, int(binding),
                   np.array([contact_radius(s) for s in symbols]),
                   _bonds_away(len(x), bond_pairs(x, symbols), [binding]))

    @property
    def reach(self) -> float:
        """How far its outermost atom is from the binding atom, A."""
        return float(np.linalg.norm(self.x, axis=1).max())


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
             there: np.ndarray, bonds_away: np.ndarray, scale: float) -> np.ndarray:
        """Which of ``poses``, ``(k, atoms, 3)`` about the binding atom at ``center``,
        come no nearer to an atom at ``x`` that is ``there`` than ``scale`` times the
        sum of radii, nor to their own periodic images.  ``bonds_away`` are the bonds
        from what holds the site to each atom at ``x``."""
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
        least[body.bonds_away[:, None] + 1 + self._along_bonds(j, y, bonds_away[j])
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
