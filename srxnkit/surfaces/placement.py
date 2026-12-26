"""Where a molecule goes on a slab, and where it ended up.

The sites are :class:`srxnkit.surfaces.sites.Site` records of two
families, grouped into symmetry orbits by the slab's own layer operations:

* top, bridge and hollow positions of the outermost layer
  (:mod:`srxnkit.surfaces.adsorption_sites`), the places a molecule binds
  on a metal, with the surface normal as their direction;
* dangling bonds of a covalent surface
  (:mod:`srxnkit.surfaces.dangling_bonds`), each with the direction of
  the missing bond, tilted from the normal by up to 70 degrees on Si(100)
  and (111).

One starting configuration per orbit covers every symmetry-distinct site,
with its multiplicity recorded.

A molecule is placed with a chosen **binding atom** on the site and the rest
of the molecule pointing away from it along the site's direction: above a
top, bridge or hollow site at a chosen height, at the covalent bond length
along a dangling bond.  An orientation (tilt, azimuth, spin) is measured from
that direction.  What a relaxation does with the start -- slide to another
site, tilt, break apart, leave -- is read back from the relaxed geometry, not
assumed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import covalent_distance, covalent_radius, radii_of
from ..graphs.elements import HYDROGEN_BOND_A
from ..numerics import minimum_image, rotation_onto
from ..symmetry import surface_operations
from .adsorption_sites import find_adsorption_sites
from .sites import Site, as_site

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from ase import Atoms
    from numpy.typing import ArrayLike

    from ..symmetry.operations import SymmetryOperation
    from .orientations import Orientation

__all__ = [
    "HYDROGEN_BOND_A",
    "METAL_SITE_KINDS",
    "SITE_KINDS",
    "nearest_site",
    "place_molecule",
    "slab_sites",
]

#: the places a molecule binds on a metal, found from the outer layer's geometry
METAL_SITE_KINDS = ("top", "bridge", "hollow")
#: every kind :func:`slab_sites` finds; ``dangling`` are the dangling bonds,
#: ``group`` the terminal atoms of surface groups such as the H of a silanol
SITE_KINDS = METAL_SITE_KINDS + ("dangling", "group")
#: a placed molecule atom closer to a surface atom than this fraction of their
#: covalent radii is lifted away, in steps, at most this far, A
CLEARANCE = 0.8
LIFT_STEP_A = 0.1
MAX_LIFT_A = 3.0
#: atoms this close below the highest one are the outer layer, A
OUTER_LAYER_A = 0.5
#: ``height_A="bonded"`` puts no atom lower than this over its site, A
MIN_BONDED_HEIGHT_A = 0.5
_UP = np.array([0.0, 0.0, 1.0])


def slab_sites(slab: Atoms, kinds: Iterable[str] = METAL_SITE_KINDS,
               operations: Iterable[SymmetryOperation] | None = None, *,
               valences: Mapping[str, int] | None = None,
               conformation: str = "staggered", groups: str = "O-H") -> tuple:
    """``(representatives, every site)`` of the slab's upper surface, as
    :class:`~srxnkit.surfaces.sites.Site` records.

    The representatives are one site per symmetry orbit of the given
    ``kinds`` (any of :data:`SITE_KINDS`); every site of the requested
    families in the cell is kept too, to name where a relaxed adsorbate
    ended.  ``operations`` are the slab's layer operations, found when not
    given.  ``valences`` and ``conformation`` go to
    :func:`~srxnkit.surfaces.dangling_bonds.find_dangling_bonds` when
    ``"dangling"`` is asked for.  ``"group"`` sites are the terminal atoms
    of the surface groups ``groups`` (parent-terminal, ``"O-H"`` for
    silanols; :func:`~srxnkit.surfaces.functional_groups.find_groups`),
    pointing from parent to terminal, where a molecule is held by a
    hydrogen bond.  The orbits of the families are numbered apart, so an
    orbit number names one family's orbit.
    """
    unknown = sorted(set(kinds) - set(SITE_KINDS))
    if unknown:
        raise ValueError(f"unknown site kinds {unknown}: choose from {list(SITE_KINDS)}")
    if operations is None:
        operations = surface_operations(slab)
    every = []
    if set(kinds) & set(METAL_SITE_KINDS):
        found = find_adsorption_sites(slab.get_positions(), np.asarray(slab.cell, float),
                                      slab.get_atomic_numbers(), operations=operations)
        every += [as_site(s) for s in found]
    if "dangling" in kinds:
        from .dangling_bonds import find_dangling_bonds
        bonds = find_dangling_bonds(slab, valences=valences, operations=operations,
                                    conformation=conformation)
        offset = 1 + max((s.orbit for s in every), default=-1)
        for bond in bonds:
            site = as_site(bond, slab)
            every.append(Site(site.position, site.label, site.kind, site.direction,
                              site.atom, site.orbit + offset, site.multiplicity))
    if "group" in kinds:
        from .functional_groups import find_groups
        offset = 1 + max((s.orbit for s in every), default=-1)
        for group in find_groups(slab, groups, side="top", operations=operations):
            site = as_site(group, slab)
            every.append(Site(site.position, site.label, site.kind, site.direction,
                              site.atom, site.orbit + offset, site.multiplicity))
    chosen, seen = [], set()
    for site in every:
        if site.kind in kinds and site.orbit not in seen:
            seen.add(site.orbit)
            chosen.append(site)
    if not chosen:
        raise ValueError(f"no {list(kinds)} sites found on this slab")
    return chosen, every


def _contact_distance(slab, site, element, bond_length_A) -> float:
    """How far from a group's terminal atom a binding atom starts: the given
    distance, or a hydrogen bond from an H."""
    if bond_length_A is not None:
        return float(bond_length_A)
    x = slab.get_positions()
    d = np.linalg.norm(minimum_image(x - site.position, np.asarray(slab.cell, float),
                                     slab.get_pbc()), axis=1)
    terminal = slab[int(np.argmin(d))].symbol
    if terminal == "H" and element is not None:
        return HYDROGEN_BOND_A
    raise ValueError(f"site {site.label} ends in {terminal}: give bond_length_A, the "
                     f"distance from it to the binding "
                     f"{'group centroid' if element is None else element}")


def binding_position(slab: Atoms, site: Site, element: str | None, *,
                     height_A: float | str = 2.0,
                     bond_length_A: float | None = None) -> np.ndarray:
    """Where a binding atom of ``element`` starts on ``site``.

    On a group's terminal atom (the H of a silanol): ``bond_length_A`` beyond
    it along the group's bond, :data:`HYDROGEN_BOND_A` from an H when not
    given -- the start of a molecule held by a hydrogen bond.  On a site
    carried by one atom along a bond (a dangling bond): at
    ``bond_length_A`` from that atom along the site's direction, the sum of
    covalent radii when not given.  On a top, bridge or hollow site:
    ``height_A`` above it along the normal, or with ``height_A="bonded"`` at
    the lowest height that leaves the atom the sum of covalent radii from
    every slab atom, ``sqrt(d**2 - r**2)`` over atoms at an in-plane reach
    ``r`` (``bond_length_A`` replaces ``d`` when given) -- higher over
    a top than over a hollow, as a bond would hold it; never below
    :data:`MIN_BONDED_HEIGHT_A`.  ``element`` is ``None`` for the centroid of
    a group bound eta-n, which has no covalent radius: on a dangling bond its
    distance must then be given, and over a metal site a height in A.
    """
    if isinstance(height_A, str) and height_A != "bonded":
        raise ValueError(f"height_A {height_A!r}: a height in A or 'bonded'")
    if site.kind == "group":
        return site.position + _contact_distance(slab, site, element,
                                                 bond_length_A) * site.direction
    if site.kind == "dangling" and site.atom is not None:
        if bond_length_A is None:
            if element is None:
                raise ValueError(
                    f"a group bound eta-n on {site.label} has no covalent bond "
                    f"length: give bond_length_A, the distance from the surface "
                    f"atom to the group's centroid")
            bond_length_A = covalent_distance(slab[site.atom].symbol, element)
        return slab.get_positions()[site.atom] + float(bond_length_A) * site.direction
    if height_A == "bonded":
        if element is None:
            raise ValueError(f"a group bound eta-n on {site.label} has no covalent "
                             f"bond length: give height_A in A")
        height_A = _bonded_height(slab, site, element, bond_length_A)
    return np.asarray(site.position, float) + float(height_A) * site.direction


def _bonded_height(slab, site: Site, element: str, bond_length_A=None) -> float:
    """The lowest height over ``site`` at which ``element`` is no closer than a
    bond length to any atom of the slab: it touches the atoms of the site, or
    one that stands higher beside it, as at the foot of a step."""
    d = minimum_image(slab.get_positions() - np.asarray(site.position, float),
                      slab.cell, slab.pbc)
    symbols = slab.get_chemical_symbols()
    lengths = {s: covalent_distance(s, element) if bond_length_A is None
               else float(bond_length_A) for s in set(symbols)}
    square = np.array([lengths[s] for s in symbols]) ** 2 - d[:, 0] ** 2 - d[:, 1] ** 2
    within = square > 0.0
    touching = d[within, 2] + np.sqrt(square[within])
    return max(MIN_BONDED_HEIGHT_A, float(touching.max(initial=0.0)))


def site_axis(site: Site) -> np.ndarray:
    """The rotation taking +z, the axis of the site frame, onto the site's
    direction (the identity on a top, bridge or hollow site)."""
    return rotation_onto(_UP, site.direction)


def place_molecule(slab: Atoms, molecule: Atoms, site: Any, *,
                   binding: int | Sequence[int] = 0, height_A: float | str = 2.0,
                   bond_length_A: float | None = None,
                   orientation: Orientation | None = None,
                   clearance: float = CLEARANCE) -> Atoms:
    """The slab with the molecule on ``site``; molecule atoms are appended last.

    ``site`` is anything :func:`srxnkit.surfaces.sites.as_site` takes --
    a :class:`~srxnkit.surfaces.sites.Site`, a top, bridge or hollow
    site, a dangling bond.  ``binding`` starts where
    :func:`binding_position` puts it (``height_A`` above a metal site,
    ``bond_length_A`` along a dangling bond); a tuple of indices is a group
    bound eta-n, whose centroid goes there with its plane facing the site
    (:func:`~srxnkit.surfaces.orientations.site_frame`);
    the rest of the molecule points
    along the site's direction, turned by ``orientation``
    (:class:`~srxnkit.surfaces.orientations.Orientation`,
    tilt measured from that direction) when given.  If another molecule atom
    then comes closer to a surface atom than ``clearance`` times their
    covalent radii, the molecule is moved out along the site's direction until
    it does not; the distance is recorded in ``info["lifted_A"]``, whether it
    came clear in ``info["clear"]`` and the site in ``info["site"]``.  The
    slab's constraints are kept, so its frozen layers stay frozen.
    """
    from .orientations import binding_indices, site_frame
    group = binding_indices(binding, len(molecule))
    site = as_site(site, slab)
    x = site_frame(molecule.get_positions(), group,
                   molecule.get_chemical_symbols())
    if orientation is not None:
        x = x @ orientation.rotation().T
    x = x @ site_axis(site).T
    element = molecule[group[0]].symbol if len(group) == 1 else None
    x += binding_position(slab, site, element,
                          height_A=height_A, bond_length_A=bond_length_A)
    others = [i for i in range(len(molecule)) if i not in group]
    symbols = [molecule[i].symbol for i in others]
    lifted = 0.0
    while others and _clash(slab, x[others], symbols, clearance):
        if lifted >= MAX_LIFT_A:
            break
        x += LIFT_STEP_A * site.direction
        lifted += LIFT_STEP_A
    combined = slab_with(slab, molecule, x)
    combined.info["lifted_A"] = round(lifted, 6)
    combined.info["clear"] = bool(not others or not _clash(slab, x[others], symbols,
                                                            clearance))
    combined.info["site"] = site.label
    return combined


def slab_with(slab: Atoms, molecule: Atoms, positions: ArrayLike) -> Atoms:
    """A copy of ``slab`` with ``molecule`` at ``positions`` appended last; the
    slab's constraints are kept."""
    placed = molecule.copy()
    placed.set_constraint()
    placed.set_cell(slab.cell)
    placed.set_pbc(slab.pbc)
    placed.set_positions(positions)
    combined = slab.copy()
    combined.calc = None
    constraints = combined.constraints
    combined.set_constraint()
    combined += placed
    combined.set_constraint(constraints)
    return combined


def _clash(slab, positions, symbols, clearance) -> bool:
    plane = np.asarray(slab.cell, float)[:2, :2]
    slab_x = slab.get_positions()
    slab_r = radii_of(slab.get_atomic_numbers())
    for p, s in zip(positions, symbols):
        d = slab_x - p
        d[:, :2] = minimum_image(d[:, :2], plane, (True, True))
        r = covalent_radius(s)
        if np.any(np.linalg.norm(d, axis=1) < clearance * (slab_r + r)):
            return True
    return False


def nearest_site(sites: Sequence[Site], position: np.ndarray, cell: ArrayLike) -> tuple:
    """``(site, in-plane distance)`` of the site closest to ``position``."""
    plane = np.asarray(cell, float)[:2, :2]
    best, best_d = None, np.inf
    for site in sites:
        d = np.asarray(position[:2], float) - site.position[:2]
        dist = float(np.linalg.norm(minimum_image(d, plane, (True, True))))
        if dist < best_d:
            best, best_d = site, dist
    return best, best_d
