"""Reactive groups on a surface: hydroxyls, amines, hydrides, by bonds, by symmetry.

On a hydroxylated oxide or an aminated nitride the sites a precursor reacts
with are not the top, bridge and hollow positions of a metal layer
(:mod:`.adsorption_sites`) but bonded groups: an O-H, an N-H, an Si-H.  A group
is named by its two elements, ``"O-H"`` -- the **parent** bound to the
surface, then the **terminal** atom a ligand exchange removes -- and found from
the bonds, covalent radii times ``scale``, among the atoms on the chosen side
of the slab.

Given the slab's :func:`srxnkit.symmetry.layer_operations`, whose permutations say
where every atom goes, groups that an operation maps onto one another are one
orbit: one calculation per orbit, the multiplicity counting the copies per
cell.  On a rough surface -- a glass, a cut through a network -- a group can
sit in a valley under other atoms: :func:`group_clearance_A` measures how
open the way out of the surface is above each one.  Nothing here knows an
oxide: any pair of elements, any surface.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import BOND_SCALE, bond_pairs, bonded_neighbors, covalent_distance
from ..graphs.roles import AtomRole, read_roles
from ..numerics import check_positions, minimum_image

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation

__all__ = ["ReactiveGroup", "find_groups", "find_ligands", "group_clearance_A",
           "group_density_per_nm2", "middle_height_A"]


@dataclass
class ReactiveGroup:
    """One group on a surface: the atom that holds it, the one that ends it, its orbit."""

    parent: int          # index of the atom bound to the surface (the O of O-H)
    terminal: int        # index of the atom an exchange removes (the H)
    label: str           # "O-H#1": pattern and orbit
    orbit: int
    multiplicity: int    # groups of this orbit per cell
    rest: tuple = ()     # further atoms that go with the terminal (the H of a methyl)


def _parse(pattern: str) -> tuple:
    parts = [p.strip() for p in pattern.split("-")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"group pattern {pattern!r}: give two elements, "
                         "parent first, as 'O-H'")
    return parts[0], parts[1]


def middle_height_A(atoms: Atoms) -> float:
    """The height that parts the two sides of a slab: the mean over its atoms, without
    what the roles kept with it say is no part of the solid.  A layer of inhibitor would
    lift the mean above the groups under it."""
    z = atoms.get_positions()[:, 2]
    try:
        roles = read_roles(atoms)
    except ValueError:                                  # of another structure
        roles = None
    solid = [] if roles is None else sorted(roles.of(AtomRole.SUBSTRATE,
                                                     AtomRole.REACTIVE_GROUP))
    return float(z[solid].mean() if solid else z.mean())


def find_groups(atoms: Atoms, pattern: str = "O-H", *, side: str = "top",
                operations: Iterable[SymmetryOperation] | None = None,
                scale: float = BOND_SCALE) -> list:
    """The groups ``pattern`` on the ``side`` (``"top"``, ``"bottom"`` or
    ``"both"``) of a slab, with their symmetry orbits.

    ``operations`` -- the slab's layer operations -- are found from the slab
    when not given (:func:`srxnkit.symmetry.surface_operations`); ``()``
    makes each group its own orbit, for a caller that only counts them.
    A side is what lies beyond the mean height of the atoms, those of the solid
    alone when the slab carries roles (:func:`~srxnkit.graphs.roles.read_roles`).

    A terminal atom bonded to two parents -- a bridging hydrogen -- belongs to
    the nearer one; a parent carrying two terminals is two groups.
    """
    parent_el, terminal_el = _parse(pattern)
    if side not in ("top", "bottom", "both"):
        raise ValueError("side must be top, bottom or both")
    symbols = atoms.get_chemical_symbols()
    x = check_positions(atoms.get_positions())
    cell = np.asarray(atoms.cell, float)
    pbc = np.asarray(atoms.pbc, bool)
    mid = middle_height_A(atoms)
    longest = scale * covalent_distance(parent_el, terminal_el)
    parents = np.array([i for i, s in enumerate(symbols) if s == parent_el], int)
    pairs = []
    for t, s in enumerate(symbols):
        if s != terminal_el:
            continue
        if side == "top" and x[t, 2] <= mid or side == "bottom" and x[t, 2] >= mid:
            continue
        near = parents[parents != t]
        dist = np.linalg.norm(minimum_image(x[t] - x[near], cell, pbc), axis=1)
        dist[dist >= longest] = np.inf
        if len(near) and np.isfinite(dist.min()):
            pairs.append((int(near[dist.argmin()]), t))
    pairs.sort()
    orbit = list(range(len(pairs)))
    if operations is None and pairs:
        from ..symmetry import surface_operations
        operations = surface_operations(atoms)
    if operations:
        index = {p: k for k, p in enumerate(pairs)}
        for k, (a, t) in enumerate(pairs):
            for op in operations:
                image = (int(op.permutation[a]), int(op.permutation[t]))
                j = index.get(image)
                if j is not None and orbit[j] != orbit[k]:
                    old, new = max(orbit[j], orbit[k]), min(orbit[j], orbit[k])
                    orbit = [new if o == old else o for o in orbit]
    names = {o: n + 1 for n, o in enumerate(sorted(set(orbit)))}
    counts = {o: orbit.count(o) for o in set(orbit)}
    return [ReactiveGroup(parent=a, terminal=t, label=f"{pattern}#{names[o]}",
                          orbit=names[o], multiplicity=counts[o])
            for (a, t), o in zip(pairs, orbit)]


def find_ligands(atoms: Atoms, pattern: str, *, side: str = "top",
                 scale: float = BOND_SCALE) -> list:
    """The ligands ``pattern`` of a surface, ``"Al-C"`` for what an aluminum holds by a
    carbon: groups that end in a whole piece, ``rest`` its other atoms.

    What is held at two places is none: the oxygen between two metals, or a hydrogen
    between two oxygens.  Nor is a piece with an atom of the solid, when the slab
    carries roles.  Each ligand is its own orbit.
    """
    roles = read_roles(atoms)
    solid = frozenset() if roles is None else roles.of(AtomRole.SUBSTRATE)
    near = bonded_neighbors(range(len(atoms)), bond_pairs(
        atoms.get_positions(), atoms.get_chemical_symbols(), atoms.cell[:], atoms.pbc,
        scale=scale))
    out = []
    for group in find_groups(atoms, pattern, side=side, operations=(), scale=scale):
        piece, shell, limit = {group.terminal}, [group.terminal], len(atoms) // 2
        while shell and group.parent not in piece and len(piece) <= limit:
            shell = [j for i in shell for j in near[i]
                     if j not in piece and (i, j) != (group.terminal, group.parent)]
            piece |= set(shell)
        if group.parent in piece or len(piece) > limit or piece & solid:
            continue                                    # held twice, or the solid itself
        out.append(replace(group, label=f"{pattern}#{len(out) + 1}", orbit=len(out) + 1,
                           rest=tuple(sorted(piece - {group.terminal}))))
    return out


def group_density_per_nm2(n_groups: int, atoms: Atoms) -> float:
    """Groups per nm^2 of the cell's in-plane area."""
    cell = np.asarray(atoms.cell, float)
    area_A2 = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    return n_groups / (area_A2 * 1e-2)


def group_clearance_A(atoms: Atoms, groups: Iterable[ReactiveGroup], *,
                      side: str = "top") -> np.ndarray:
    """Per group, the radius of the open channel above it: the smallest
    in-plane distance from its parent to an atom further out than the parent
    on ``side`` (``"top"``: higher, ``"bottom"``: lower), the group's own two
    atoms aside; ``inf`` when nothing lies further out.

    A molecule that reaches the group comes down that channel, so a group
    whose clearance is smaller than the reaching atom's van der Waals radius
    is buried: on a flat crystal every group is open, on a glass a group in
    a valley under other atoms is not.
    """
    if side not in ("top", "bottom"):
        raise ValueError("side must be top or bottom")
    x = atoms.get_positions()
    cell = np.asarray(atoms.cell, float)
    sign = 1.0 if side == "top" else -1.0
    out = np.full(len(groups), np.inf)
    for k, g in enumerate(groups):
        out_of = sign * (x[:, 2] - x[g.parent, 2]) > 0.0
        out_of[[g.parent, g.terminal]] = False
        if out_of.any():
            d = minimum_image(x[out_of, :2] - x[g.parent, :2], cell[:2, :2], (True, True))
            out[k] = float(np.linalg.norm(d, axis=1).min())
    return out
