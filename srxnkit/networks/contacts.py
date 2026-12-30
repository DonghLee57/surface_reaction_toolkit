"""Spatial proximity, touching-ligand reach, and lattice placement checks.

Used by :mod:`.from_structures` when building surface reaction networks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..geometry.state_structures import has_place
from ..graphs.bonds import connected_pieces, reached_atoms
from ..graphs.elements import is_metal, van_der_waals_radius
from ..numerics import minimum_image
from ..reactions.states import TouchingAtoms
from ..validation.verdicts import Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms

    from ..reactions import NetworkState

__all__ = [
    "Placeable",
    "proximity_pairs",
    "touching_atoms",
]


def proximity_pairs(atoms: Atoms, ids: Iterable[int], cutoff_A: float) -> list:
    """Pairs of ``ids`` (indices of ``atoms``) within ``cutoff_A`` of each
    other at the shortest periodic image."""
    ids = sorted(int(i) for i in ids)
    if len(ids) < 2:
        return []
    x = atoms.get_positions()[ids]
    d = minimum_image(x[None, :, :] - x[:, None, :], np.asarray(atoms.get_cell()),
                      atoms.get_pbc())
    r = np.linalg.norm(d, axis=-1)
    return [(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))
            if r[a, b] <= cutoff_A]


def _turning_branches(piece: set, holding: set, neighbors) -> dict:
    """``{atom: the atom it turns about}`` in a ``piece`` that several atoms, ``holding``,
    tie to the rest.  A branch is what comes off when one bond is cut, with none of
    ``holding`` in it; it turns about its end of that bond.  Of branches one inside the other
    the largest counts."""
    inside = {i: neighbors[i] & piece for i in piece}
    branches = []
    for a in piece:
        for b in inside[a] - holding:
            branch = reached_atoms(b, inside, blocked=(a,))
            if not branch & holding and inside[a] & branch == {b}:
                branches.append((len(branch), b, branch))
    return {i: b for _, b, branch in sorted(branches, key=lambda v: v[:2]) for i in branch}


def touching_atoms(slab: Atoms, root: NetworkState, ids: Iterable[int], *,
                   slack_A: float = 0.0) -> TouchingAtoms:
    """Which of ``ids`` -- ligands and surface groups of ``slab``, whose bonds ``root`` has --
    reach each other as each piece turns about the atom that holds it.

    A piece is what ``ids`` are joined into without the metals.  An atom ``i`` of one that a
    single atom ``p`` ties to the rest gets as far from ``p`` as it is now, so ``i`` and ``j``
    touch when their ``p`` are no farther apart than those two lengths and the two van der
    Waals radii, plus ``slack_A`` (angstrom, non-negative, for anchor flexing in a
    transition state).  Which way a ligand happens to point does not matter, and nothing is
    left to choose.  A piece tied at several atoms does not turn, but what hangs from it by
    one bond does, about the atom that this bond ends at (:func:`_turning_branches`); its
    other atoms reach from where they are.  Metals, elements without a radius, and pieces
    tied to nothing are left out."""
    if slack_A < 0.0 or not np.isfinite(slack_A):
        raise ValueError(f"slack_A must be finite and non-negative, not {slack_A}")
    ids = {int(i) for i in ids if not is_metal(root.symbols[int(i)])}
    pivot, held_by = {}, {}
    for piece in connected_pieces(sorted(ids), [b for b in root.bonds if ids.issuperset(b)]):
        piece = set(piece)
        holding = {i for i in piece if root.neighbors[i] - piece}
        if not holding:
            continue
        pivot |= (dict.fromkeys(piece, min(holding)) if len(holding) == 1 else
                  {i: i for i in piece} | _turning_branches(piece, holding, root.neighbors))
        held_by |= dict.fromkeys(piece, frozenset(b for b in root.bonds if piece & set(b)))
    radius = {}
    for s in {root.symbols[i] for i in pivot}:
        try:
            radius[s] = van_der_waals_radius(s)
        except ValueError:
            continue
    atoms = sorted(i for i in pivot if root.symbols[i] in radius)
    if len(atoms) < 2:
        return TouchingAtoms({}, {})
    x, cell, pbc = slab.get_positions(), np.asarray(slab.get_cell()), slab.get_pbc()
    at = x[[pivot[i] for i in atoms]]
    span = (np.linalg.norm(minimum_image(x[atoms] - at, cell, pbc), axis=-1)
            + [radius[root.symbols[i]] for i in atoms])
    apart = np.linalg.norm(minimum_image(at[None] - at[:, None], cell, pbc), axis=-1)
    near = apart <= span[:, None] + span[None] + float(slack_A)
    np.fill_diagonal(near, False)
    return TouchingAtoms({i: frozenset(atoms[b] for b in np.flatnonzero(near[a]))
                          for a, i in enumerate(atoms)}, held_by)


class Placeable:
    """Whether every atom of a state that several atoms of the lattice hold has a place among
    them, where they are in the slab: ``valid`` of :func:`~.enumeration.enumerate_network`.

    Only atoms with two or more bonds in the slab count.  One held by a single bond, a
    silanol's oxygen, turns about it, and where it will be is not known."""

    def __init__(self, slab: Atoms, root: NetworkState, framework: Iterable[int],
                 metal_bonds: bool = False) -> None:
        """Prepare rigid-lattice coordinates and cache for placement queries."""
        self.x, self.symbols = slab.get_positions(), slab.get_chemical_symbols()
        self.cell, self.pbc = np.asarray(slab.get_cell()), np.asarray(slab.get_pbc(), bool)
        self.framework, self.metal_bonds = frozenset(framework), metal_bonds
        self.rigid = {i for i in framework if len(root.neighbors[i] & self.framework) >= 2}
        self.known: dict = {}

    def __call__(self, state: NetworkState) -> bool:
        """Return whether every multi-anchored non-framework atom in ``state`` fits."""
        good = True
        for i, s in state.atoms:
            if i in self.framework:
                continue
            on = sorted(state.neighbors[i] & self.rigid)
            if not self.metal_bonds and is_metal(s):
                on = [j for j in on if not is_metal(self.symbols[j])]
            if len(on) > 1:
                bonded = frozenset(state.neighbors[i] & self.framework)
                good &= self._place(s, tuple(on), bonded)
        return good

    def _place(self, symbol: str, on: tuple, bonded: frozenset) -> bool:
        key = symbol, on, bonded
        if key not in self.known:
            others = [j for j in sorted(self.rigid - bonded) if self.metal_bonds
                      or not (is_metal(symbol) and is_metal(self.symbols[j]))]
            self.known[key] = has_place(
                np.vstack([self.x, self.x[on[0]]]), [*self.symbols, symbol], len(self.x),
                list(on), others, self.cell, self.pbc)
        return self.known[key]

    def verdict(self) -> Verdict:
        """``network.placeable``: which sets of lattice atoms hold none."""
        none = sorted({(s, on) for (s, on, _), fits in self.known.items() if not fits})
        named = [f"{s} on " + ", ".join(f"{self.symbols[j]}{j}" for j in on) for s, on in none]
        return Verdict(
            "network.placeable", Severity.INFO if none else Severity.PASS,
            "states with an atom bonded to lattice atoms that no one place reaches are left out",
            float(len(none)), "recorded, not judged",
            "; ".join(named[:12]) + (f"; {len(named) - 12} more" if len(named) > 12 else ""),
            blind_to="a surface that reconstructs: the lattice atoms are where the slab has them")
