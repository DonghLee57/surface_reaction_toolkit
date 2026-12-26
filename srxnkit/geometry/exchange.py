"""The structures of one ligand exchange, built before anything is relaxed.

A protonolysis-type exchange -- the step of most thermal ALD half-reactions --
takes a ligand ``L`` off a metal center ``M`` and the terminal atom ``H`` off
a surface group ``A-H``, and makes ``M-A`` on the surface and ``L-H`` in the
gas:

    ||-A-H + M(L)n   ->   ||-A-M(L)(n-1) + L-H(g)

TMA on a hydroxyl (``L = CH3``, ``A-H = O-H``, by-product CH4), a metal
chloride (HCl), an alkylamide (an amine) are all this step.  Built here:

* the **ligands** of a molecule around its center: the connected pieces left
  when the center is taken out, each with the atom that was bound to it;
* the **product**: the reactant with the ligand and the group's terminal atom
  removed, the metal fragment moved onto the parent if it is not already
  bound to it;
* the **end of the band**: the same atoms as the reactant -- a band needs
  them -- with the terminal atom put on the ligand's binding atom where the
  metal was, and the new by-product lifted off the surface.

Relaxations decide what these guesses become; a caller checks that the
product is bound and the by-product intact before using either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    bond_pairs,
    bonded_neighbors,
    covalent_distance,
    ligands_around,
    molecule_bonds,
)
from ..graphs.elements import electronegativity
from ..numerics import minimum_image
from ..reactions import hill_formula

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = [
    "LIFT_A",
    "Ligand",
    "band_end_structure",
    "ligands",
    "molecule_center",
    "product_structure",
]

#: how far the by-product is lifted off the surface at the band's end, A
LIFT_A = 2.5


@dataclass
class Ligand:
    """A ligand of a molecule: its atoms and the one that binds."""

    atoms: list          # indices in the structure
    binding: int         # the ligand atom bound to the center
    formula: str


def molecule_center(molecule: Atoms, center: int | None = None) -> int:
    """The center: the given index, else the least electronegative atom bound
    to two or more others -- the metal of a metal-organic or halide
    precursor, the silicon of a silane (not the carbon of a methyl, which has
    more bonds than the aluminum of TMA); ties go to more bonds, then mass."""
    if center is not None:
        return int(center)
    symbols = molecule.get_chemical_symbols()
    bonds = molecule_bonds(molecule)
    degree = [0] * len(molecule)
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1
    masses = molecule.get_masses()
    candidates = ([i for i in range(len(molecule)) if degree[i] >= 2]
                  or list(range(len(molecule))))
    return int(min(candidates, key=lambda i: (electronegativity(symbols[i]),
                                              -degree[i], -masses[i])))


def ligands(positions: ArrayLike, symbols: Sequence[str], center: int, offset: int = 0,
            *, cell: ArrayLike | None = None,
            pbc: Sequence[bool] = (False, False, False)) -> list:
    """The ligands around ``center`` of a molecule whose atoms are
    ``positions``/``symbols``; indices are shifted by ``offset`` (where the
    molecule starts in a larger structure).  ``cell`` and ``pbc`` are those of
    the structure the positions come from, so that a molecule lying across
    its boundary keeps its bonds."""
    bonds = bond_pairs(positions, symbols, cell, pbc)
    neighbors = bonded_neighbors(range(len(symbols)), bonds)
    return [Ligand(atoms=[offset + k for k in sorted(piece)], binding=offset + start,
                   formula=hill_formula(symbols[k] for k in piece))
            for start, piece in ligands_around(center, neighbors)]


def _shortest(d, atoms) -> np.ndarray:
    """The shortest periodic image of ``d`` in the cell of ``atoms``."""
    return minimum_image(d, np.asarray(atoms.cell.complete()), atoms.pbc)


def _move_fragment_onto(x, atoms, center, fragment, parent):
    """Move ``fragment`` (the center and its remaining ligands) rigidly so the
    center sits one bond length from the nearest image of ``parent``, on its
    current side."""
    symbols = atoms.get_chemical_symbols()
    d = _shortest(x[center] - x[parent], atoms)
    target = covalent_distance(symbols[center], symbols[parent])
    dist = float(np.linalg.norm(d))
    if dist <= 1.2 * target:
        return x
    x = x.copy()
    x[fragment] += d * (target / dist - 1.0)
    return x


def product_structure(atoms: Atoms, center: int, ligand: Ligand, parent: int,
                      terminal: int, molecule_atoms: Iterable[int]) -> tuple:
    """The reactant without ``ligand`` and ``terminal``, the metal fragment on
    ``parent``; returns ``(product, kept)`` with ``kept`` the old index of each
    atom of the product."""
    gone = set(ligand.atoms) | {terminal}
    fragment = [i for i in molecule_atoms if i not in gone]
    x = _move_fragment_onto(atoms.get_positions(), atoms, center, fragment, parent)
    kept = [i for i in range(len(atoms)) if i not in gone]
    product = atoms.copy()
    product.set_positions(x)
    product.calc = None
    del product[sorted(gone)]
    return product, kept


def band_end_structure(atoms: Atoms, center: int, ligand: Ligand, parent: int,
                       terminal: int, molecule_atoms: Iterable[int]) -> Atoms:
    """The reactant's atoms after the exchange: the terminal atom on the
    ligand's binding atom, where the center was, the new molecule lifted off;
    the metal fragment on the parent."""
    x = atoms.get_positions().copy()
    symbols = atoms.get_chemical_symbols()
    b = ligand.binding
    u = _shortest(x[center] - x[b], atoms)
    away = -u
    u = u / np.linalg.norm(u)
    onto = x[b] + u * covalent_distance(symbols[b], symbols[terminal])
    # to the nearest image, so that a band does not take it across the cell;
    # the by-product is whole up to a lattice vector
    x[terminal] += _shortest(onto - x[terminal], atoms)
    away[2] = 0.0
    n = np.linalg.norm(away)
    lift = np.array([0.0, 0.0, LIFT_A]) + (away / n if n > 1e-6 else 0.0)
    moved = list(ligand.atoms) + [terminal]
    x[moved] += lift
    fragment = [i for i in molecule_atoms if i not in set(ligand.atoms)]
    x = _move_fragment_onto(x, atoms, center, fragment, parent)
    out = atoms.copy()
    out.calc = None
    out.set_positions(x)
    return out
