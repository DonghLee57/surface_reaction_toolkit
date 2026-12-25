"""An ASE structure as an objective over its active atoms.

The algorithms in :mod:`srxnkit.saddles` and :mod:`srxnkit.paths` see a flat
coordinate vector; this is where that vector comes from and goes back to.  Which atoms move is decided
here, once: an explicit ``active`` list, else every atom an ASE ``FixAtoms``
constraint leaves free, else all of them.  Frozen atoms stay where they are and
are never in ``x``, so a search cannot move them even by a projection error.

**What may move rigidly** is also decided here, from the structure:

=================================  =================  ===============
structure                          rigid motion        zero modes
=================================  =================  ===============
all atoms free, no periodicity     translations +      6 (5 if linear)
                                   rotations
all atoms free, periodic           translations        3
some atoms frozen                  none                0
=================================  =================  ===============

A molecule in a periodic box with vacuum around it is the case the table gets
wrong -- its rotations are free too -- so ``rigid`` can be given explicitly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import connected_pieces, molecule_bonds
from ..graphs.relabeling import whole_piece
from ..numerics import check_positions, kabsch_align, minimum_image
from ..saddles.objective import RIGID_KINDS, rigid_basis

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = [
    "AtomsObjective",
    "largest_displacement",
    "permuted_onto",
    "resolve_active",
    "rigid_kind",
    "unwrap_to",
    "zero_modes",
]


def resolve_active(atoms: Atoms, active: Iterable[int] | None = None) -> np.ndarray:
    """The indices that move, sorted."""
    n = len(atoms)
    if active is not None:
        index = np.unique(np.asarray(active, int))
        if index.size == 0 or index.min() < 0 or index.max() >= n:
            raise ValueError(f"active atoms must be indices in [0, {n})")
        return index
    fixed = set()
    for constraint in getattr(atoms, "constraints", []) or []:
        if type(constraint).__name__ == "FixAtoms":
            fixed.update(int(i) for i in constraint.get_indices())
    index = np.array([i for i in range(n) if i not in fixed], int)
    if index.size == 0:
        raise ValueError("every atom is fixed: there is nothing to move")
    return index


def rigid_kind(atoms: Atoms, active: Iterable[int], rigid: str = "auto") -> str:
    """Which rigid motions cost nothing: ``rigid`` as given, or, for
    ``"auto"``, none with atoms held, translations in a periodic cell, and all
    of a free molecule."""
    if rigid != "auto":
        if rigid not in RIGID_KINDS:
            raise ValueError(f"rigid must be auto or one of {list(RIGID_KINDS)}")
        return rigid
    if len(active) < len(atoms):
        return "none"
    return "translations" if any(atoms.pbc) else "all"


def zero_modes(atoms: Atoms, active: Iterable[int], rigid: str) -> int:
    """How many zero modes the vibrational analysis should expect."""
    positions = atoms.get_positions()[np.asarray(active, int)]
    return int(rigid_basis(positions.ravel(), rigid).shape[0])


class AtomsObjective:
    """``x -> (energy, forces)`` over the active atoms of a private copy.

    The caller's atoms object is never moved: the objective works on its own
    copy, so a search that fails half-way leaves nothing displaced behind.
    """

    def __init__(self, atoms, calculator=None, active=None):
        check_positions(atoms.get_positions())
        self.atoms = atoms.copy()
        self.atoms.set_constraint()
        calc = calculator if calculator is not None else atoms.calc
        if calc is None:
            raise ValueError("no calculator: pass one, or attach it to the atoms")
        self.atoms.calc = calc
        self.active = resolve_active(atoms, active)
        self.reference = atoms.get_positions().copy()

    @property
    def natoms(self) -> int:
        """Of the whole structure, not only the active atoms."""
        return len(self.atoms)

    def x0(self) -> np.ndarray:
        """The active coordinates of the structure given, flat."""
        return self.reference[self.active].ravel().copy()

    def x_of(self, atoms: Atoms) -> np.ndarray:
        """The active coordinates of ``atoms``, flat."""
        return atoms.get_positions()[self.active].ravel().copy()

    def positions(self, x: np.ndarray) -> np.ndarray:
        """All positions, ``(natoms, 3)``, with the active atoms at ``x``."""
        positions = self.reference.copy()
        positions[self.active] = np.asarray(x, float).reshape(-1, 3)
        return positions

    def __call__(self, x):
        self.atoms.set_positions(self.positions(x))
        energy = float(self.atoms.get_potential_energy())
        forces = np.asarray(self.atoms.get_forces(), float)[self.active]
        return energy, forces.ravel()

    def structure(self, x: np.ndarray, info: dict | None = None) -> Atoms:
        """A calculator-free copy at ``x``, with the original constraints."""
        out = self.atoms.copy()
        out.calc = None
        out.set_positions(self.positions(x))
        # only scalar metadata survives: extended XYZ cannot hold the rest
        out.info = {key: value for key, value in out.info.items()
                    if isinstance(value, (str, int, float, bool))}
        frozen = sorted(set(range(self.natoms)) - set(self.active.tolist()))
        if frozen:
            from ase.constraints import FixAtoms
            out.set_constraint(FixAtoms(indices=frozen))
        if info:
            out.info.update(info)
        return out


def unwrap_to(reference: Atoms, atoms: Atoms,
              molecule: Iterable[int] = ()) -> np.ndarray:
    """``atoms``' positions moved by lattice vectors to sit nearest ``reference``.

    A band interpolates Cartesian positions, so an atom that crossed a periodic
    boundary between the endpoints would otherwise be dragged across the whole
    cell.

    Each atom takes its own nearest image, except that ``molecule`` atoms
    (adsorbate, not substrate) bonded to each other in both structures move by
    the same lattice vector: in a cell not much wider than the molecule's
    motion the nearest images of its atoms can differ, and it would be torn.
    """
    if len(reference) != len(atoms):
        raise ValueError("the endpoints have different numbers of atoms")
    if list(reference.get_chemical_symbols()) != list(atoms.get_chemical_symbols()):
        raise ValueError("the endpoints list different species in some position; "
                         "the atoms must be in the same order")
    a = reference.get_positions()
    b = atoms.get_positions()
    delta = b - a
    pbc = np.asarray(reference.pbc, bool)
    if pbc.any():
        cell = np.asarray(reference.cell, float)
        delta = minimum_image(delta, cell, pbc)
        molecule = [int(i) for i in molecule]

        def bonds(structure):
            return {tuple(sorted((molecule[i], molecule[j])))
                    for i, j in molecule_bonds(structure, molecule)}
        shared = bonds(reference) & bonds(atoms) if len(molecule) > 1 else set()
        for piece in connected_pieces(molecule, shared):
            start, stop = (whole_piece(x, piece, shared, cell, pbc) for x in (a, b))
            if start is None or stop is None:
                continue
            moved = stop - start
            if np.ptp(delta[piece] - moved, axis=0).max() > 1.0e-6:
                center = moved.mean(axis=0)
                delta[piece] = moved + minimum_image(center, cell, pbc) - center
    return a + delta


def largest_displacement(reference: np.ndarray, atoms_positions: np.ndarray,
                         cell: ArrayLike | None = None,
                         pbc: Sequence[bool] | None = None,
                         align: bool = False) -> float:
    """The largest single-atom distance between two configurations, A."""
    a = np.asarray(reference, float).reshape(-1, 3)
    b = np.asarray(atoms_positions, float).reshape(-1, 3)
    if align:
        b = kabsch_align(a, b)
    delta = b - a
    if cell is not None and pbc is not None and np.any(pbc):
        delta = minimum_image(delta, np.asarray(cell, float), np.asarray(pbc, bool))
    return float(np.linalg.norm(delta, axis=1).max())


def permuted_onto(reference: np.ndarray, candidate: np.ndarray, symbols: Sequence[str],
                  cell: ArrayLike | None = None, pbc: Sequence[bool] | None = None, *,
                  preserve_bonding: bool = True) -> np.ndarray:
    """``candidate`` with its like atoms reordered to lie nearest ``reference``.

    Both are ``(n, 3)`` positions of the same atoms, ``symbols`` their
    elements. Within each element the assignment minimizes the sum of
    squared distances (Hungarian algorithm), measured across periodic
    boundaries when ``cell`` and ``pbc`` are given. Two structures that
    differ only by atoms of one element trading places -- an adatom that
    exchanges with a surface atom -- then compare as the same structure.

    The nearest assignment knows positions, not bonds. In a molecule it can
    hand a hydrogen of one methyl group to another, because a rotated methyl
    puts the other group's hydrogen closer. The relabeled structure then
    differs from ``reference`` in bonds that no reaction broke, and a band
    built between them has to break and make every one of them. With
    ``preserve_bonding`` an element's reordering is kept only when it does
    not raise the number of bonds between unlike atoms
    (:func:`~srxnkit.graphs.bonds.bond_pairs`) that differ from
    ``reference``. Bonds between like atoms are left out of the count: in an
    elemental lattice they change with every exchange of two labels, and
    there the labels carry no chemistry. A reshuffle of hydrogens over carbon
    atoms raises the count and is not kept; an Al adatom trading places with
    a surface Al atom leaves it at zero and is.
    """
    from scipy.optimize import linear_sum_assignment

    from ..graphs.bonds import bond_pairs
    a = np.asarray(reference, float).reshape(-1, 3)
    b = np.asarray(candidate, float).reshape(-1, 3)
    symbols = np.asarray(symbols)
    periodic = cell is not None and pbc is not None and np.any(pbc)
    axes = np.asarray(pbc, bool) if periodic else (False, False, False)

    def bonds(x):
        return {(i, j) for i, j in bond_pairs(x, symbols, cell if periodic else None, axes)
                if symbols[i] != symbols[j]}

    reference_bonds = bonds(a) if preserve_bonding else None
    out = b.copy()
    changed = len(reference_bonds ^ bonds(out)) if preserve_bonding else 0
    for element in np.unique(symbols):
        idx = np.flatnonzero(symbols == element)
        if idx.size < 2:
            continue
        delta = out[idx][None, :, :] - a[idx][:, None, :]
        if periodic:
            delta = minimum_image(delta, np.asarray(cell, float), np.asarray(pbc, bool))
        rows, cols = linear_sum_assignment(np.einsum("ijk,ijk->ij", delta, delta))
        trial = out.copy()
        trial[idx[rows]] = out[idx[cols]]
        if preserve_bonding:
            now = len(reference_bonds ^ bonds(trial))
            if now > changed:
                continue
            changed = now
        out = trial
    return out
