"""How the minima a saddle leads to are related to the two ends that were given.

A descent that misses the end it was meant for has often reached the same state
somewhere else: the mirror image of it, or a fragment on the next site.  Or it stopped
in an intermediate, or the saddle is of another reaction.  The positions reached tell
these apart, without a force call:

``"same"``
    what the descent is said to have reached (:func:`~srxnkit.atoms.verify.same_minimum`).
    Compared by its bonds, that may be a conformer of the end or a like site of its own
    energy.
``"symmetric"``
    a symmetry operation of the held atoms, with like atoms exchanged, lays the end on it,
    and the same operation lays the other end on the other side.  Two hops from one site to
    like sites near and far have each end alike by some operation, and are two steps.
``"turned"``
    the end with a methyl or a hydroxyl turned: the same bonds in the molecules, and no atom
    has moved but those at the ends of them, whether or not one touches the substrate.
``"same_sites"``
    the same bonds, those to the substrate included, on other atoms of the substrate.
``"same_bonds"``
    the same bonds in the molecules, which are bound to the substrate in another way: a
    minimum lies between this one and the end.
``"detached"``
    the same bonds in the molecules, more of which are off the substrate than in the end: a
    shallow well of a molecule that has left, and not an intermediate that is bound.
``"different"``
    other bonds in the molecules.
``"undecided"``
    the answer depends on where a bond is taken to end, or there is no molecule to compare.

Whether the reaction of the two ends happens between the two sides is one more question,
of both at once: the bonds broken and formed have to be those of the ends, with one
exchange of like atoms for both sides (:func:`same_step`), or one operation lays both ends
on the sides.

A bond ends between two lengths, :data:`BONDED` and :data:`APART` times the sum of the
covalent radii.  Both are tried, and where they disagree nothing is decided.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    bond_graph_mapping,
    bonded_neighbors,
    connected_pieces,
    molecule_bonds,
)
from ..numerics import minimum_image
from ..symmetry import SymmetryOperation, crystal_operations, layer_operations
from .endpoints import molecule_atoms

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms

__all__ = ["RELATIONS", "end_relations", "held_operations", "same_step"]

#: from the closest to the farthest
RELATIONS = ("same", "symmetric", "turned", "same_sites", "same_bonds", "detached",
             "different", "undecided")
#: a pair nearer than the first times its length by :func:`~srxnkit.graphs.bonds.bond_lengths`
#: is bonded, one farther than the second is not.  In the minima of seven steps on Cu, Pt,
#: Ru, Si, silica and alumina clusters the longest bond was at 1.2 (Si-Si) and the nearest
#: other pair at 1.45 (N and the next Ru), leaving out pairs of metals
BONDED, APART = 1.25, 1.40


def held_operations(atoms: Atoms, held: Iterable[int], tol_A: float = 0.05) -> list:
    """The symmetry operations of the ``held`` atoms of a periodic structure, which keep
    the surface normal where the cell is open along it; none without held atoms, or for
    a cell without layers in its plane."""
    held = sorted(int(i) for i in held)
    pbc = np.asarray(atoms.pbc, bool)
    if not held or not pbc[:2].all():
        return []
    some = (atoms.get_positions()[held], np.asarray(atoms.cell, float),
            atoms.get_atomic_numbers()[held])
    try:
        return (crystal_operations if pbc[2] else layer_operations)(*some, tol_A=tol_A)
    except ValueError:
        return []


def _laid_on(end: Atoms, side: Atoms, operation: SymmetryOperation,
             tolerance_A: float) -> bool:
    """Whether ``operation`` lays ``end`` on ``side``, like atoms exchanged at will."""
    from scipy.optimize import linear_sum_assignment
    numbers, x = end.get_atomic_numbers(), side.get_positions()
    cell, pbc = np.asarray(end.cell, float), np.asarray(end.pbc, bool)
    alike = numbers[:, None] == side.get_atomic_numbers()[None, :]
    d = operation.apply(end.get_positions())[:, None] - x[None]
    near = alike & (np.linalg.norm(minimum_image(d, cell, pbc), axis=-1) <= tolerance_A)
    if not (near.any(axis=0).all() and near.any(axis=1).all()):
        return False
    i, j = linear_sum_assignment(np.where(near, 0.0, 1.0))
    return bool(near[i, j].all())


class _Bonds:
    """The bonds of a structure by one length: among the ``movable`` atoms, and from them
    to the substrate."""

    def __init__(self, atoms, movable, scale):
        self.symbols, movable = atoms.get_chemical_symbols(), set(movable)
        every = molecule_bonds(atoms, scale=scale)
        self.inside = {b for b in every if movable.issuperset(b)}
        self.outside = {b for b in every if len(movable.intersection(b)) == 1}
        self.movable = sorted(movable)

    def graph(self, substrate):
        """``(labels, bonds)`` numbered from zero, with the substrate atoms that hold
        something when asked."""
        bonds = self.inside | (self.outside if substrate else set())
        members = self.movable + sorted({i for b in bonds for i in b} - set(self.movable))
        number = {i: k for k, i in enumerate(members)}
        labels = [self.symbols[i] if k < len(self.movable) else f"held by {self.symbols[i]}"
                  for i, k in number.items()]
        return labels, {(number[i], number[j]) for i, j in bonds}


def _alike(a: tuple, b: tuple) -> bool:
    return len(a[0]) == len(b[0]) and bond_graph_mapping(*a, *b) is not None


def _change(first: _Bonds, second: _Bonds) -> tuple:
    """The bonds of both as one graph, in which a bond that only one of them has goes
    over a node that says which: two changes are one when these graphs are."""
    number = {i: k for k, i in enumerate(first.movable)}
    labels, bonds = [first.symbols[i] for i in first.movable], set()
    for i, j in sorted(first.inside | second.inside):
        if (i, j) in first.inside and (i, j) in second.inside:
            bonds.add((number[i], number[j]))
            continue
        bonds |= {(number[i], len(labels)), (number[j], len(labels))}
        labels.append("broken" if (i, j) in first.inside else "formed")
    return labels, bonds


def same_step(initial: Atoms, final: Atoms, sides: Sequence[Atoms],
              movable: Iterable[int]) -> tuple:
    """``(answer, order)``: whether the bonds that change between the two ``sides`` of a
    saddle are those that change between ``initial`` and ``final``.

    ``"yes"``, ``"no"``, ``"undecided"``, or ``"no_change"`` when the ends have the same
    bonds among the ``movable`` atoms: a hop, a turn, an adsorption.  ``order`` numbers the
    side at the initial and the one at the final end, ``None`` without a ``"yes"``.
    """
    movable, answers = sorted(movable), []
    for scale in (BONDED, APART):
        ends = [_Bonds(a, movable, scale) for a in (initial, final)]
        reached = [_Bonds(a, movable, scale) for a in sides]
        if _alike(ends[0].graph(False), ends[1].graph(False)):
            answers.append(("no_change", None))
            continue
        wanted = _change(*ends)
        order = next((o for o in ((0, 1), (1, 0))
                      if _alike(wanted, _change(*(reached[k] for k in o)))), None)
        answers.append(("no" if order is None else "yes", order))
    return answers[0] if answers[0] == answers[1] else ("undecided", None)


def _loose(bonds: _Bonds) -> int:
    """How many molecules are not bound to the substrate."""
    held = {i for b in bonds.outside for i in b}
    return sum(held.isdisjoint(m) for m in connected_pieces(bonds.movable, bonds.inside))


def _off_the_substrate(end, side, movable) -> bool:
    """Whether nothing of either touches the substrate and the molecules are the same: a
    gas has no site for an operation to move."""
    if not movable:
        return False
    a, b = ([_Bonds(s, movable, scale) for scale in (BONDED, APART)] for s in (end, side))
    return not (a[1].outside or b[1].outside) and all(
        _alike(p.graph(False), q.graph(False)) for p, q in zip(a, b))


def _laid_together(ends, sides, operations, movable, tolerance_A) -> set | None:
    """Which of the two ``sides`` one operation lays their ``ends`` on, when it does so for
    both, or for one and the other is a gas; ``None`` when no operation does."""
    gas = [_off_the_substrate(e, s, movable) for e, s in zip(ends, sides)]
    best = None
    for operation in operations:
        laid = {k for k in (0, 1) if _laid_on(ends[k], sides[k], operation, tolerance_A)}
        if laid and all(k in laid or gas[k] for k in (0, 1)) and len(laid) > len(best or ()):
            best = laid
    return best


def _turned(end, side, movable, tolerance_A) -> bool:
    """Whether only atoms with one bond lie elsewhere, each on the atom it was on, which has
    more bonds."""
    at_ends = []
    for scale in (BONDED, APART):
        a, b = _Bonds(end, movable, scale), _Bonds(side, movable, scale)
        if not _alike(a.graph(False), b.graph(False)):
            return False
        for bonds in (a, b):
            near = bonded_neighbors(bonds.movable, bonds.inside)
            at_ends.append({(i, j) for i, some in near.items() if len(some) == 1
                            for j in some if len(near[j]) > 1})
    ends = {i for i, _ in set.intersection(*at_ends)}
    apart = minimum_image(side.positions - end.positions, end.cell[:], end.pbc)
    return bool(ends) and all(np.linalg.norm(apart[i]) <= tolerance_A
                              for i in range(len(end)) if i not in ends)


def _by_bonds(end, side, movable, tolerance_A) -> str:
    if not movable:
        return "undecided"
    if _turned(end, side, movable, tolerance_A):
        return "turned"
    found = set()
    for scale in (BONDED, APART):
        a, b = _Bonds(end, movable, scale), _Bonds(side, movable, scale)
        found.add("same_sites" if _alike(a.graph(True), b.graph(True)) else
                  "different" if not _alike(a.graph(False), b.graph(False)) else
                  "detached" if _loose(b) > _loose(a) else "same_bonds")
    if found == {"same_bonds", "detached"}:       # by one length only: not clearly off
        return "same_bonds"
    return found.pop() if len(found) == 1 else "undecided"


def end_relations(ends: Mapping[str, Atoms], sides: Mapping[str, Atoms],
                  reached: Mapping[str, str | None], active: Iterable[int], *,
                  tolerance_A: float, by_bonds: bool = False,
                  operations: Iterable[SymmetryOperation] | None = None) -> dict:
    """What the two ``sides`` of a saddle are to the ends ``"initial"`` and ``"final"``.

    Args:
        ends: the two structures the barrier is quoted between.
        sides: the two minima the descents reached.
        reached: for each side the end it is, or ``None``.
        active: the atoms that may move; the others hold the frame.
        tolerance_A: the largest distance of an atom at which two structures are one.
        by_bonds: whether ``reached`` compares bonds and not positions.  Ends with the same
            bonds in their molecules are then not told apart by it, and only an operation
            that lays both on the sides makes a ``"yes"``.
        operations: symmetry operations that may lay an end on a side; those of the held
            atoms by default (:func:`held_operations`).

    Returns:
        ``step``: ``"yes"`` when the reaction of the ends happens between the sides
        (:func:`same_step`; it does when both ends were reached, or one operation lays them
        on the sides), and ``sides``: for each
        the ``relation``, one of :data:`RELATIONS`, and the end it is ``to``.
    """
    first, last = ends["initial"], ends["final"]
    movable = molecule_atoms(first, last, active)
    names = list(sides)
    step, order = same_step(first, last, [sides[n] for n in names], movable)
    if {reached[n] for n in names} == {"initial", "final"} and not (
            by_bonds and step == "no_change"):
        step, order = "yes", tuple(sorted((0, 1), key=lambda k: reached[names[k]] != "initial"))
    if operations is None:
        held = set(range(len(first))) - {int(i) for i in active}
        operations = held_operations(first, held)
    operations, symmetric = list(operations), set()
    orders = [order] if order else sorted(((0, 1), (1, 0)), key=lambda o: -sum(
        reached[names[k]] == end for k, end in zip(o, ("initial", "final"))))
    for tried in () if step == "no" else orders:
        laid = _laid_together((first, last), [sides[names[k]] for k in tried], operations,
                              movable, tolerance_A)
        if laid is not None:
            step, order, symmetric = "yes", tried, {names[tried[k]] for k in laid}
            break
    meant = {} if order is None else dict(zip((names[k] for k in order), ("initial", "final")))

    def relation(side, end):
        if reached[side] == end:
            return "same"
        if side in symmetric:
            return "symmetric"
        return _by_bonds(ends[end], sides[side], movable, tolerance_A)

    out = {}
    for side in names:
        tried = [(relation(side, end), end) for end in
                 ([meant[side]] if side in meant else ("initial", "final"))]
        best = min(tried, key=lambda r: RELATIONS.index(r[0]))
        out[side] = dict(relation=best[0],
                         to=best[1] if best[0] not in ("different", "undecided")
                         else meant.get(side))
    return dict(step=step, sides=out)
