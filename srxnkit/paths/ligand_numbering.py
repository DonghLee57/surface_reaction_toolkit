"""Which atom of one end is which of the other, so that ligands move least.

Equal ligands on a metal, and equal atoms in a ligand, may be exchanged
without breaking a bond.  Of those numberings the one with the least *path*
is taken (:func:`~.ligand_ways.cheapest_motion`), not the least displacement:
the displacement is a straight line, which is the thing to be avoided, and it
can call two ligands of a turned molecule exchanged, which inverts the metal.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice, permutations, product
from math import factorial
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.relabeling import fragment_map
from ..graphs.roles import StructureRoles
from ..numerics import kabsch_rotation, ordered_pairs, rotation_about, unit_vector
from .ligand_ways import (
    PATH_STEPS,
    Piece,
    cheapest_motion,
    checked_ends,
    rotations_between,
    split_pieces,
    unwrapped_onto,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["match_ligands"]

#: assignments of equal ligands looked at before the best are followed (7!)
ASSIGNMENTS_LISTED = 5040

#: maps of one ligand onto another tried for the numbering
MAPS_TRIED = 3


class _TwoEnds:
    """Both ends as they are numbered, and their ligands: ``here`` those of the
    first, ``there`` those of the last."""

    def __init__(self, positions, final, symbols, bonds, bonds_final, held, cell, pbc,
                 roles=None):
        a, b, self.mobile, self.image = checked_ends(positions, final, symbols, held, cell,
                                                     pbc, roles)
        self.roles = roles
        self.symbols, self.n = symbols, len(a)
        self.first, self.last = ordered_pairs(bonds), ordered_pairs(bonds_final)
        self.a = unwrapped_onto(a, a, self.first, self.mobile, self.image)
        self.b = unwrapped_onto(self.a, b, self.last, self.mobile, self.image)
        self.here = split_pieces(symbols, self.first, self.mobile, roles)
        self.there = split_pieces(symbols, self.last, self.mobile, roles)
        # a donor is not the same as an atom of its element that is none; one
        # list for both ends, the final one shifted
        self._tags = [(s, i in donors) for donors in (
            {d for p in some for d in p.donors} for some in (self.here, self.there))
            for i, s in enumerate(symbols)]
        self._shifted = [(i + self.n, j + self.n) for i, j in self.last]
        self._prices: dict = {}

    def fragment_map(self, p: Piece, q: Piece, sq):
        """``(sum, {atom of p: atom of q})`` with the least sum of ``sq``."""
        n = self.n
        got = fragment_map(self._tags, list(p.atoms), [j + n for j in q.atoms], self.first,
                           self._shifted, lambda i, j: sq(i, j - n), 200)
        return None if got is None else (got[0], {i: j - n for i, j in got[1].items()})

    def maps_onto(self, p: Piece, q: Piece, turn) -> list:
        """Atom maps of ligand ``p`` onto ``q`` after ``turn``, best first."""
        a, b = self.a, self.b
        if p.metal is None:
            pa, pb = list(p.atoms), list(q.atoms)
            va = a[pa] - a[pa].mean(axis=0)
            vb = b[pb] - b[pb].mean(axis=0)
            swings = [np.eye(3)]
            own = unit_vector(va[0]) if np.linalg.norm(va[0]) > 1e-6 else np.eye(3)[2]
        else:
            va, vb = a[list(p.atoms)] - a[p.metal], b[list(q.atoms)] - b[p.metal]
            ua = (a[list(p.donors)] - a[p.metal]).mean(axis=0) @ turn.T
            ub = (b[list(q.donors)] - b[p.metal]).mean(axis=0)
            own = unit_vector(ub) if np.linalg.norm(ub) > 0.3 else np.eye(3)[2]
            swings = [np.eye(3)] if min(map(np.linalg.norm, (ua, ub))) < 0.3 else [
                rotation_about(*rotations_between(unit_vector(ua), unit_vector(ub))[0])]
        found: dict = {}
        at_b = dict(zip(q.atoms, vb))
        for swing, twist in product(swings, np.deg2rad(np.arange(-150, 181, 30))):
            r = rotation_about(own, twist) @ swing @ turn
            at_a = dict(zip(p.atoms, va @ r.T))
            size = len(p.atoms)
            got = self.fragment_map(p, q, lambda i, j, at_a=at_a: float(
                ((at_b[j] - at_a[i]) ** 2).sum()))
            # the twist itself is a way to go: a little for each radian
            price = np.sqrt(got[0] / size) + 0.3 * abs(twist)
            key = tuple(sorted(got[1].items()))
            found[key] = min(price, found.get(key, np.inf))
        return [dict(k) for k in sorted(found, key=found.get)][:MAPS_TRIED]

    def price(self, order) -> float:
        """What the cheapest motion costs with ``final[order]``."""
        key = tuple(order)
        if key not in self._prices:
            back = {j: i for i, j in enumerate(order)}
            shared = self.first & ordered_pairs((back[i], back[j]) for i, j in self.last)
            y = unwrapped_onto(self.a, self.b[order], shared, self.mobile, self.image)
            times = np.linspace(0.0, 1.0, PATH_STEPS + 1)
            self._prices[key] = cheapest_motion(
                self.symbols, self.a, y, shared, self.mobile, self.image, times,
                self.roles)[0]
        return self._prices[key]

    def price_of(self, maps) -> tuple:
        """``(price, order)`` of the numbering that ``maps`` make together."""
        order = list(range(self.n))
        for m in maps:
            for i, j in m.items():
                order[i] = j
        return self.price(order), order


def _exchangeable(ends: _TwoEnds, keep: set, exchange_ligands: bool) -> dict:
    """``{ligands of the last end: ligands of the first}``, by index, that may
    be any of each other."""
    here, there = ends.here, ends.there
    same = {(k, h) for k, p in enumerate(here) for h, q in enumerate(there)
            if p.metal == q.metal
            and (exchange_ligands or set(p.atoms) == set(q.atoms))
            and ends.fragment_map(p, q, lambda i, j: 0.0) is not None}
    # a piece without an equal is one the step changes: its atoms are named,
    # and so is the piece they are in at the other end
    for side, some in enumerate((here, there)):
        equal = {pair[side] for pair in same}
        keep = keep | {i for k, p in enumerate(some) if k not in equal for i in p.atoms}
    same = {(k, h) for k, h in same
            if not (keep & set(here[k].atoms) or keep & set(there[h].atoms))}
    kinds: dict = {}
    for k in range(len(here)):
        partners = tuple(h for h in range(len(there)) if (k, h) in same)
        if partners:
            kinds.setdefault(partners, []).append(k)
    return kinds


def _likely_assignments(ends: _TwoEnds, kinds: dict, tried: int) -> list:
    """``(pairs of ligands, turn of the molecule)`` of the assignments to
    follow: ``tried`` by superposition, then as many by displacement."""
    here, there = ends.here, ends.there

    def spot(p, x):
        atoms = list(p.donors or p.atoms)
        c = x[atoms].mean(axis=0)
        return c if p.metal is None else c - x[p.metal]

    ranked = []
    # as numbered comes first; many equal pieces have more than can be listed
    for combination in islice(product(*(
            tuple(islice(permutations(h), ASSIGNMENTS_LISTED)) for h in kinds)),
            ASSIGNMENTS_LISTED):
        pairs = [(k, h) for ks, hs in zip(kinds.values(), combination)
                 for k, h in zip(ks, hs)]
        pa = np.array([spot(here[k], ends.a) for k, _ in pairs if here[k].metal is not None])
        pb = np.array([spot(there[h], ends.b) for k, h in pairs if here[k].metal is not None])
        moved = sum(float(((spot(here[k], ends.a) - spot(there[h], ends.b)) ** 2).sum())
                    for k, h in pairs)
        turn = kabsch_rotation(pa, pb)[0] if len(pa) > 1 else np.eye(3)
        off = float(((pa @ turn.T - pb) ** 2).sum()) if len(pa) else moved
        ranked.append((off, moved, pairs, turn))
    chosen = sorted(ranked, key=lambda r: round(r[0], 2))[:tried]
    chosen += [r for r in sorted(ranked, key=lambda r: r[1])[:tried]
               if not any(r is c for c in chosen)]
    return [(pairs, turn) for _, _, pairs, turn in chosen]


def _cheapest_numbering(ends: _TwoEnds, assignments) -> tuple:
    """``(price, order)``: the best of ``assignments``, then ligand by ligand."""
    best, options = (np.inf, list(range(ends.n))), []
    for pairs, turn in assignments:
        for r in (turn, np.eye(3)):
            maps = [ends.maps_onto(ends.here[k], ends.there[h], r) for k, h in pairs]
            found = ends.price_of([m[0] for m in maps])
            if found[0] < best[0] - 1e-6:
                best, options = found, maps
    pick = [m[0] for m in options]
    for k, some in enumerate(options):
        for m in some[1:]:
            found = ends.price_of([*pick[:k], m, *pick[k + 1:]])
            if found[0] < best[0] - 1e-6:
                best, pick[k] = found, m
    return best


def match_ligands(positions: ArrayLike, final: ArrayLike, symbols: Sequence[str],
                  bonds: Iterable, bonds_final: Iterable, *, held: Iterable = (),
                  keep: Iterable = (), exchange_ligands: bool = True,
                  cell: ArrayLike | None = None,
                  pbc: Sequence[bool] = (False, False, False), tried: int = 8,
                  roles: StructureRoles | None = None) -> tuple[list[int], dict]:
    """``(order, record)``: ``final[order]`` is numbered like ``positions``.

    ``bonds_final`` is in the numbering of ``final``.  Exchanged are ligands
    with the same graph, the same donors and the same metal, and atoms within
    them; ``keep`` -- atoms whose numbers mean something: their ligands stay
    as they are, as does any piece with no equal at the other end (its bonds
    are what the step changes).  Metals keep their numbers.  With
    ``exchange_ligands`` false the numbers do say which ligand goes where, and
    only equal atoms inside a ligand are exchanged.  ``tried``
    assignments of the ligands, the best by superposition and the best by
    displacement, are followed through :func:`ligand_images`.  ``roles`` are as
    there, of the atoms as numbered at both ends: a group has the same numbers in
    ``final``, whichever ligand is where.

    ``record``: ``price`` of the numbering taken and ``given`` that of the
    numbering as it was (``None`` where its bonds do not even agree), A;
    ``assignments`` -- how many there were; ``exchanged`` -- atoms renumbered.
    """
    ends = _TwoEnds(positions, final, symbols, bonds, bonds_final, held, cell, pbc, roles)
    kinds = _exchangeable(ends, set(keep), exchange_ligands)
    free = {i for ks in kinds.values() for k in ks for i in ends.here[k].atoms}
    if (free != {i for hs in kinds for h in hs for i in ends.there[h].atoms}
            or any(len(h) != len(k) for h, k in kinds.items())):
        raise ValueError(
            "the pieces a step changes hold different atoms at the two ends: "
            "number those alike first")
    assignments = 1
    for h in kinds:
        assignments *= factorial(len(h))
    best = _cheapest_numbering(ends, _likely_assignments(ends, kinds, tried))
    given = None
    as_given = list(range(ends.n))
    if all((i, j) in ends.last or not (i in free and j in free) for i, j in ends.first):
        given = ends.price(as_given)
        if given <= best[0] + 1e-6:
            best = (given, as_given)
    return best[1], dict(price=best[0], given=given, assignments=assignments,
                         exchanged=[i for i, j in enumerate(best[1]) if i != j])
