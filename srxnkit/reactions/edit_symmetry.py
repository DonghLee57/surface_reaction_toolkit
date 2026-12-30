"""Bond edits that a symmetry of the structure makes of each other, tried once.

An edit is looked at by its **sites**: its bonds, each interchangeable atom (the H of a
methyl) replaced by the first of its class.  Of the sites that the operations of a state
carry into each other only the least are kept, first those of the broken bonds, then, under
the operations that keep these, those of the formed ones.  Every edit kept stands for as
many as there are sites in its two orbits, so that the number of paths is that of the whole
list.  Sites are few and come back often, which makes the test cheaper than the checks of
valence that it saves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .states import NetworkState, TouchingAtoms

__all__ = ["EditOrbits", "operations_keeping_reach", "state_operations"]


def _pair(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _moved(perm: Sequence[int], bonds: Iterable) -> list:
    """``bonds`` after ``perm``, which leaves the atoms beyond its length alone."""
    n = len(perm)
    return [_pair(perm[i] if i < n else i, perm[j] if j < n else j) for i, j in bonds]


def operations_keeping_reach(permutations: Iterable[Sequence[int]], proximity: Mapping,
                             touching: TouchingAtoms | None, exchanges: Mapping) -> tuple:
    """Those of ``permutations`` that also carry what is told of single atoms onto itself:
    which are near (``proximity``), which reach each other (``touching``), and which hold a
    group that may leave (``exchanges``)."""
    def kept(p):
        n = len(p)

        def to(i):
            return p[i] if i < n else i

        maps = [proximity, exchanges] + ([] if touching is None else [touching.pairs])
        return (all(m.get(to(i), frozenset()) == frozenset(map(to, near))
                    for m in maps for i, near in m.items())
                and (touching is None or all(
                    set(touching.held_by.get(to(i), ())) == set(_moved(p, bonds))
                    for i, bonds in touching.held_by.items())))

    return tuple(p for p in map(tuple, permutations) if kept(p))


def state_operations(state: NetworkState, permutations: Iterable[Sequence[int]],
                     active: set, kept_bonds: Iterable = ()) -> tuple:
    """The ``permutations`` that carry ``state``, its ``active`` atoms and ``kept_bonds``
    onto themselves."""
    symbols, sides = state.symbols, [set(state.bonds), set(state.contacts), set(kept_bonds)]

    def kept(p):
        n = len(p)
        return (all(symbols.get(p[i]) == s for i, s in symbols.items() if i < n)
                and all(p[i] in active for i in active if i < n)
                and all(b in side for side in sides for b in _moved(p, side)))

    return tuple(p for p in permutations if kept(p))


class EditOrbits:
    """How many edits one stands for, under ``operations`` that leave the structure as it
    is; ``classes`` -- ``{atom: its interchangeable atoms, sorted}``."""

    def __init__(self, operations: Iterable[Sequence[int]], classes: Mapping) -> None:
        self.operations = tuple(operations)
        self._first = {i: c[0] for i, c in classes.items()}
        self._known: dict = {}

    def _sites(self, bonds: Iterable) -> tuple:
        first = self._first
        return tuple(sorted(_pair(first.get(i, i), first.get(j, j)) for i, j in bonds))

    def of(self, bonds: tuple, operations: tuple | None = None) -> tuple[int, tuple]:
        """``(number, operations that keep the sites of bonds)`` under ``operations``
        (default: all): the number of sites in the orbit, or 0 when another of the orbit
        stands for it."""
        operations = self.operations if operations is None else operations
        if not operations or not bonds:
            return 1, operations
        sites = self._sites(bonds)
        key = operations, sites
        if key not in self._known:
            images = [self._sites(_moved(p, sites)) for p in operations]
            self._known[key] = ((0, ()) if min(images) < sites else
                                (len({sites, *images}),
                                 tuple(p for p, s in zip(operations, images) if s == sites)))
        return self._known[key]
