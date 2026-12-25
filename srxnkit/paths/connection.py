"""Joining two minima through every saddle and intermediate between them.

A band between two minima finds the highest saddle of *one* elementary step.
When the process has intermediates, a band started across all of them shows
several maxima. When the refined saddle descends to some other minimum, the
endpoints are left unjoined. The connection algorithm (Carr, Trygubenko and
Wales, J. Chem. Phys. 122, 234903 (2005)) keeps a database of the minima and
saddles found so far and decides which pair of minima to join next. It
repeats until a chain of saddles joins the endpoints.

This module is that database and those decisions, on coordinate vectors
only. It runs no band and no saddle search; the caller does, and adds what
they find.

**Identity.** A structure is a minimum or saddle already in the database when
its distance to that one is at most ``tolerance_A``. The default distance is
the largest per-atom displacement. The caller passes one that knows the
periodic cell, or the rigid motions of a free molecule. Atoms that swap
places make a different structure: permutational isomers are not merged.
A caller may instead decide which *minima* are the same with a predicate of
its own (``same_minimum``), for example "the same bonds": conformers and the
orientations of a complex's fragments are then one state, which a band could
not join anyway, since nothing between them is a barrier. Saddles are
always told apart by distance.

**The next pair** (*missing-connection* Dijkstra). Every pair of known minima
is an edge of a complete graph. A pair joined by a saddle weighs nothing, an
unjoined pair weighs its squared separation, and a pair that has failed
``max_attempts`` times is removed. The shortest route from the start to the
end then runs through known steps wherever it can. It bridges the gaps where
the minima are closest, and its first gap is the pair to try next. Short gaps
are what one band can close.

**The path.** Of the chains of saddles that join the endpoints, the one
returned has the lowest highest saddle (minimax), since that saddle sets the
rate; among those, the fewest steps. It is the best path *in the database*.
A lower one through minima never found is not excluded, and the result says
so.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from ..saddles.objective import max_atom_norm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["ConnectedPath", "ConnectionGraph", "Minimum", "Saddle"]

DEFAULT_TOLERANCE_A = 0.2


@dataclass
class Minimum:
    """A minimum of a :class:`ConnectionGraph`."""

    index: int
    x: np.ndarray
    energy_eV: float
    #: where it came from: an endpoint's name, or ``"saddle <k>"``
    origin: str = ""


@dataclass
class Saddle:
    """A saddle of a :class:`ConnectionGraph`, between two of its minima."""

    index: int
    x: np.ndarray
    energy_eV: float
    #: the two minima it descends to
    minima: tuple
    #: anything the caller wants kept with it (curvature, verification)
    record: dict = field(default_factory=dict)


@dataclass
class ConnectedPath:
    """A chain ``minima[0] - saddles[0] - minima[1] - ... - minima[-1]``."""

    minima: list
    saddles: list
    energies_eV: list           # minimum, saddle, minimum, ... along the chain

    @property
    def steps(self) -> list:
        """Per step: the minima it joins and its forward and reverse barriers."""
        out = []
        for k, s in enumerate(self.saddles):
            e0, es, e1 = self.energies_eV[2 * k: 2 * k + 3]
            out.append(dict(initial=self.minima[k], saddle=s, final=self.minima[k + 1],
                            forward_barrier_eV=es - e0, reverse_barrier_eV=es - e1,
                            reaction_energy_eV=e1 - e0))
        return out

    @property
    def highest_saddle_eV(self) -> float:
        """The energy of the highest saddle on the way; ``nan`` without one."""
        return max(self.energies_eV[1::2]) if self.saddles else float("nan")

    @property
    def rate_limiting_step(self) -> int | None:
        """The step whose saddle is highest along the chain."""
        if not self.saddles:
            return None
        return int(np.argmax(self.energies_eV[1::2]))

    @property
    def overall_barrier_eV(self) -> float:
        """The highest saddle above the start: what the whole chain must climb."""
        return self.highest_saddle_eV - self.energies_eV[0]

    @property
    def intermediates_below_endpoints(self) -> list:
        """Interior minima lower than both endpoints: sinks the chain falls into."""
        floor = min(self.energies_eV[0], self.energies_eV[-1])
        return [m for m, e in zip(self.minima[1:-1], self.energies_eV[2:-1:2])
                if e < floor]

    def to_dict(self) -> dict:
        """The path as plain numbers and lists, for a file."""
        return dict(minima=list(self.minima), saddles=list(self.saddles),
                    energies_eV=[float(e) for e in self.energies_eV],
                    steps=self.steps, highest_saddle_eV=float(self.highest_saddle_eV),
                    overall_barrier_eV=float(self.overall_barrier_eV),
                    rate_limiting_step=self.rate_limiting_step,
                    intermediates_below_endpoints=self.intermediates_below_endpoints)


def _largest_displacement(a, b) -> float:
    return max_atom_norm(np.asarray(a, float) - np.asarray(b, float))


def _euclidean(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


class ConnectionGraph:
    """The minima and saddles found between two endpoints, and what to try next.

    ``distance(x, y)`` decides identity against ``tolerance_A``.
    ``same_minimum(x, y)``, when given, decides it for minima instead (the
    first minimum it accepts is the one kept).
    ``separation(x, y)`` weighs an unjoined pair; its square is the Dijkstra
    weight. It defaults to the Euclidean distance, as in Carr et al.
    """

    def __init__(self, *, distance=None, separation=None, same_minimum=None,
                 tolerance_A: float = DEFAULT_TOLERANCE_A, max_attempts: int = 2):
        if not tolerance_A > 0.0:
            raise ValueError("tolerance_A must be positive")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.distance = distance or _largest_displacement
        self.separation = separation or _euclidean
        self.same_minimum = same_minimum
        self.tolerance_A = float(tolerance_A)
        self.max_attempts = int(max_attempts)
        self.minima: list[Minimum] = []
        self.saddles: list[Saddle] = []
        self._attempts: dict[frozenset, int] = {}

    # -- the database --------------------------------------------------------
    def find_minimum(self, x: ArrayLike) -> int | None:
        """The index of the known minimum that ``x`` is, or ``None``."""
        for m in self.minima:
            if self.same_minimum is not None:
                if self.same_minimum(m.x, x):
                    return m.index
            elif self.distance(m.x, x) <= self.tolerance_A:
                return m.index
        return None

    def find_saddle(self, x: ArrayLike) -> int | None:
        """The index of a known saddle within the tolerance of ``x``, if any:
        a candidate that refines onto it need not be descended again."""
        for s in self.saddles:
            if self.distance(s.x, x) <= self.tolerance_A:
                return s.index
        return None

    def add_minimum(self, x: ArrayLike, energy_eV: float, origin: str = "") -> int:
        """The index of ``x``: an existing minimum's, or a new one's."""
        if not (np.isfinite(energy_eV) and np.isfinite(np.asarray(x, float)).all()):
            raise ValueError("a minimum with coordinates or an energy that is not finite")
        found = self.find_minimum(x)
        if found is not None:
            return found
        k = len(self.minima)
        self.minima.append(Minimum(k, np.asarray(x, float).copy(), float(energy_eV), origin))
        return k

    def add_saddle(self, x: ArrayLike, energy_eV: float, minima: Sequence[int],
                   record: dict | None = None) -> int:
        """The index of ``x`` joining the two minimum indices ``minima``.

        A saddle already known is not added again. A saddle whose two sides
        descend to the same minimum joins nothing and is kept only as a
        record (it is an edge from a minimum to itself).
        """
        a, b = (int(m) for m in minima)
        for m in (a, b):
            if not 0 <= m < len(self.minima):
                raise IndexError(f"no minimum {m}")
        if not (np.isfinite(energy_eV) and np.isfinite(np.asarray(x, float)).all()):
            raise ValueError("a saddle with coordinates or an energy that is not finite")
        found = self.find_saddle(x)
        if found is not None:
            return found
        k = len(self.saddles)
        self.saddles.append(Saddle(k, np.asarray(x, float).copy(), float(energy_eV),
                                   (a, b), dict(record or {})))
        return k

    def record_attempt(self, a: int, b: int) -> int:
        """Count one try at joining ``a`` and ``b`` directly; returns the count."""
        key = frozenset((int(a), int(b)))
        self._attempts[key] = self._attempts.get(key, 0) + 1
        return self._attempts[key]

    def attempts(self, a: int, b: int) -> int:
        """How many times ``a`` and ``b`` have been tried to be joined."""
        return self._attempts.get(frozenset((int(a), int(b))), 0)

    # -- the graph -----------------------------------------------------------
    def _edges(self, below_eV: float | None = None) -> dict:
        """The lowest saddle joining each pair of distinct minima; with
        ``below_eV``, only saddles below it."""
        best = {}
        for s in self.saddles:
            a, b = s.minima
            if a == b or (below_eV is not None and s.energy_eV >= below_eV):
                continue
            key = frozenset((a, b))
            if key not in best or s.energy_eV < self.saddles[best[key]].energy_eV:
                best[key] = s.index
        return best

    def component(self, a: int, below_eV: float | None = None) -> set:
        """The minima joined to ``a`` by chains of saddles (below ``below_eV``)."""
        adjacent = {m.index: set() for m in self.minima}
        for key in self._edges(below_eV):
            p, q = tuple(key)
            adjacent[p].add(q)
            adjacent[q].add(p)
        seen, todo = {int(a)}, [int(a)]
        while todo:
            for q in adjacent[todo.pop()]:
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
        return seen

    def connected(self, a: int, b: int, below_eV: float | None = None) -> bool:
        """Whether saddles, all under ``below_eV`` when given, join ``a`` and ``b``."""
        return int(b) in self.component(a, below_eV)

    def next_pair(self, start: int, end: int, below_eV: float | None = None) -> tuple | None:
        """The pair to join next, or ``None``.

        ``None`` means one of two things: the endpoints are joined already, or
        every route between them needs a pair that has used up its attempts.
        :meth:`connected` tells the two apart.

        With ``below_eV`` the question is a *lower* route: only saddles below
        it count as joins, and minima at or above it are left out, since no
        chain through them can stay below it. A pair already joined only above
        it is left out too: a band between the same two minima relaxes onto
        the same path. Passing the current chain's highest saddle asks which
        pair to join next to get around it.
        """
        start, end = int(start), int(end)
        if self.connected(start, end, below_eV):
            return None
        joined = set(self._edges(below_eV))
        above = set(self._edges()) - joined if below_eV is not None else set()
        n = len(self.minima)
        barred = np.zeros(n, bool)
        if below_eV is not None:
            barred = np.array([m.energy_eV >= below_eV for m in self.minima])
            if barred[start] or barred[end]:
                return None
        cost = np.full(n, np.inf)
        before = np.full(n, -1)
        cost[start] = 0.0
        heap, done = [(0.0, start)], np.zeros(n, bool)
        while heap:
            c, p = heapq.heappop(heap)
            if done[p]:
                continue
            done[p] = True
            if p == end:
                break
            for q in range(n):
                if q == p or done[q] or barred[q]:
                    continue
                key = frozenset((p, q))
                if key in joined:
                    w = 0.0
                elif key in above or self.attempts(p, q) >= self.max_attempts:
                    continue
                else:
                    w = self.separation(self.minima[p].x, self.minima[q].x) ** 2
                if c + w < cost[q]:
                    cost[q], before[q] = c + w, p
                    heapq.heappush(heap, (c + w, q))
        if not np.isfinite(cost[end]):
            return None
        route = [end]
        while route[-1] != start:
            route.append(int(before[route[-1]]))
        route.reverse()
        for p, q in pairwise(route):
            if frozenset((p, q)) not in joined:
                return (p, q)
        return None             # unreachable: joined endpoints returned above

    def path(self, start: int, end: int) -> ConnectedPath | None:
        """The chain from ``start`` to ``end`` with the lowest highest saddle,
        or ``None`` if they are not joined.

        Of the chains over the same highest saddle, the one whose second
        highest is lowest, and so on: the chain is the same from either end,
        and each part of it is the lowest between the minima it joins.
        """
        start, end = int(start), int(end)
        adjacent = {m.index: [] for m in self.minima}
        for key, s in self._edges().items():
            p, q = tuple(key)
            adjacent[p].append((q, s))
            adjacent[q].append((p, s))
        # Dijkstra: the cost of a chain is its saddles, the highest first
        best = {start: ()}
        before = {}
        heap = [((), start)]
        while heap:
            cost, p = heapq.heappop(heap)
            if cost > best[p]:
                continue
            if p == end:
                break
            for q, s in adjacent[p]:
                cand = tuple(sorted((*cost, self.saddles[s].energy_eV), reverse=True))
                if q not in best or cand < best[q]:
                    best[q], before[q] = cand, (p, s)
                    heapq.heappush(heap, (cand, q))
        if end not in best:
            return None
        minima, saddles = [end], []
        while minima[-1] != start:
            p, s = before[minima[-1]]
            saddles.append(s)
            minima.append(p)
        minima.reverse()
        saddles.reverse()
        energies = [self.minima[minima[0]].energy_eV]
        for s, m in zip(saddles, minima[1:]):
            energies += [self.saddles[s].energy_eV, self.minima[m].energy_eV]
        return ConnectedPath(minima, saddles, energies)

    def to_dict(self) -> dict:
        """The database without coordinates (the caller writes structures)."""
        return dict(
            tolerance_A=self.tolerance_A, max_attempts=self.max_attempts,
            minima=[dict(index=m.index, energy_eV=m.energy_eV, origin=m.origin)
                    for m in self.minima],
            saddles=[dict(index=s.index, energy_eV=s.energy_eV, minima=list(s.minima),
                          record=s.record) for s in self.saddles],
            attempts=[dict(pair=sorted(k), count=v)
                      for k, v in sorted(self._attempts.items(), key=lambda kv: sorted(kv[0]))])
