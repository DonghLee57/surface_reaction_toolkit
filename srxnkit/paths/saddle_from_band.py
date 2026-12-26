"""From a band between two minima to the saddle that joins them, with the
four ways this goes wrong looked for and answered.

* **The band jumps over the saddle.**  A light atom changes partners within a
  small part of a long path, and falls between two images: the bond is whole
  in one and gone in the next, and the highest image is no barrier.
  :func:`bond_jumps` sees it from the bonds' orders; :func:`resolve_band` then
  runs a band between those two images, and again if that one jumps too.
* **The saddle search stalls.**  One that updates its Hessian and shrinks its
  trust radius can stop moving well before the forces vanish.
  :func:`restarted_search` starts it again from where it stopped, fresh.
* **The descent stops on a shelf**, a flat stretch that is no minimum, and
  what it stopped at looks like an intermediate.  :func:`descend_to_ends`
  relaxes further, to smaller forces, before it says so.
* **The descent goes back to the saddle.**  A quasi-Newton minimizer takes the
  curvature for positive, and its first step can undo the displacement.
  :func:`descend_to_ends` then starts that side again from twice as far.

:func:`saddle_from_band` does the three in order.

Nothing here computes an energy or runs a band: the band, the search and the
minimizer are the caller's, passed as functions of coordinates ``(n, 3)``.
What comes back says what was done (levels, restarts, relaxations), and
whether it worked; a failure is returned, not hidden.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "Descent",
    "ResolvedBand",
    "SaddleFromBand",
    "SearchOutcome",
    "bond_jumps",
    "bond_orders",
    "descend_to_ends",
    "resolve_band",
    "restarted_search",
    "saddle_from_band",
]

#: Pauling's length per e-fold of bond order, A
ORDER_DECAY_A = 0.3
#: the most of a bond that may appear or vanish between two images.  Bands that
#: missed a proton transfer changed one by 0.95 or more, and bands whose top
#: led to its saddle by 0.78 or less.
MAX_ORDER_CHANGE = 0.8
#: the least a top rises above the lowest image on each side of it, eV
LEAST_RISE_EV = 0.01
#: images next to the highest and within this of it are the top as well, eV:
#: which of them is highest changes while a band settles
TOP_WIDTH_EV = 0.05


def bond_orders(images: Sequence, pairs: Iterable, *, cell: ArrayLike | None = None,
                pbc: Sequence[bool] = (False, False, False),
                decay_A: float = ORDER_DECAY_A,
                single: Sequence | None = None) -> np.ndarray:
    """Pauling bond orders ``exp((r0 - r) / decay_A)`` of ``pairs`` along
    ``images``: one row per image.

    ``single`` -- the length ``r0`` of each bond when whole; without it, the
    shortest the pair has in ``images``, which is right when the bond is whole
    at one end.
    """
    x = np.asarray([np.asarray(i, float).reshape(-1, 3) for i in images])
    pairs = np.array(list(pairs), int).reshape(-1, 2)
    d = x[:, pairs[:, 1]] - x[:, pairs[:, 0]]
    if cell is not None:
        d = minimum_image(d, cell, pbc)
    r = np.linalg.norm(d, axis=-1)
    r0 = r.min(axis=0) if single is None else np.asarray(single, float)
    return np.minimum(np.exp((r0 - r) / decay_A), 1.0)


def bond_jumps(orders: np.ndarray, max_change: float = MAX_ORDER_CHANGE) -> list[int]:
    """The intervals, ``i`` for ``i`` to ``i + 1``, across which some bond changes
    by more than ``max_change``, the largest change first; empty for a band
    that resolves its bonds."""
    change = np.abs(np.diff(np.asarray(orders, float), axis=0))
    if not change.size:
        return []
    largest = change.max(axis=1)
    return [int(i) for i in np.argsort(-largest, kind="stable") if largest[i] > max_change]


@dataclass(frozen=True)
class ResolvedBand:
    """``levels`` -- ``(images, energies)`` of each band, the coarsest first;
    ``intervals`` -- the two images each next one runs between; ``resolved`` -- whether the
    last shows the bonds change gradually on both sides of its top;
    ``jumps`` -- its intervals elsewhere that a bond still jumps across, where
    a second barrier could hide; ``peak`` -- its highest image that
    is above both its neighbors, ``None`` without one.  An end can be higher
    still: it was held where a coarser band had not settled."""

    levels: list
    intervals: list
    resolved: bool
    jumps: tuple = ()

    @property
    def images(self) -> np.ndarray:
        """Those of the finest level."""
        return self.levels[-1][0]

    @property
    def energies(self) -> np.ndarray:
        """Of :attr:`images`, eV."""
        return self.levels[-1][1]

    @property
    def peak(self) -> int | None:
        """The highest image that is a maximum of the band, or ``None``."""
        e = self.energies
        tops = [k for k in range(1, len(e) - 1) if e[k] >= e[k - 1] and e[k] >= e[k + 1]
                and e[k] - max(e[:k].min(), e[k + 1:].min()) >= LEAST_RISE_EV]
        return max(tops, key=lambda k: e[k]) if tops else None

    @property
    def top(self) -> range:
        """The images about ``peak`` within :data:`TOP_WIDTH_EV` of it."""
        k = self.peak
        if k is None:
            return range(0)
        low = self.energies >= self.energies[k] - TOP_WIDTH_EV
        first = last = k
        while first > 0 and low[first - 1]:
            first -= 1
        while last < len(low) - 1 and low[last + 1]:
            last += 1
        return range(first, last + 1)

    def tangent(self, k: int) -> np.ndarray:
        """The unit direction of the band at image ``k``."""
        t = np.asarray(self.images[k + 1], float) - np.asarray(self.images[k - 1], float)
        return t / np.linalg.norm(t)


def resolve_band(run_band: Callable, start: np.ndarray, end: np.ndarray,
                 pairs: Iterable, *, first: tuple | None = None,
                 cell: ArrayLike | None = None,
                 pbc: Sequence[bool] = (False, False, False), max_bands: int = 5,
                 max_change: float = MAX_ORDER_CHANGE) -> ResolvedBand:
    """A band from ``start`` to ``end`` fine enough to show ``pairs``, the
    bonds that break and form, change gradually.

    ``run_band(a, b) -> (images, energies)``, both ends included, every image
    in one periodic image.  Where a bond jumps, the next band runs between
    the images on either side; those are held, as they lie on the relaxed
    path already.  When the band has a top, only the jumps beside it are
    entered; images level with the highest count as the top
    (:attr:`ResolvedBand.top`).  If the new band has no top, the saddle is beside the higher of
    the two images, and the band runs between that image's neighbors instead.
    ``max_bands`` counts every band run.  ``first`` -- the first band, when it
    has been run.
    """
    pairs = list(pairs)
    if max_bands < 1:
        raise ValueError("at least one band is needed")
    levels, intervals, bands = [], [], 1
    images, energies = first if first is not None else run_band(
        np.asarray(start, float), np.asarray(end, float))
    images = [np.asarray(i, float) for i in images]
    # what a whole bond is comes from the two minima, not from a part between
    x = np.array([i.reshape(-1, 3) for i in (images[0], images[-1])])
    single = []
    for i, j in pairs:
        d = x[:, j] - x[:, i]
        d = d if cell is None else minimum_image(d, cell, pbc)
        single.append(np.linalg.norm(d, axis=-1).min())
    while True:
        band = ResolvedBand([*levels, (images, np.asarray(energies, float))],
                            list(intervals), False)
        jumps = bond_jumps(bond_orders(images, pairs, cell=cell, pbc=pbc, single=single),
                           max_change)
        # the saddle is at the top: an atom that settles into its site far
        # down the path jumps as well, and is no business of the saddle's
        beside = [i for i in jumps if i in band.top or i + 1 in band.top]
        if band.peak is not None:
            jumps, elsewhere = beside, tuple(sorted(set(jumps) - set(beside)))
        else:
            jumps, elsewhere = jumps[:1], tuple(sorted(jumps[1:]))
        if band.peak is None and levels:
            # the saddle is not between these two but beside the higher one
            outer, (lo, hi) = levels[-1][0], intervals[-1]
            top = lo if band.energies[0] > band.energies[-1] else hi
            if 0 < top < len(outer) - 1 and (lo, hi) != (top - 1, top + 1):
                if bands >= max_bands:
                    return band
                bands += 1
                intervals[-1] = (top - 1, top + 1)
                images, energies = run_band(outer[top - 1], outer[top + 1])
                images = [np.asarray(i, float) for i in images]
                continue
        if not jumps:
            return ResolvedBand(band.levels, band.intervals, True, elsewhere)
        if bands >= max_bands:
            return band
        bands += 1
        levels = band.levels
        intervals.append((min(jumps), max(jumps) + 1))
        images, energies = run_band(images[min(jumps)], images[max(jumps) + 1])
        images = [np.asarray(i, float) for i in images]


@dataclass(frozen=True)
class SearchOutcome:
    """``result`` -- the search's own last result; ``restarts`` -- how often it
    was started again; ``fmax`` -- the largest force after each run, eV/A."""

    result: object
    restarts: int
    fmax: list

    @property
    def converged(self) -> bool:
        """Whether the search that was used converged."""
        return bool(self.result.converged)


def restarted_search(search: Callable, x0: ArrayLike, mode0: np.ndarray | None = None,
                     *, max_restarts: int = 5, least_gain: float = 0.1,
                     worth_restarting: Callable | None = None) -> SearchOutcome:
    """``search(x, mode)``, started again from its last point until it
    converges.

    ``search`` returns an object with ``x``, ``mode``, ``converged`` and
    ``fmax``, and begins afresh at each call: a new Hessian, the full trust
    radius.  Give it a few tens of steps, not hundreds: a stalled search
    gains nothing from more.  After two restarts in a row that lower the
    force by less than ``least_gain`` of it, the search is given up; so is one
    whose result ``worth_restarting(result)`` turns down (one that ran away
    rather than stalled).
    """
    x, mode, forces, idle = x0, mode0, [], 0
    for restart in range(max_restarts + 1):
        result = search(x, mode)
        forces.append(float(result.fmax))
        if result.converged or (worth_restarting is not None
                                and not worth_restarting(result)):
            break
        if len(forces) > 1:
            idle = idle + 1 if forces[-1] > (1 - least_gain) * min(forces[:-1]) else 0
            if idle == 2:
                break
        x, mode = result.x, result.mode
    return SearchOutcome(result, restart, forces)


@dataclass(frozen=True)
class Descent:
    """One side of a saddle: where it ended, ``reached`` -- ``"initial"``,
    ``"final"`` or ``None``, ``state`` -- what the caller calls that structure,
    ``fmax`` -- the force it was relaxed to, ``shelf`` -- the states it
    stopped at on the way that turned out not to be minima."""

    x: np.ndarray
    energy: float
    reached: str | None
    state: Hashable
    fmax: float
    shelf: tuple = ()


def descend_to_ends(relax: Callable, x_saddle: np.ndarray, mode: np.ndarray,
                    state_of: Callable, initial: Hashable, final: Hashable, *,
                    displacement_A: float = 0.1, fmax: Sequence = (0.05, 0.02, 0.01),
                    max_restarts: int = 3) -> dict:
    """The minima on the two sides of a saddle, ``{"plus": Descent, "minus":
    Descent}``.

    ``relax(x, fmax) -> (x, energy)``.  ``state_of(x)`` names a structure --
    its bonds, say, as a frozenset -- and ``initial`` and ``final`` are the
    names of the two ends.  A side that is at neither after the first force
    is relaxed to the next one, and only what is left at the last is taken
    for another minimum.  A side that ends nearer the saddle than it was
    started is started again from twice the displacement, ``max_restarts``
    times at most.
    """
    x0 = np.asarray(x_saddle, float)
    m = np.asarray(mode, float).reshape(-1, 3)
    step = (displacement_A * m / np.linalg.norm(m, axis=1).max()).reshape(x0.shape)
    sides = {}
    for name, sign in (("plus", 1.0), ("minus", -1.0)):
        for restart in range(max_restarts + 1):
            away = 2**restart
            x, energy = relax(x0 + sign * away * step, fmax[0])
            moved = np.linalg.norm((np.asarray(x, float) - x0).reshape(-1, 3), axis=1).max()
            if moved > 0.5 * away * displacement_A:
                break
        passed = []
        for limit in fmax:
            if limit != fmax[0]:
                x, energy = relax(x, limit)
            state = state_of(x)
            reached = ("initial" if state == initial else
                       "final" if state == final else None)
            if reached:
                break
            passed.append(state)
        shelf = tuple(s for s in dict.fromkeys(passed) if s != state)
        sides[name] = Descent(np.asarray(x, float), float(energy), reached, state,
                              float(limit), shelf)
    return sides


@dataclass(frozen=True)
class SaddleFromBand:
    """``band``, ``search`` and ``descents`` as the three steps left them;
    ``descents`` is empty when the search did not converge."""

    band: ResolvedBand
    search: SearchOutcome
    descents: dict = field(default_factory=dict)

    @property
    def matches(self) -> dict:
        """What each side reached, as the connection verdict reads it."""
        return {k: d.reached for k, d in self.descents.items()}

    @property
    def joins_the_ends(self) -> bool:
        """A converged saddle with one end on each side.  Its order is for a
        vibrational analysis to say."""
        return self.search.converged and set(self.matches.values()) == {"initial", "final"}


def saddle_from_band(run_band: Callable, search: Callable, relax: Callable,
                     start: np.ndarray, end: np.ndarray, pairs: Iterable,
                     state_of: Callable, *, first: tuple | None = None,
                     cell: ArrayLike | None = None,
                     pbc: Sequence[bool] = (False, False, False), max_bands: int = 5,
                     max_change: float = MAX_ORDER_CHANGE, max_restarts: int = 5,
                     displacement_A: float = 0.1,
                     descent_fmax: Sequence = (0.05, 0.02, 0.01)) -> SaddleFromBand:
    """:func:`resolve_band`, :func:`restarted_search` from its highest interior
    image along the band, and :func:`descend_to_ends`."""
    band = resolve_band(run_band, start, end, pairs, first=first, cell=cell, pbc=pbc,
                        max_bands=max_bands, max_change=max_change)
    k = band.peak or int(np.argmax(band.energies[1:-1])) + 1
    found = restarted_search(search, band.images[k], band.tangent(k),
                             max_restarts=max_restarts)
    if not found.converged:
        return SaddleFromBand(band, found)
    sides = descend_to_ends(relax, found.result.x, found.result.mode, state_of,
                            state_of(np.asarray(start, float)),
                            state_of(np.asarray(end, float)),
                            displacement_A=displacement_A, fmax=descent_fmax)
    return SaddleFromBand(band, found, sides)
