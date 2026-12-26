"""Positions for a bond graph, with part of the structure held where it is.

A step changes a few bonds; the rest of the structure is already known.  So
the known part is kept and only the changed part is guessed:

* **held** atoms (a substrate) keep their positions exactly;
* a bond both graphs have keeps the length it has in the reference positions,
  and so does the angle between two such bonds on a center whose neighbors do
  not change;
* a new bond, and one whose order the step changes, gets the sum of covalent
  radii, those of a double or triple bond where it is one, and the angles on a changed center are those of its number of
  neighbors (a lower bound where that number does not fix them: an oxide's
  oxygen, a metal);
* atoms two bonds apart or closer aside, no pair comes nearer than
  :data:`~srxnkit.graphs.contacts.CONTACT_SCALE` of its van der Waals distance, or than it already was
  inside a fragment that is kept;
* and no pair the graph does not bond, two bonds apart included, comes nearer
  than :data:`APART_SCALE` of its covalent distance, beyond where
  :mod:`srxnkit.graphs.bonds` reads a bond -- so the positions have the
  graph's bonds and no others.  Two metals are exempt: a metal adsorbate over
  a metal surface is not bonded to it by the graph, and is not kept off it.

The result is a starting structure for a calculator, and :class:`Embedding`
says whether it is a sound one: which bonds it has, and its closest contact.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bonded_neighbors,
    connected_pieces,
    covalent_radius,
)
from ..graphs.contacts import CONTACT_SCALE, contact_distance, contact_radius
from ..graphs.elements import (
    DOUBLE_BOND_RADIUS_A,
    STANDARD_VALENCE,
    TRIPLE_BOND_RADIUS_A,
    is_metal,
)
from ..graphs.roles import AtomRole, StructureRoles
from ..numerics import (
    check_positions,
    effective_workers,
    minimum_image,
    neighbors_within,
    parallel_map,
    spanning_cell,
)
from ..numerics.accel import compiled, threads
from ..reactions import multiple_bonds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["APART_SCALE", "Embedding", "embed_graph"]

#: pairs not bonded are kept beyond this times their covalent distance, above
#: :data:`~srxnkit.graphs.bonds.BOND_SCALE` (1.2), where a bond is read
APART_SCALE = 1.3
#: restarts from which on other processes are started: one took 3 ms for 21 atoms
#: and 50 ms for 157 and 349, starting processes a second
LEAST_RESTARTS = 32

#: H2, A: twice the covalent radius of H is too short by a sixth
_H2_A = 0.74
#: A, the farthest a free piece is moved to try again: past an atom beside it
_FREE_SHIFT_A = 3.0
_POLAR = frozenset({"N", "O", "F"})


@dataclass(frozen=True)
class Embedding:
    """``positions``; the bonds the graph has and the positions do not
    (``missing``) and the reverse (``extra``); ``closest`` -- the nearest pair
    not bonded, over the distance it should keep (1 or more: no clash), and
    ``closest_pair``; ``stretch`` -- the largest relative error of a bond
    length; ``inverted`` -- centers whose neighbors the step keeps, but which
    came out as their mirror image."""

    positions: np.ndarray
    missing: tuple
    extra: tuple
    closest: float
    closest_pair: tuple
    stretch: float
    inverted: tuple

    def sound(self, tolerance: float = 0.1) -> bool:
        """The bonds of the graph and no others, their lengths right to half
        of ``tolerance``, no center inverted, and no contact short by more
        than ``tolerance``."""
        return (not self.missing and not self.extra and not self.inverted
                and self.stretch <= tolerance / 2 and self.closest >= 1 - tolerance)


def _angle(symbols, center, nb, short) -> tuple[float, bool]:
    """``(degrees, exact)`` between two bonds of ``center``; not exact: at
    least that."""
    n, s = len(nb), symbols[center]
    if s not in STANDARD_VALENCE:
        return (100.0 if n <= 4 else 80.0 if n <= 6 else 60.0), False
    if n == 4:
        return 109.47, True
    if n > 4:
        return 80.0, False
    if s in ("C", "Si", "Ge", "B"):
        return (120.0, True) if n == 3 else (175.0 if short > 1 else 115.0, False)
    # an oxygen or nitrogen between heavy atoms is wide open, as in a siloxane
    if s in ("N", "O") and sum(covalent_radius(symbols[j]) > 1.0 for j in nb) > 1:
        return (125.0 if n == 2 else 110.0), False
    return 104.0, False


def _multiple_length(symbols, i, j, short, order) -> float:
    """The length of the bond ``i-j``, A.  An atom has its radius of a triple
    bond in one, and also between two double bonds, as the carbon of CO2."""
    here = order.get((i, j), 1)
    if here == 1:
        return covalent_radius(symbols[i]) + covalent_radius(symbols[j])
    return sum((TRIPLE_BOND_RADIUS_A if short[k] > 1 or here == 3
                else DOUBLE_BOND_RADIUS_A)[symbols[k]] for k in (i, j))


class _Step:
    """What an embedding is asked for: the structure as it is known, the graph
    wanted and the one known, and what each atom lacks in both."""

    def __init__(self, start, symbols, bonds, mobile, cell, pbc, known_at, known_bonds):
        self.start, self.symbols, self.known_at = start, symbols, known_at
        self.n = n = len(start)
        self.mobile = mobile = np.array(sorted(set(mobile)), int)
        bonds = list(bonds)
        if not {*mobile.tolist(), *(i for b in bonds for i in b)} <= set(range(n)):
            raise ValueError(f"the mobile atoms and the bonds must be of the {n} atoms given")
        self.is_mobile = np.zeros(n, bool)
        self.is_mobile[mobile] = True
        self.pbc = np.asarray(pbc, bool)
        self.cell = spanning_cell(np.eye(3) if cell is None else cell, self.pbc)
        self.bonds = sorted({(min(b), max(b)) for b in bonds})
        self.covalent = np.array([covalent_radius(s) for s in symbols])
        # every reference distance from a mobile atom, in one call
        self._row = {i: k for k, i in enumerate(mobile.tolist())}
        self._table = np.linalg.norm(
            self.image(known_at[None] - known_at[mobile][:, None]), axis=-1)
        self.known = self._known(known_bonds)
        self.nb = bonded_neighbors(range(n), self.bonds)
        self.old = bonded_neighbors(range(n), self.known)
        self.short, self.was_short = (
            [max(0, STANDARD_VALENCE.get(s, 0) - len(near[i])) for i, s in enumerate(symbols)]
            for near in (self.nb, self.old))

    def image(self, d):
        return minimum_image(d, self.cell, self.pbc)

    def moves(self, *atoms) -> bool:
        """Whether any of ``atoms`` is mobile."""
        return any(self.is_mobile[i] for i in atoms)

    def distance(self, i, j) -> float:
        """In the reference."""
        row, table = self._row, self._table
        if i in row or j in row:
            return float(table[row[i], j] if i in row else table[row[j], i])
        return float(np.linalg.norm(self.image(self.known_at[j] - self.known_at[i])))

    def lengths(self, some, x):
        some = np.array(some, int).reshape(-1, 2)
        return np.linalg.norm(self.image(x[some[:, 1]] - x[some[:, 0]]), axis=1)

    def bonded_within(self, i, j):
        """How near ``i`` and ``j`` are read as bonded, A."""
        return BOND_SCALE * (self.covalent[i] + self.covalent[j])

    def apart(self, i, j) -> float:
        """How far a pair the graph does not bond must stay: beyond a bond."""
        if is_metal(self.symbols[i]) and is_metal(self.symbols[j]):
            return 0.0
        return APART_SCALE * (self.covalent[i] + self.covalent[j])

    def _known(self, known_bonds) -> set:
        """The bonds of the reference: those given, or those of the graph it shows."""
        if known_bonds is not None:
            return {(min(b), max(b)) for b in known_bonds}
        known = {(i, j) for i, j in self.bonds if self.moves(i, j)
                 and self.distance(i, j) < self.bonded_within(i, j)}
        return known | {b for b in self.bonds if not self.moves(*b)}


def _bond_springs(step: _Step) -> dict:
    """``{pair: (length, stiffness, whether it is only a lower bound)}`` of the
    bonds of a mobile atom: as long as they were, or as radii make them."""
    symbols = step.symbols
    look = set(step.mobile.tolist()) | {
        k for i in step.mobile.tolist() for k in step.nb[i] | step.old[i]}
    look = [i for i in sorted(look) if step.short[i] or step.was_short[i]]
    names = dict(enumerate(symbols))
    order = multiple_bonds(names, step.nb, look)
    was = multiple_bonds(names, step.old, look)
    springs: dict = {}
    for i, j in step.bonds:
        if not step.moves(i, j):
            continue
        length = _multiple_length(symbols, i, j, step.short, order)
        changed = order.get((i, j), 1) != was.get((i, j), 1)
        if (i, j) in step.known and not changed:
            length = step.distance(i, j)
        elif symbols[i] == symbols[j] == "H":
            length = _H2_A
        springs[i, j] = (length, 10.0, False)
    return springs


def _add_angle_springs(step: _Step, springs: dict) -> None:
    """Between two neighbors of one center: at the distance they had, when the
    center keeps its neighbors, or that its number of them gives."""

    def bond_length(i, j):
        pair = (min(i, j), max(i, j))
        return springs[pair][0] if pair in springs else step.distance(*pair)

    nb = step.nb
    for c in range(step.n):
        around = sorted(nb[c])
        if len(around) < 2 or not step.moves(c, *around):
            continue
        kept = nb[c] == step.old[c]
        degrees, exact = _angle(step.symbols, c, around, step.short[c])
        for i, j in combinations(around, 2):
            if j in nb[i] or not step.moves(i, j):
                continue
            if kept:
                new = (step.distance(i, j), 5.0, False)
            else:
                a = bond_length(i, c)
                b = bond_length(j, c)
                new = (np.sqrt(a * a + b * b - 2 * a * b * np.cos(
                    np.deg2rad(degrees))), 2.0, not exact)
            if (i, j) in springs:            # opposite corners of a square
                first = springs[i, j]
                new = min(first, new) if kept else (min(first[0], new[0]), 2.0, True)
            if new[0] < step.apart(i, j):    # two bonds apart is not bonded,
                new = (step.apart(i, j), 10.0, True)    # held as hard as a bond
            springs[i, j] = new


def _add_planar_springs(step: _Step, springs: dict) -> None:
    """A kept double bond keeps its substituents in plane."""
    nb, short, was_short = step.nb, step.short, step.was_short
    for i, j in step.known & set(step.bonds):
        if min(short[i], was_short[i], short[j], was_short[j]) > 0:
            for a in nb[i] - {j}:
                for b in nb[j] - {i}:
                    pair = (min(a, b), max(a, b))
                    if a != b and pair not in springs and step.moves(a, b):
                        springs[pair] = (step.distance(a, b), 2.0, False)


def _add_contact_springs(step: _Step, springs: dict, contacts, near: set) -> dict:
    """The pairs of ``contacts`` not in ``near``, held at their distance; they
    alone, ``{pair: spring}``."""
    held: dict = {}
    for (i, j), d in (contacts or {}).items():
        pair = (min(i, j), max(i, j))
        if pair not in near and step.moves(i, j):
            springs[pair] = held[pair] = (float(d), 2.0, False)
    return held


class _Crowding:
    """How far each pair the graph does not bond keeps apart, and the pairs
    near enough for that to matter.  ``near`` -- the pairs springs hold, or
    bonds; ``held_near`` -- the springs of the contacts asked for."""

    def __init__(self, step: _Step, near: set, held_near: dict):
        self.step, self.near, self.held_near = step, near, held_near
        self.piece_of = {i: k for k, piece in enumerate(
            connected_pieces(range(step.n), step.known & set(step.bonds))) for i in piece}
        self.polar_h = [s == "H" and any(step.symbols[k] in _POLAR for k in step.nb[i])
                        for i, s in enumerate(step.symbols)]
        self.widest = max(contact_radius(s) for s in step.symbols)
        self.floors: dict = {}

    def floor(self, i, j):
        """What pair ``i, j`` keeps apart."""
        step, symbols, polar_h = self.step, self.step.symbols, self.polar_h
        d = contact_distance(symbols[i], symbols[j], hydrogen_bond=(
            (polar_h[i] and symbols[j] in _POLAR) or (polar_h[j] and symbols[i] in _POLAR)))
        pair = (min(i, j), max(i, j))
        if pair in self.held_near:
            return min(d, self.held_near[pair][0])
        if self.piece_of[i] == self.piece_of[j] and step.moves(i, j):
            was = step.distance(i, j)
            if was > step.bonded_within(i, j):
                d = min(d, was)
        return max(d, step.apart(i, j))

    def pairs(self, x, margin):
        """Pairs near enough to matter: ``i, j, image shift, floor``."""
        step, floors = self.step, self.floors
        i, j, shift = neighbors_within(x, CONTACT_SCALE * 2 * self.widest + margin,
                                       cell=step.cell, pbc=step.pbc, of=step.mobile)
        d = x[j] - x[i]
        nearest = np.abs(d + shift - step.image(d)).max(axis=1) < 1e-6
        keep, low = [], []
        for k, (a, b) in enumerate(zip(i.tolist(), j.tolist())):
            pair = (min(a, b), max(a, b))
            if pair in self.near and nearest[k]:   # its other images do repel
                continue
            if pair not in floors:
                floors[pair] = self.floor(a, b)
            keep.append(k)
            low.append(floors[pair])
        return i[keep], j[keep], shift[keep], np.array(low)


def _minimized(step: _Step, springs: tuple, crowding: _Crowding, x, repulsion, iterations):
    """``x`` with the mobile atoms where the springs, ``(pairs, target,
    stiffness, only a lower bound)``, and the crowding of ``x`` pull them."""
    pairs, target, stiff, lower = springs
    n, mobile = step.n, step.mobile
    i, j, shift, low = crowding.pairs(x, 1.5)
    d = x[pairs[:, 1]] - x[pairs[:, 0]]
    fixed_image = step.image(d) - d
    a, b = np.r_[pairs[:, 0], i], np.r_[pairs[:, 1], j]
    moved = np.r_[fixed_image, shift]
    d0, k = np.r_[target, low], np.r_[stiff, np.full(len(low), repulsion)]
    one_sided = np.r_[lower, np.ones(len(low), bool)]
    if compiled() is not None:
        at = compiled().Springs(x, mobile, a, b, moved, d0, k, one_sided)
        return _descended(lambda v: at.energy(v, threads()), x, mobile, iterations)
    # by component, and all ends in one sum: called tens of thousands of times
    y, moved, twice = x.T.copy(), moved.T, 2 * k
    all_one = np.zeros(len(a), int)
    ends = (np.concatenate([b, a]) + n * np.arange(3)[:, None]).ravel()

    def energy(v):
        y[:, mobile] = v.reshape(-1, 3).T
        d = y[:, b] - y[:, a] + moved
        r = np.maximum(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-9)
        off = r - d0
        off[one_sided & (off > 0)] = 0.0
        g = twice * off / r * d
        grad = np.bincount(ends, np.concatenate([g, -g], axis=1).ravel(), 3 * n)
        # added in turn, as the gradient is: a library's product rounds its own way
        return (float(np.bincount(all_one, k * off**2, 1)[0]),
                grad.reshape(3, n)[:, mobile].T.ravel())

    return _descended(energy, x, mobile, iterations)


def _descended(energy, x, mobile, iterations):
    """``x`` with ``mobile`` at a minimum of ``energy(flat positions)``."""
    from scipy.optimize import minimize
    out = minimize(energy, x[mobile].ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=iterations))
    placed = x.copy()
    placed[mobile] = out.x.reshape(-1, 3)
    return placed


def _inverted(step: _Step, x) -> list:
    """The centers of four that keep their neighbors and are mirror images."""
    nb = step.nb

    def handedness(c, at):
        a, b, d = (step.image(at[k] - at[c]) for k in sorted(nb[c])[:3])
        return np.linalg.det([a, b, d]) / np.prod([np.linalg.norm(v) for v in (a, b, d)])

    return [c for c in range(step.n) if len(nb[c]) == 4 and nb[c] == step.old[c]
            and step.moves(c, *nb[c])
            and handedness(c, x) * handedness(c, step.known_at) < 0]


def _judged(step: _Step, crowding: _Crowding, lengths_wanted: dict, x) -> Embedding:
    """``x`` with what is right and wrong about it."""
    i, j, shift, low = crowding.pairs(x, 0.0)
    r = np.linalg.norm(x[j] - x[i] + shift, axis=1)
    closest, pair = np.inf, ()
    if len(r):
        k = int(np.argmin(r / low))
        closest, pair = float(r[k] / low[k]), (int(i[k]), int(j[k]))
    touching = r < step.bonded_within(i, j)
    bonded = {(min(a, b), max(a, b))
              for a, b in zip(i[touching].tolist(), j[touching].tolist())}
    close = [p for p in crowding.near if step.moves(*p)]
    bonded |= {p for p, d in zip(close, step.lengths(close, x)) if d < step.bonded_within(*p)}
    wanted = {b for b in step.bonds if step.moves(*b)}
    stretch = max((abs(d / lengths_wanted[b] - 1) for b, d in zip(
        lengths_wanted, step.lengths(list(lengths_wanted), x))), default=0.0)
    return Embedding(x, tuple(sorted(wanted - bonded)), tuple(sorted(bonded - wanted)),
                     closest, pair, stretch, tuple(_inverted(step, x)))


def embed_graph(positions: ArrayLike, symbols: Sequence[str], bonds: Iterable,
                mobile: Iterable, *, cell: ArrayLike | None = None,
                pbc: Sequence[bool] = (False, False, False),
                reference: np.ndarray | None = None,
                known_bonds: Iterable | None = None, contacts: Mapping | None = None,
                roles: StructureRoles | None = None, max_iterations: int = 300,
                restarts: int = 0, seed: int = 0, n_workers: int = 1) -> Embedding:
    """Move the ``mobile`` atoms so that the structure has the graph ``bonds``.

    ``positions`` are the start.  ``reference`` (default: the start) is a
    structure with the graph ``known_bonds`` (default: the bonds of ``bonds``
    it shows): what the two graphs share keeps its lengths and angles.
    ``contacts`` -- ``{(i, j): distance}`` of pairs to hold near each other
    without a bond.  Indices throughout; everything not mobile is held.
    ``roles`` -- what the atoms are there for: a substrate, an inhibitor, a
    spectator and a frozen atom are held even when ``mobile`` names them, and
    keep the others off; with ``restarts`` each group of ligand atoms turns by
    itself, whatever else it is bonded to.

    The springs have local minima: an atom can be held on the wrong side of
    its neighbors.  With ``restarts``, a result that is not
    :meth:`~Embedding.sound` is tried again that many times, each mobile piece
    of the graph turned at random (from ``seed``) about the held atoms it is
    bonded to, or moved aside when it is bonded to none, and the best result is
    kept: fewest wrong bonds and inverted centers, then the farthest closest
    contact.  ``n_workers`` processes try them side by side, to the same result,
    from :data:`LEAST_RESTARTS` on.
    """
    symbols = list(symbols)
    start = check_positions(positions, len(symbols)).copy()
    if roles is not None:
        mobile = {int(i) for i in mobile} - roles.obstacles
    known_at = start if reference is None else check_positions(
        reference, len(symbols), what="the reference positions").copy()
    step = _Step(start, symbols, bonds, mobile, cell, pbc, known_at, known_bonds)
    if not step.mobile.size:
        return Embedding(start, (), (), np.inf, (), 0.0, ())
    springs = _bond_springs(step)
    lengths_wanted = {b: v[0] for b, v in springs.items()}
    _add_angle_springs(step, springs)
    _add_planar_springs(step, springs)
    near = set(springs) | set(step.bonds)
    crowding = _Crowding(step, near, _add_contact_springs(step, springs, contacts, near))
    held_by = (np.array(list(springs), int).reshape(-1, 2),
               np.array([v[0] for v in springs.values()]),
               np.array([v[1] for v in springs.values()]),
               np.array([v[2] for v in springs.values()], bool))

    given = step, held_by, crowding, lengths_wanted, max_iterations
    best = _solved(*given, start.copy())
    if restarts and not best.sound():
        rng = np.random.default_rng(seed)
        moving = _turning_pieces(step, roles)
        again = (_turned(start, moving, step.nb, step.image, rng) for _ in range(restarts))
        # one after the other, those after a sound one are not looked at
        alone = effective_workers(n_workers, restarts, LEAST_RESTARTS) == 1
        for got in (map(partial(_solved, *given), again) if alone else
                    parallel_map(_solved, again, *given, n_workers=n_workers)):
            if _rank(got) < _rank(best):
                best = got
            if best.sound():
                break
    return best


def _solved(step, held_by, crowding, lengths_wanted, iterations, x) -> Embedding:
    """``x`` relaxed on the springs, and judged."""
    for repulsion in (0.5, 5.0, 5.0, 5.0):       # soft first, to pass by
        last = x
        x = _minimized(step, held_by, crowding, x, repulsion, iterations)
        if np.abs(x - last).max() < 0.01:
            break
    return _judged(step, crowding, lengths_wanted, x)


def _turning_pieces(step: _Step, roles) -> list:
    """What turns as one when an embedding is tried again: the mobile pieces of
    the graph, and then, by ``roles``, each ligand about what holds it."""
    mobile = np.flatnonzero(step.is_mobile).tolist()
    pieces = connected_pieces(mobile, step.bonds)
    if roles is None:
        return pieces
    own = [sorted(set(some) & set(mobile))
           for some in roles.groups_of(AtomRole.LIGAND).values()]
    return pieces + [p for p in own if p and p not in pieces]


def _rank(e: Embedding) -> tuple:
    """Smaller is better: wrong bonds and inverted centers, of equally many the
    fewer wrong bonds (an inverted center has the graph asked for), then
    crowding."""
    wrong = len(e.missing) + len(e.extra)
    return (wrong + len(e.inverted), wrong, -min(e.closest, 1.0), e.stretch)


def _turned(x, pieces, nb, image, rng):
    """``x`` with each of ``pieces``, in turn, turned at random about the atoms it
    is bonded to.  One bonded to none is turned about its own center and moved
    up to :data:`_FREE_SHIFT_A`: made between two atoms that bond when it
    leaves (the H2 of ``H3Si-SiH3 -> H2Si=SiH2 + H2``), it keeps them apart
    however it is turned."""
    from scipy.spatial.transform import Rotation
    x = x.copy()
    for piece in pieces:
        rows, inside = np.array(piece), set(piece)
        anchors = sorted({j for i in piece for j in nb[i]} - inside)
        if anchors:
            ref = x[anchors[0]]
            center = ref + np.mean([image(x[a] - ref) for a in anchors], axis=0)
        else:
            center = x[rows[0]] + image(x[rows] - x[rows[0]]).mean(axis=0)
        turn = Rotation.random(random_state=rng).as_matrix()
        x[rows] = center + image(x[rows] - center) @ turn.T
        if not anchors:
            aside = rng.normal(size=3)
            x[rows] += rng.uniform(0, _FREE_SHIFT_A) * aside / np.linalg.norm(aside)
    return x
