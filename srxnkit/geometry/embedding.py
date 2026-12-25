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
from ..numerics import check_positions, minimum_image
from ..reactions import multiple_bonds

__all__ = ["APART_SCALE", "Embedding", "embed_graph"]

#: pairs not bonded are kept beyond this times their covalent distance, above
#: :data:`~srxnkit.graphs.bonds.BOND_SCALE` (1.2), where a bond is read
APART_SCALE = 1.3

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


def embed_graph(positions, symbols, bonds: Iterable, mobile: Iterable, *,
                cell=None, pbc=(False, False, False),
                reference=None, known_bonds: Iterable | None = None,
                contacts: Mapping | None = None,
                max_iterations: int = 300, restarts: int = 0,
                seed: int = 0) -> Embedding:
    """Move the ``mobile`` atoms so that the structure has the graph ``bonds``.

    ``positions`` are the start.  ``reference`` (default: the start) is a
    structure with the graph ``known_bonds`` (default: the bonds of ``bonds``
    it shows): what the two graphs share keeps its lengths and angles.
    ``contacts`` -- ``{(i, j): distance}`` of pairs to hold near each other
    without a bond.  Indices throughout; everything not mobile is held.

    The springs have local minima: an atom can be held on the wrong side of
    its neighbors.  With ``restarts``, a result that is not
    :meth:`~Embedding.sound` is tried again that many times, each mobile piece
    of the graph turned at random (from ``seed``) about the held atoms it is
    bonded to, or moved aside when it is bonded to none, and the best result is kept: fewest wrong bonds and inverted
    centers, then the farthest closest contact.
    """
    from scipy.optimize import minimize
    symbols = list(symbols)
    start = check_positions(positions, len(symbols)).copy()
    known_at = start if reference is None else check_positions(
        reference, len(symbols), what="the reference positions").copy()
    n = len(start)
    mobile = np.array(sorted(set(mobile)), int)
    bonds = list(bonds)
    if not {*mobile.tolist(), *(i for b in bonds for i in b)} <= set(range(n)):
        raise ValueError(f"the mobile atoms and the bonds must be of the {n} atoms given")
    is_mobile = np.zeros(n, bool)
    is_mobile[mobile] = True
    pbc = np.asarray(pbc, bool)
    cell = _spanning(np.eye(3) if cell is None else np.asarray(cell, float), pbc)
    bonds = sorted({(min(b), max(b)) for b in bonds})
    covalent = np.array([covalent_radius(s) for s in symbols])

    def image(d):
        return minimum_image(d, cell, pbc)

    # every reference distance from a mobile atom, in one call
    row = {i: k for k, i in enumerate(mobile.tolist())}
    table = np.linalg.norm(image(known_at[None] - known_at[mobile][:, None]), axis=-1)

    def distance(i, j):
        """In the reference."""
        if i in row or j in row:
            return float(table[row[i], j] if i in row else table[row[j], i])
        return float(np.linalg.norm(image(known_at[j] - known_at[i])))

    def lengths(some, x):
        some = np.array(some, int).reshape(-1, 2)
        return np.linalg.norm(image(x[some[:, 1]] - x[some[:, 0]]), axis=1)

    if known_bonds is None:
        known = {(i, j) for i, j in bonds if (is_mobile[i] or is_mobile[j])
                 and distance(i, j) < BOND_SCALE * (covalent[i] + covalent[j])}
        known |= {b for b in bonds if not (is_mobile[b[0]] or is_mobile[b[1]])}
    else:
        known = {(min(b), max(b)) for b in known_bonds}
    nb, old = bonded_neighbors(range(n), bonds), bonded_neighbors(range(n), known)
    short = [max(0, STANDARD_VALENCE.get(s, 0) - len(nb[i])) for i, s in enumerate(symbols)]
    was_short = [max(0, STANDARD_VALENCE.get(s, 0) - len(old[i])) for i, s in enumerate(symbols)]

    look = set(mobile.tolist()) | {k for i in mobile.tolist() for k in nb[i] | old[i]}
    look = [i for i in sorted(look) if short[i] or was_short[i]]
    names = dict(enumerate(symbols))
    order, was = multiple_bonds(names, nb, look), multiple_bonds(names, old, look)

    # springs: pair, distance, stiffness, and whether only a lower bound
    springs: dict = {}
    for i, j in bonds:
        if not (is_mobile[i] or is_mobile[j]):
            continue
        length = _multiple_length(symbols, i, j, short, order)
        changed = order.get((i, j), 1) != was.get((i, j), 1)
        if (i, j) in known and not changed:
            length = distance(i, j)
        elif symbols[i] == symbols[j] == "H":
            length = _H2_A
        springs[i, j] = (length, 10.0, False)

    def bond_length(i, j):
        pair = (min(i, j), max(i, j))
        return springs[pair][0] if pair in springs else distance(*pair)

    lengths_wanted = {b: v[0] for b, v in springs.items()}

    def apart(i, j):
        """How far a pair the graph does not bond must stay: beyond a bond."""
        if is_metal(symbols[i]) and is_metal(symbols[j]):
            return 0.0
        return APART_SCALE * (covalent[i] + covalent[j])
    for c in range(n):
        around = sorted(nb[c])
        if len(around) < 2 or not (is_mobile[c] or is_mobile[around].any()):
            continue
        kept = nb[c] == old[c]
        degrees, exact = _angle(symbols, c, around, short[c])
        for k, i in enumerate(around):
            for j in around[k + 1:]:
                if j in nb[i] or not (is_mobile[i] or is_mobile[j]):
                    continue
                if kept:
                    new = (distance(i, j), 5.0, False)
                else:
                    a = bond_length(i, c)
                    b = bond_length(j, c)
                    new = (np.sqrt(a * a + b * b - 2 * a * b * np.cos(
                        np.deg2rad(degrees))), 2.0, not exact)
                if (i, j) in springs:            # opposite corners of a square
                    first = springs[i, j]
                    new = min(first, new) if kept else (min(first[0], new[0]), 2.0, True)
                if new[0] < apart(i, j):         # two bonds apart is not bonded,
                    new = (apart(i, j), 10.0, True)    # held as hard as a bond
                springs[i, j] = new
    # a kept double bond keeps its substituents in plane
    for i, j in known & set(bonds):
        if min(short[i], was_short[i], short[j], was_short[j]) > 0:
            for a in nb[i] - {j}:
                for b in nb[j] - {i}:
                    pair = (min(a, b), max(a, b))
                    if a != b and pair not in springs and (is_mobile[a] or is_mobile[b]):
                        springs[pair] = (distance(a, b), 2.0, False)
    near = set(springs) | set(bonds)
    held_near: dict = {}
    for (i, j), d in (contacts or {}).items():
        pair = (min(i, j), max(i, j))
        if pair not in near and (is_mobile[i] or is_mobile[j]):
            springs[pair] = held_near[pair] = (float(d), 2.0, False)

    piece_of = {i: k for k, piece in enumerate(
        connected_pieces(range(n), known & set(bonds))) for i in piece}
    polar_h = [s == "H" and any(symbols[k] in _POLAR for k in nb[i])
               for i, s in enumerate(symbols)]
    wide = np.array([contact_radius(s) for s in symbols])

    def floor(i, j):
        """What pair ``i, j`` keeps apart."""
        d = contact_distance(symbols[i], symbols[j], hydrogen_bond=(
            (polar_h[i] and symbols[j] in _POLAR) or (polar_h[j] and symbols[i] in _POLAR)))
        pair = (min(i, j), max(i, j))
        if pair in held_near:
            return min(d, held_near[pair][0])
        if piece_of[i] == piece_of[j] and (is_mobile[i] or is_mobile[j]):
            was = distance(i, j)
            if was > BOND_SCALE * (covalent[i] + covalent[j]):
                d = min(d, was)
        return max(d, apart(i, j))

    pairs = np.array(list(springs), int).reshape(-1, 2)
    target = np.array([v[0] for v in springs.values()])
    stiff = np.array([v[1] for v in springs.values()])
    lower = np.array([v[2] for v in springs.values()], bool)
    floors: dict = {}

    def crowding(x, margin):
        """Pairs near enough to matter: ``i, j, image shift, floor``."""
        i, j, shift = _neighbors_within(x, mobile, is_mobile, cell, pbc,
                                        CONTACT_SCALE * 2 * wide.max() + margin)
        d = x[j] - x[i]
        nearest = np.abs(d + shift - image(d)).max(axis=1) < 1e-6
        keep, low = [], []
        for k, (a, b) in enumerate(zip(i.tolist(), j.tolist())):
            pair = (min(a, b), max(a, b))
            if pair in near and nearest[k]:   # its other images do repel
                continue
            if pair not in floors:
                floors[pair] = floor(a, b)
            keep.append(k)
            low.append(floors[pair])
        return i[keep], j[keep], shift[keep], np.array(low)

    def minimized(x, repulsion, iterations):
        i, j, shift, low = crowding(x, 1.5)
        d = x[pairs[:, 1]] - x[pairs[:, 0]]
        fixed_image = image(d) - d
        a, b = np.r_[pairs[:, 0], i], np.r_[pairs[:, 1], j]
        moved = np.r_[fixed_image, shift]
        d0, k = np.r_[target, low], np.r_[stiff, np.full(len(low), repulsion)]
        one_sided = np.r_[lower, np.ones(len(low), bool)]
        # by component, and all ends in one sum: called tens of thousands of times
        y, moved, twice = x.T.copy(), moved.T, 2 * k
        ends = (np.concatenate([b, a]) + n * np.arange(3)[:, None]).ravel()

        def energy(v):
            y[:, mobile] = v.reshape(-1, 3).T
            d = y[:, b] - y[:, a] + moved
            r = np.maximum(np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-9)
            off = r - d0
            off[one_sided & (off > 0)] = 0.0
            g = twice * off / r * d
            grad = np.bincount(ends, np.concatenate([g, -g], axis=1).ravel(), 3 * n)
            return float(k @ off**2), grad.reshape(3, n)[:, mobile].T.ravel()

        out = minimize(energy, x[mobile].ravel(), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=iterations))
        y = x.copy()
        y[mobile] = out.x.reshape(-1, 3)
        return y

    def judged(x):
        i, j, shift, low = crowding(x, 0.0)
        r = np.linalg.norm(x[j] - x[i] + shift, axis=1)
        closest, pair = np.inf, ()
        if len(r):
            k = int(np.argmin(r / low))
            closest, pair = float(r[k] / low[k]), (int(i[k]), int(j[k]))
        bonded = {(min(a, b), max(a, b)) for a, b in zip(
            i[r < BOND_SCALE * (covalent[i] + covalent[j])].tolist(),
            j[r < BOND_SCALE * (covalent[i] + covalent[j])].tolist())}
        close = [p for p in near if is_mobile[p[0]] or is_mobile[p[1]]]
        bonded |= {p for p, d in zip(close, lengths(close, x))
                   if d < BOND_SCALE * (covalent[p[0]] + covalent[p[1]])}
        wanted = {b for b in bonds if is_mobile[b[0]] or is_mobile[b[1]]}
        stretch = max((abs(d / lengths_wanted[b] - 1) for b, d in zip(
            lengths_wanted, lengths(list(lengths_wanted), x))), default=0.0)

        def handedness(c, at):
            a, b, d = (image(at[k] - at[c]) for k in sorted(nb[c])[:3])
            return np.linalg.det([a, b, d]) / np.prod([np.linalg.norm(v) for v in (a, b, d)])

        inverted = [c for c in range(n) if len(nb[c]) == 4 and nb[c] == old[c]
                    and (is_mobile[c] or is_mobile[sorted(nb[c])].any())
                    and handedness(c, x) * handedness(c, known_at) < 0]
        return Embedding(x, tuple(sorted(wanted - bonded)), tuple(sorted(bonded - wanted)),
                         closest, pair, stretch, tuple(inverted))

    if not mobile.size:
        return Embedding(start, (), (), np.inf, (), 0.0, ())

    def solved(x):
        for repulsion in (0.5, 5.0, 5.0, 5.0):       # soft first, to pass by
            last = x
            x = minimized(x, repulsion, max_iterations)
            if np.abs(x - last).max() < 0.01:
                break
        return judged(x)

    best = solved(start.copy())
    if restarts and not best.sound():
        rng = np.random.default_rng(seed)
        moving = connected_pieces(np.flatnonzero(is_mobile), bonds)
        for _ in range(restarts):
            got = solved(_turned(start, moving, nb, is_mobile, image, rng))
            if _rank(got) < _rank(best):
                best = got
            if best.sound():
                break
    return best



def _rank(e: Embedding) -> tuple:
    """Smaller is better: wrong bonds and inverted centers, of equally many the
    fewer wrong bonds (an inverted center has the graph asked for), then
    crowding."""
    wrong = len(e.missing) + len(e.extra)
    return (wrong + len(e.inverted), wrong, -min(e.closest, 1.0), e.stretch)


def _turned(x, pieces, nb, is_mobile, image, rng):
    """``x`` with each mobile piece turned at random about the held atoms it
    is bonded to.  One bonded to none is turned about its own center and moved
    up to :data:`_FREE_SHIFT_A`: made between two atoms that bond when it
    leaves (the H2 of ``H3Si-SiH3 -> H2Si=SiH2 + H2``), it keeps them apart
    however it is turned."""
    from scipy.spatial.transform import Rotation
    y = x.copy()
    for piece in pieces:
        anchors = sorted({j for i in piece for j in nb[i] if not is_mobile[j]})
        rows = np.array(piece)
        if anchors:
            ref = x[anchors[0]]
            center = ref + np.mean([image(x[a] - ref) for a in anchors], axis=0)
        else:
            center = x[rows[0]] + image(x[rows] - x[rows[0]]).mean(axis=0)
        turn = Rotation.random(random_state=rng).as_matrix()
        y[rows] = center + image(x[rows] - center) @ turn.T
        if not anchors:
            aside = rng.normal(size=3)
            y[rows] += rng.uniform(0, _FREE_SHIFT_A) * aside / np.linalg.norm(aside)
    return y


def _spanning(cell, pbc) -> np.ndarray:
    """``cell`` with each axis that is not periodic and has no length (a
    molecule's zero cell) replaced by a unit vector off the others, so that
    it can be inverted; a periodic axis is never changed."""
    cell = cell.copy()
    for k in range(3):
        if pbc[k] or np.linalg.norm(cell[k]) > 1e-8:
            continue
        others = cell[[m for m in range(3) if m != k]]
        _, _, vt = np.linalg.svd(np.vstack([others, np.zeros(3)]))
        cell[k] = vt[-1]
    if abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError("the cell's periodic axes do not span a lattice")
    return cell


def _neighbors_within(x, mobile, is_mobile, cell, pbc, cutoff):
    """Pairs of a mobile atom and any atom within ``cutoff``, every periodic
    image counted, each pair once: indices and the image's shift."""
    from scipy.spatial import cKDTree
    height = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    fractional = x @ np.linalg.inv(cell)
    spread = np.ptp(fractional, axis=0)
    counts = np.where(pbc, np.ceil(cutoff / height + spread).astype(int), 0)
    shifts = np.array([np.array(k) - counts for k in np.ndindex(*(2 * counts + 1))])
    low, high = x[mobile].min(axis=0) - cutoff, x[mobile].max(axis=0) + cutoff
    images = (x[None] + (shifts @ cell)[:, None]).reshape(-1, 3)
    inside = np.flatnonzero(((images >= low) & (images <= high)).all(axis=1))
    found = cKDTree(images[inside]).query_ball_point(x[mobile], cutoff)
    i = np.repeat(mobile, [len(f) for f in found])
    which = inside[np.concatenate(found).astype(int)] if len(i) else np.zeros(0, int)
    j, shift = which % len(x), shifts[which // len(x)] @ cell if len(i) else np.zeros((0, 3))
    order = shifts[which // len(x)] if len(i) else np.zeros((0, 3), int)
    forward = np.array([tuple(s) > (0, 0, 0) for s in order], bool).reshape(-1)
    itself = (order == 0).all(axis=1)
    once = np.where(is_mobile[j], np.where(i == j, forward, i < j), True)
    keep = once & ~(itself & (i == j))
    return i[keep], j[keep], shift[keep]
