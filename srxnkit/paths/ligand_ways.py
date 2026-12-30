"""How ligands go around their metal: the motions tried, and the cheapest.

**Pieces** (:func:`split_pieces`).  What the metals hold, with what turns
within each: a methyl about its bond, a whole branch about the link it hangs
on.

**Ways** (:func:`cheapest_motion`).  The molecule turns as a whole about its
metal, or the middle of its metals when ligands bridge them; in the frame that
turns with it each ligand turns about the metal, all of its donors together,
so that a chelate or a ring keeps every bond to the metal.  Two directions on
a sphere are joined by a family of rotations, one for each axis that lies as
far from the one as from the other.  Several are tried for each ligand, and
the set is taken in which no two ligands meet and the way is short, a ligand's
way within the molecule more than the molecule's own, which strains nothing.
A ligand that leaves its metal, or an atom that is handed over, moves in a
straight line or, if something is in the way, a bowed one.

:mod:`.ligand_motion` makes images of it, :mod:`.ligand_numbering` finds the
numbering for which it is least.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import bonded_neighbors, bridge_bonds, connected_pieces
from ..graphs.contacts import contact_distance
from ..graphs.elements import is_metal
from ..graphs.relabeling import metal_centers_and_fragments, unwrapped_piece
from ..graphs.roles import AtomRole, StructureRoles
from ..numerics import (
    check_positions,
    kabsch_rotation,
    minimum_image,
    rotation_about,
    rotation_onto,
    unit_vector,
)
from ..numerics.accel import compiled, threads
from ..numerics.primitives import compiled_lattice

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import ArrayLike

__all__ = [
    "Piece",
    "bond_set",
    "cheapest_motion",
    "checked_ends",
    "rotations_between",
    "split_pieces",
    "unwrapped_onto",
]

#: price of overlap against path length: two atoms that come to half the
#: distance they should keep cost as much as moving every atom by a quarter of
#: this, A.  The worst moment counts, not the mean: a collision is short
OVERLAP_PRICE_A = 10.0

#: price of a ligand's way about its metal, seen from the molecule, over the
#: way itself: a molecule that turns as a whole strains nothing, a ligand that
#: moves against the others does
STRAIN_PRICE = 1.0

#: least number of steps in which a path is looked at for collisions, however
#: few images are asked for
PATH_STEPS = 16

#: tilts of the rotation axis tried for a ligand, degrees; 0 is the great circle
AXIS_TILTS = (0.0, 30.0, -30.0, 60.0, -60.0)

#: turns about its own axis a ligand may make halfway and take back, degrees:
#: edge on, two amides pass where they would not face on
PASSING_TURNS = (0.0, 60.0, -60.0, 90.0)
#: only for a ligand that swings further than this, degrees, and only when
#: without them the overlap costs more than this, A
WIDE_SWING = 45.0
OVERLAP_LEFT_A = 0.1

#: distances between a piece and the others worked out in one go
PAIRS_AT_ONCE = 500_000

#: sideways bow tried for a piece no metal holds throughout, A
BOWS_A = (1.5, 3.0, 4.5, 6.0)


def bond_set(bonds: Iterable[tuple]) -> set:
    """``bonds`` as pairs of integers, the lower first."""
    return {(min(int(i), int(j)), max(int(i), int(j))) for i, j in bonds}


def _perpendicular(u):
    return unit_vector(np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))]))


def _rotation(a, b) -> np.ndarray:
    return kabsch_rotation(a, b)[0]


def _axis_angle(r) -> tuple[np.ndarray, float]:
    from scipy.spatial.transform import Rotation
    v = Rotation.from_matrix(r).as_rotvec()
    angle = float(np.linalg.norm(v))
    return (v / angle if angle > 1e-9 else np.array([0.0, 0.0, 1.0])), angle


def _turns(axis, angle, times) -> np.ndarray:
    return rotation_about(axis, angle * np.asarray(times))


def _angle_about(axis, a, b) -> float:
    """The turn about ``axis`` that takes ``a`` nearest ``b``; none when
    either lies on it."""
    a = a - np.outer(a @ axis, axis)
    b = b - np.outer(b @ axis, axis)
    turned, kept = (np.cross(a, b) @ axis).sum(), (a * b).sum()
    if np.hypot(turned, kept) < 1e-6 * max((a * a).sum(), (b * b).sum(), 1e-6):
        return 0.0
    return float(np.arctan2(turned, kept))


def rotations_between(u: np.ndarray, v: np.ndarray) -> list:
    """``(axis, angle)`` of rotations taking direction ``u`` to ``v``."""
    cos = float(np.clip(u @ v, -1.0, 1.0))
    if cos > np.cos(np.deg2rad(15.0)):
        normal = np.cross(u, v)
        if np.linalg.norm(normal) < 1e-9:
            return [(np.array([0.0, 0.0, 1.0]), 0.0)]
        return [(unit_vector(normal), float(np.arccos(cos)))]
    if cos < np.cos(np.deg2rad(165.0)):        # any side will do: try all
        first = _perpendicular(u) if np.linalg.norm(np.cross(u, v)) < 1e-6 \
            else unit_vector(np.cross(u, v))
        second = unit_vector(np.cross(first, u - v))
        tilts = np.deg2rad(np.arange(0, 360, 30))
    else:
        first, second = unit_vector(np.cross(u, v)), unit_vector(u + v)
        tilts = np.deg2rad(AXIS_TILTS)
    out = []
    for tilt in tilts:
        axis = np.cos(tilt) * first + np.sin(tilt) * second
        out.append((axis, _angle_about(axis, u[None], v[None])))
    return out


@dataclass(frozen=True)
class Piece:
    """Atoms that move as one; ``metal`` -- the one holding it at both ends,
    or ``None``; ``donors`` -- those of its atoms bound to that metal;
    ``core`` and ``joints`` -- what turns within it (:func:`_joints`);
    ``bridged`` -- the metals of a ligand that holds more than one."""

    atoms: tuple
    metal: int | None
    donors: tuple
    core: tuple = ()
    joints: tuple = ()
    bridged: tuple = ()


def _joints(atoms, bonds, roots) -> tuple[tuple, tuple]:
    """The parts of a piece that can turn about single links.

    A link is a bond that cuts the piece in two, with all of ``roots`` (by
    default an atom in the middle) on one side.  Returned are the rows in
    ``atoms`` of the part with the roots, the first atoms beyond its links
    included, and ``(before, joint, rows, outer joint)`` of every other part
    that has more than one atom, from the inside out: the link ``before-joint``,
    and the atoms carried when the part turns about ``joint``."""
    row = {i: k for k, i in enumerate(atoms)}
    near = bonded_neighbors(atoms, bonds)

    def steps(start):
        out, front = {i: 0 for i in start}, list(start)
        while front:
            front = [j for i in front for j in near[i]
                     if j not in out and not out.update({j: out[i] + 1})]
        return out

    roots = set(roots) or {min(atoms, key=lambda i: (max(steps([i]).values()), i))}
    first = min(roots)
    links = {frozenset(b) for b in bridge_bonds(atoms, bonds)}
    # a link between two roots does not turn: both sides are held
    before = {first: None}
    order = [first]
    for i in order:
        for j in sorted(near[i]):
            if j not in before:
                before[j] = i
                order.append(j)
    holds = set(roots)
    for i in reversed(order):
        if i in holds and before[i] is not None:
            holds.add(before[i])
    part, carried = {first: None}, {None: [first]}
    for i in order[1:]:
        up = before[i]
        carried[part[up]].append(i)
        if frozenset((up, i)) in links and i not in holds:
            part[i] = i
            carried[i] = []
        else:
            part[i] = part[up]
    core = tuple(row[i] for i in carried.pop(None))
    return core, tuple((row[before[k]], row[k], tuple(row[i] for i in rows),
                        None if part[before[k]] is None else row[part[before[k]]])
                       for k, rows in carried.items() if rows)


def _centers_and_ligands(symbols, mobile, shared, roles) -> tuple[list, list]:
    """:func:`~srxnkit.graphs.relabeling.metal_centers_and_fragments`, but where
    ``roles`` call an atom a ligand's, it is one, a metal or not, and a precursor's
    atom that holds a ligand is a center, a metal or not.  A group is a ligand of
    its own when a center holds it, whatever else it is bonded to."""
    if roles is None or not roles.of(AtomRole.LIGAND):
        return metal_centers_and_fragments(symbols, mobile, shared)
    of_ligand, named = roles.of(AtomRole.LIGAND), roles.group_of
    precursor = roles.of(AtomRole.PRECURSOR)
    near = bonded_neighbors(range(len(symbols)), shared)
    centers = [i for i in mobile if i not in of_ligand and (
        is_metal(symbols[i]) or i in precursor and near[i] & of_ligand)]
    rest, held = [i for i in mobile if i not in centers], set(centers)

    def alike(i, j):
        """Whether a bond joins atoms of one piece."""
        return named.get(i) == named.get(j) or not (i in named and j in named)

    pieces = connected_pieces(rest, [b for b in shared if alike(*b)])
    loose = {i for p in pieces if not any(near[i] & held for i in p) for i in p}
    return centers, connected_pieces(
        rest, [b for b in shared if alike(*b) or loose & set(b)])


def split_pieces(symbols: Sequence[str], shared: Iterable[tuple], mobile: Iterable[int],
                 roles: StructureRoles | None = None) -> list[Piece]:
    """The mobile atoms that are no metal, as the pieces the bonds ``shared``
    by both ends hold together, or as ``roles`` say."""
    centers, fragments = _centers_and_ligands(symbols, mobile, shared, roles)
    out = []
    for atoms in fragments:
        inside = set(atoms)
        held = {}
        for i, j in shared:
            for m, d in ((i, j), (j, i)):
                if m in centers and d in inside:
                    held.setdefault(m, []).append(d)
        # a ligand that bridges two metals goes with both, as they turn
        metal = next(iter(held)) if len(held) == 1 else None
        donors = tuple(sorted(held.get(metal, ())))
        roots = donors or sorted({d for some in held.values() for d in some})
        out.append(Piece(tuple(atoms), metal, donors, *_joints(
            atoms, [b for b in shared if inside.issuperset(b)], roots),
            bridged=tuple(sorted(held)) if len(held) > 1 else ()))
    return out


def _molecules(metals, pieces, shared) -> list[tuple]:
    """The metals of each molecule: those joined by a bond or a ligand."""
    links = [b for b in shared if set(b) <= set(metals)]
    links += [(p.bridged[0], m) for p in pieces for m in p.bridged[1:]]
    return [tuple(sorted(m)) for m in connected_pieces(metals, links)]


class _Image:
    """The shortest periodic image of displacements; ``half`` -- half the
    shortest lattice vector: nearer than this, an atom has no other image."""

    def __init__(self, cell, pbc):
        self.cell, self.pbc = cell, pbc
        steps = np.array([n for n in product(*((-1, 0, 1) if p else (0,) for p in pbc))
                          if any(n)], float).reshape(-1, 3)
        self.half = (np.linalg.norm(steps @ cell, axis=1).min() / 2
                     if len(steps) else np.inf)

    def __call__(self, d):
        return minimum_image(d, self.cell, self.pbc) if self.pbc.any() else d


def _length(v) -> np.ndarray:
    return np.sqrt(np.einsum("...i,...i->...", v, v))


class _Contacts:
    """What each pair of atoms should keep between them along the way: their
    contact distance, or less if they are nearer than that at an end."""

    def __init__(self, symbols, a, b, image):
        self.symbols, self.a, self.b, self.image = symbols, a, b, image

    def floor(self, some, others) -> np.ndarray:
        reach = np.array([[contact_distance(self.symbols[i], self.symbols[j])
                           for j in others] for i in some])
        for x in (self.a, self.b):
            d = self.image(x[None, list(others)] - x[list(some), None])
            reach = np.minimum(reach, np.linalg.norm(d, axis=-1))
        return np.maximum(reach, 1e-6)

    def overlap(self, ways, y, floor) -> np.ndarray:
        """The summed squared shortfall at its worst moment, for each of
        ``ways``, ``(ways, times, atoms, 3)``, against ``y``, ``(times, atoms,
        3)``."""
        out = np.zeros(len(ways))
        # atoms out of reach of the whole piece at every time are left out
        center = ways.mean(axis=2, keepdims=True)
        around = ways - center
        size = _length(around).max(axis=(1, 2))
        seen = self.image(y[None] - center)
        reach = size[:, None] + floor.max(axis=0, initial=0.0)
        near = _length(seen).min(axis=1) < reach
        some, atoms = np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))
        # no other image of an atom can touch a piece small in the cell
        whole = not len(some) or reach[some][:, atoms].max(initial=0.0) < self.image.half
        if compiled() is not None:
            shape = (len(some), len(y), len(atoms), 3)
            out[some] = compiled().worst_overlap(
                seen[some][:, :, atoms] if whole
                else np.broadcast_to(y[:, atoms], shape),
                around[some] if whole else ways[some], floor[:, atoms],
                None if whole else compiled_lattice(self.image.cell, self.image.pbc),
                threads())
            return out
        # a few at a time: a slab has many atoms
        many = max(1, PAIRS_AT_ONCE // max(1, ways.shape[1] * ways.shape[2] * len(atoms)))
        for few in (some[k:k + many] for k in range(0, len(some), many)):
            d = (seen[few][:, :, None, atoms] - around[few][:, :, :, None]
                 if reach[few][:, atoms].max() < self.image.half
                 else self.image(y[None, :, None, atoms] - ways[few][:, :, :, None]))
            out[few] = (np.maximum(0.0, 1.0 - _length(d) / floor[:, atoms]) ** 2).sum(
                axis=(2, 3)).max(axis=1)
        return out

    def crushed(self, ways, floor) -> np.ndarray:
        """The same among the atoms of one piece: a methyl whose hydrogens
        are numbered the other way round is flattened on its way."""
        i, j = np.triu_indices(ways.shape[2], 1)
        d = np.linalg.norm(ways[:, :, j] - ways[:, :, i], axis=-1)
        return (np.maximum(0.0, 1.0 - d / floor[i, j]) ** 2).sum(axis=2).max(axis=1)


def _reshaped(piece, va, vb, times) -> np.ndarray:
    """The piece's change of shape from ``va`` to ``vb``, ``(times, atoms, 3)``:
    each part beyond a link turns about it, carrying the parts beyond its own
    links, and only what no turn explains moves in straight lines."""
    x = va[None] + times[:, None, None] * (vb - va)[None]
    frames = {None: (np.eye(3), np.repeat(np.eye(3)[None], len(times), axis=0))}
    for before, joint, rows, outer in piece.joints:
        rows = list(rows)
        around = [before, *rows]
        a, b = va[around] - va[joint], vb[around] - vb[joint]
        r, spread = kabsch_rotation(a, b)
        end, way = frames[outer]
        if spread[1] < 1e-3 * spread[0]:             # on a line: no turn about it
            r = rotation_onto(end @ a[0], b[0]) @ end
        # its own turn, about an axis that goes with the part it hangs on
        way = way @ _turns(*_axis_angle(end.T @ r), times)
        frames[joint] = (r, way)
        left = (vb[rows] - vb[joint]) @ r - (va[rows] - va[joint])
        at = va[rows] - va[joint] + times[:, None, None] * left[None]
        x[:, rows] = x[:, [joint]] + np.einsum("tij,tkj->tki", way, at)
    return x


def _ways(piece, a, b, frame, center, times, passing) -> tuple[np.ndarray, np.ndarray]:
    """The motions tried for ``piece``, ``(ways, times, atoms, 3)``, and the
    way of its atoms in each as seen from the molecule, summed (0 for a piece
    of none).  ``frame``
    -- rotations of the molecule at ``times``; ``center`` -- its metal's
    positions; both ``None`` for a piece that belongs to no molecule.  ``passing`` -- whether
    to try the :data:`PASSING_TURNS`."""
    atoms = list(piece.atoms)
    if piece.metal is not None:
        va = a[atoms] - a[piece.metal]
        vb = (b[atoms] - b[piece.metal]) @ frame[-1]      # seen from the frame
        rows = [atoms.index(d) for d in piece.donors]
        ua, ub = va[rows].mean(axis=0), vb[rows].mean(axis=0)
        if min(np.linalg.norm(ua), np.linalg.norm(ub)) < 0.3:   # donors all round
            axis, angle = _axis_angle(_rotation(va, vb))
            plans = [(axis, angle, unit_vector(va[rows[0]]))]
        else:
            plans = [(*w, unit_vector(ua)) for w in rotations_between(unit_vector(ua), unit_vector(ub))]
        # by the part at the metal, when it lies off the axis
        fit = list(piece.core)
        for some in (va, vb):
            axis = some[rows].mean(axis=0)
            axis = axis / max(np.linalg.norm(axis), 1e-9)
            if np.linalg.norm(np.cross(some[fit], axis), axis=1).max() < 0.3:
                fit = list(range(len(atoms)))
        out, within = [], []
        for axis, angle, own in plans:
            end = rotation_about(axis, angle)
            twist = _angle_about(own, va[fit], (vb @ end)[fit])
            shape = _reshaped(piece, va, vb @ end @ rotation_about(own, twist), times)
            wide = passing and len(atoms) > 1 and abs(angle) > np.deg2rad(WIDE_SWING)
            swing = _turns(axis, angle, times)
            for aside in np.deg2rad(PASSING_TURNS if wide else (0.0,)):
                spin = np.array([rotation_about(own, twist * t + aside * np.sin(np.pi * t))
                                 for t in times])
                seen = np.einsum("tij,tkj->tki", swing @ spin, shape)
                within.append(np.linalg.norm(np.diff(seen, axis=0), axis=-1).sum())
                out.append(np.einsum("tij,tkj->tki", frame, seen) + center[:, None])
        return np.array(out), np.array(within)
    ca, cb = a[atoms].mean(axis=0), b[atoms].mean(axis=0)
    va, vb = a[atoms] - ca, b[atoms] - cb
    axis, angle = _axis_angle(_rotation(va, vb)) if len(atoms) > 1 else (np.eye(3)[2], 0.0)
    shape = _reshaped(piece, va, vb @ rotation_about(axis, angle), times)
    turned = np.einsum("tij,tkj->tki", _turns(axis, angle, times), shape)
    line = ca + times[:, None] * (cb - ca)
    out = [turned + line[:, None]]
    if np.linalg.norm(cb - ca) > 1.0:
        along = unit_vector(cb - ca)
        first = _perpendicular(along)
        second = np.cross(along, first)
        for bow, side in product(BOWS_A, np.deg2rad(np.arange(0, 360, 60))):
            off = bow * (np.cos(side) * first + np.sin(side) * second)
            out.append(out[0] + (np.sin(np.pi * times)[:, None] * off)[:, None])
    return np.array(out), np.zeros(len(out))


def _least(price) -> int:
    """The first of the ways that cost the least: mirror images cost the same
    but for the last digits, which are not to choose."""
    return int(np.argmin(np.round(price, 9)))


def _chosen(alone, against, far) -> tuple[float, list]:
    """``(price, way for each piece)``, least in total: ``alone[p][w]`` the
    price of way ``w`` of piece ``p``, ``against(p, q, v)`` those of all ways
    of ``p`` together with way ``v`` of ``q``, ``far[p][w]`` the part of the
    price that is path.  Piece by piece from several starts, until nothing
    overlaps."""
    n = len(alone)
    best = (np.inf, [])
    starts = [[_least(v) for v in alone]]
    starts += [[w % len(v) for v in alone] for w in range(max(map(len, alone), default=0))]
    for pick in starts:
        for _ in range(20):
            before = list(pick)
            for p in range(n):
                price = alone[p] + sum(against(p, q, pick[q]) for q in range(n) if q != p)
                pick[p] = _least(price)
            if pick == before:
                break
        total = sum(alone[p][pick[p]] for p in range(n)) + sum(
            against(p, q, pick[q])[pick[p]] for q in range(n) for p in range(q))
        if total < best[0] - 1e-9:
            best = (float(total), list(pick))
        if best[0] - sum(far[p][w] for p, w in enumerate(best[1])) < OVERLAP_LEFT_A:
            break
    return best


def cheapest_motion(symbols: Sequence[str], a: np.ndarray, b: np.ndarray,
                    shared: Iterable[tuple], mobile: Iterable[int], image: Callable,
                    times: np.ndarray,
                    roles: StructureRoles | None = None) -> tuple[float, np.ndarray]:
    """``(price, positions at times)`` of the least-priced motion: the straight one at no
    price when nothing is ``mobile``."""
    straight = a[None] + times[:, None, None] * (b - a)[None]
    if not len(mobile):
        return 0.0, straight
    pieces = split_pieces(symbols, shared, mobile, roles)
    inside = {i for p in pieces for i in p.atoms}
    metals = [i for i in mobile if i not in inside]
    molecules = _molecules(metals, pieces, shared)
    home = {m: k for k, some in enumerate(molecules) for m in some}
    contacts = _Contacts(symbols, a, b, image)
    held = [i for i in range(len(symbols)) if i not in set(mobile)]
    # a molecule turns about its metal, or the middle of its metals
    middle = [(a[list(some)].mean(axis=0), b[list(some)].mean(axis=0)) for some in molecules]
    choices = []                   # per molecule: the turns it may make
    for some, (ca, cb) in zip(molecules, middle):
        mine = [p for p in pieces if p.metal in some or set(p.bridged) & set(some)]
        own = list(some) if len(some) > 1 else []
        atoms = own + [i for p in mine for i in p.atoms]
        donors = own + [i for p in mine for i in p.donors]
        turns = [np.eye(3)]
        for some in (atoms, donors):
            if len(some) > 1:
                r = _rotation(a[some] - ca, b[some] - cb)
                if all(np.abs(r - s).max() > 0.05 for s in turns):
                    turns.append(r)
        choices.append(turns)

    if held:
        # only the substrate a detour could reach
        reach = max(contact_distance(symbols[i], symbols[j])
                    for i in {symbols[i]: i for i in mobile}.values()
                    for j in {symbols[j]: j for j in held}.values()) + max(BOWS_A)
        near = np.zeros(len(held), bool)
        for x in straight[::4]:
            d = np.linalg.norm(image(x[held][None] - x[mobile][:, None]), axis=-1)
            near |= (d < reach).any(axis=0)
        held = [i for i, keep in zip(held, near) if keep]
    still = held + metals

    @cache
    def floor_of(p, q):
        return contacts.floor(p.atoms, still if q is None else q.atoms)

    def priced(frames, passing):
        frame = [_turns(*_axis_angle(r), times) for r in frames]
        x = straight.copy()

        def carried(k, piece):
            """What goes with molecule ``k`` as it turns, and as seen from it."""
            rows, (ca, cb), f = list(piece.atoms), middle[k], frame[k]
            seen = _reshaped(piece, a[rows] - ca, (b[rows] - cb) @ f[-1], times)
            line = ca + times[:, None] * (cb - ca)
            return np.einsum("tij,tkj->tki", f, seen) + line[:, None], seen

        for k, some in enumerate(molecules):
            if len(some) > 1:
                x[:, list(some)] = carried(k, Piece(some, None, ()))[0]

        def ways_of(p):
            if p.bridged:
                way, seen = carried(home[p.bridged[0]], p)
                return way[None], np.array(
                    [np.linalg.norm(np.diff(seen, axis=0), axis=-1).sum()])
            if p.metal is None:
                return _ways(p, a, b, None, None, times, passing)
            return _ways(p, a, b, frame[home[p.metal]], x[:, p.metal], times, passing)

        ways, within = zip(*map(ways_of, pieces)) if pieces else ((), ())
        far = [(np.linalg.norm(np.diff(w, axis=1), axis=-1).sum(axis=(1, 2))
                + STRAIN_PRICE * v) / len(mobile) for w, v in zip(ways, within)]
        alone = []
        for p, w in zip(pieces, ways):
            bump = contacts.crushed(w, floor_of(p, p))
            if still:
                bump = bump + contacts.overlap(w, x[:, still], floor_of(p, None))
            alone.append(OVERLAP_PRICE_A * bump)
        alone = [f + v for f, v in zip(far, alone)]

        @cache
        def against(p, q, v):
            return OVERLAP_PRICE_A * contacts.overlap(
                ways[p], ways[q][v], floor_of(pieces[p], pieces[q]))

        price, pick = _chosen(alone, against, far)
        for p, w, k in zip(pieces, ways, pick):
            x[:, list(p.atoms)] = w[k]
        return price, x, price - sum(f[k] for f, k in zip(far, pick))

    def least(passing):
        return min((priced(f, passing) for f in product(*choices)), key=lambda r: r[0])

    best = least(False)
    if best[2] > OVERLAP_LEFT_A:
        best = min(best, least(True), key=lambda r: r[0])
    return best[:2]


def checked_ends(positions: ArrayLike, final: ArrayLike, symbols: Sequence[str],
                 held: Iterable[int], cell: ArrayLike | None, pbc: Sequence[bool],
                 roles: StructureRoles | None = None) -> tuple:
    """``(initial, final, mobile atoms, shortest periodic image)`` of two ends
    that describe the same atoms; the obstacles among ``roles`` are held too."""
    a, b = np.array(positions, float), np.array(final, float)
    if a.shape != b.shape or len(a) != len(symbols):
        raise ValueError("the ends and the symbols must describe the same atoms")
    check_positions(a)
    check_positions(b, what="the final positions")
    pbc = np.asarray(pbc, bool)
    cell = np.eye(3) if cell is None else np.asarray(cell, float)

    image = _Image(cell, pbc)
    held = set(held) if roles is None else set(held) | roles.obstacles
    return a, b, [i for i in range(len(a)) if i not in held], image


def unwrapped_onto(a: np.ndarray, b: np.ndarray, bonds: Iterable[tuple],
                   mobile: Iterable[int], image: Callable) -> np.ndarray:
    """``b`` with every mobile piece whole and in the image nearest ``a``."""
    b = b.copy()
    for piece in connected_pieces(mobile, bonds):
        # from the metal, so that what it holds lies around it
        first = piece[0]
        b[first] = a[first] + image(b[first] - a[first])
        b[piece] = unwrapped_piece(b, piece, bonds, image)
    return b
