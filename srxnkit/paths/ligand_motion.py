"""First images of a band in which ligands go around their metal.

Images interpolated atom by atom know nothing of bonds.  A ligand that ends on
the other side of its metal is drawn straight through it, and two ligands
that trade places through each other.  How the two ends are numbered decides
whether that happens: the same two structures can need no ligand to move, or
all of them, by which of the equal ligands is called which.  Both are settled
here from the bond graph.

**Numbering** (:func:`match_ligands`).  Equal ligands on a metal, and equal
atoms in a ligand, may be exchanged without breaking a bond.  Of those
numberings the one with the least *path* is taken, not the least
displacement: the displacement is a straight line, which is the thing to be
avoided, and it can call two ligands of a turned molecule exchanged, which
inverts the metal.

**Images** (:func:`ligand_images`).  The molecule turns as a whole about its
metal, or the middle of its metals when ligands bridge them; in the frame that turns with it each ligand turns about the metal, all
of its donors together, so that a chelate or a ring keeps every bond to the
metal.  What changes inside a ligand turns too: a methyl about its bond, a
whole branch about the link it hangs on.  Two directions on a sphere are joined by a family of rotations, one
for each axis that lies as far from the one as from the other.  Several are
tried for each ligand, and the set is taken in which no two ligands meet and
the way is short, a ligand's way within the molecule more than the molecule's
own, which strains nothing.  A ligand that leaves its metal, or an atom that is handed
over, moves in a straight line or, if something is in the way, a bowed one.

:func:`image_report` measures any set of images, whatever made it.

What is not known here is the energy: the images are where a band starts, not
where it ends.  Plain data throughout: symbols, positions, bonds as index
pairs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import islice, permutations, product
from math import factorial

import numpy as np

from ..graphs.bonds import (
    bonded_neighbors,
    bridge_bonds,
    connected_pieces,
    covalent_radius,
)
from ..graphs.contacts import contact_distance
from ..graphs.elements import is_metal
from ..graphs.relabeling import (
    fragment_map,
    metal_centers_and_fragments,
    unwrapped_piece,
)
from ..numerics import (
    check_positions,
    kabsch_rotation,
    minimum_image,
    rotation_about,
    rotation_onto,
    unit_vector,
)

__all__ = ["ImageReport", "image_report", "ligand_images", "match_ligands"]

#: price of overlap against path length: two atoms that come to half the
#: distance they should keep cost as much as moving every atom by a quarter of
#: this, A.  The worst moment counts, not the mean: a collision is short
OVERLAP_PRICE_A = 10.0

#: price of a ligand's way about its metal, seen from the molecule, over the
#: way itself: a molecule that turns as a whole strains nothing, a ligand that
#: moves against the others does
STRAIN_PRICE = 1.0

#: assignments of equal ligands looked at before the best are followed (7!)
ASSIGNMENTS_LISTED = 5040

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

#: maps of one ligand onto another tried for the numbering
MAPS_TRIED = 3

#: sideways bow tried for a piece no metal holds throughout, A
BOWS_A = (1.5, 3.0, 4.5, 6.0)


def _pairs(bonds) -> set:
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


def _axes(u, v) -> list:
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
class _Piece:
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


def _split(symbols, shared, mobile) -> list[_Piece]:
    centers, fragments = metal_centers_and_fragments(symbols, mobile, shared)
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
        out.append(_Piece(tuple(atoms), metal, donors, *_joints(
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
        # a few at a time: a slab has many atoms
        many = max(1, PAIRS_AT_ONCE // max(1, ways.shape[1] * ways.shape[2] * len(atoms)))
        for few in (some[k:k + many] for k in range(0, len(some), many)):
            # no other image of an atom can touch a piece small in the cell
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
            plans = [(*w, unit_vector(ua)) for w in _axes(unit_vector(ua), unit_vector(ub))]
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


def _chosen(alone, against, far) -> tuple[float, list]:
    """``(price, way for each piece)``, least in total: ``alone[p][w]`` the
    price of way ``w`` of piece ``p``, ``against(p, q, v)`` those of all ways
    of ``p`` together with way ``v`` of ``q``, ``far[p][w]`` the part of the
    price that is path.  Piece by piece from several starts, until nothing
    overlaps."""
    n = len(alone)
    best = (np.inf, [])
    starts = [[int(np.argmin(v)) for v in alone]]
    starts += [[w % len(v) for v in alone] for w in range(max(map(len, alone), default=0))]
    for pick in starts:
        for _ in range(20):
            before = list(pick)
            for p in range(n):
                price = alone[p] + sum(against(p, q, pick[q]) for q in range(n) if q != p)
                pick[p] = int(np.argmin(price))
            if pick == before:
                break
        total = sum(alone[p][pick[p]] for p in range(n)) + sum(
            against(p, q, pick[q])[pick[p]] for q in range(n) for p in range(q))
        if total < best[0] - 1e-9:
            best = (float(total), list(pick))
        if best[0] - sum(far[p][w] for p, w in enumerate(best[1])) < OVERLAP_LEFT_A:
            break
    return best


def _plan(symbols, a, b, shared, mobile, image, times) -> tuple[float, np.ndarray]:
    """``(price, positions at times)`` of the least-priced motion."""
    pieces = _split(symbols, shared, mobile)
    metals = [i for i in mobile if is_metal(symbols[i])]
    molecules = _molecules(metals, pieces, shared)
    home = {m: k for k, some in enumerate(molecules) for m in some}
    contacts = _Contacts(symbols, a, b, image)
    held = [i for i in range(len(symbols)) if i not in set(mobile)]
    straight = a[None] + times[:, None, None] * (b - a)[None]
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
                x[:, list(some)] = carried(k, _Piece(some, None, ()))[0]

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


def _setting(positions, final, symbols, held, cell, pbc):
    a, b = np.array(positions, float), np.array(final, float)
    if a.shape != b.shape or len(a) != len(symbols):
        raise ValueError("the ends and the symbols must describe the same atoms")
    check_positions(a)
    check_positions(b, what="the final positions")
    pbc = np.asarray(pbc, bool)
    cell = np.eye(3) if cell is None else np.asarray(cell, float)

    image = _Image(cell, pbc)
    held = set(held)
    return a, b, [i for i in range(len(a)) if i not in held], image


def _unwrapped(a, b, bonds, mobile, image) -> np.ndarray:
    """``b`` with every mobile piece whole and in the image nearest ``a``."""
    b = b.copy()
    for piece in connected_pieces(mobile, bonds):
        # from the metal, so that what it holds lies around it
        first = piece[0]
        b[first] = a[first] + image(b[first] - a[first])
        b[piece] = unwrapped_piece(b, piece, bonds, image)
    return b


def ligand_images(positions, final, symbols, bonds: Iterable,
                  bonds_final: Iterable | None = None, *, n_images: int = 7,
                  held: Iterable = (), cell=None, pbc=(False, False, False),
                  unwrap: bool = True) -> np.ndarray:
    """``(n_images + 2, atoms, 3)``: images from ``positions`` to ``final``,
    both included, atoms in one order (:func:`match_ligands` finds it).

    ``bonds`` and ``bonds_final`` are the graphs of the two ends (one, when no
    bond changes); what they share stays whole.  ``held`` atoms are the
    substrate, interpolated as they are.  In a periodic cell each molecule of
    the final end is taken in the image nearest the initial one, unless
    ``unwrap`` is false: then the ends are taken where they are.
    """
    if n_images < 1:
        raise ValueError("a band needs at least one image between its ends")
    a, b, mobile, image = _setting(positions, final, symbols, held, cell, pbc)
    first = _pairs(bonds)
    shared = first if bonds_final is None else first & _pairs(bonds_final)
    if unwrap:
        a = _unwrapped(a, a, shared, mobile, image)
        b = _unwrapped(a, b, shared, mobile, image)
        still = [i for i in range(len(a)) if i not in set(mobile)]
        b[still] = a[still] + image(b[still] - a[still])
    between = -(-PATH_STEPS // (n_images + 1))        # looked at between images too
    times = np.linspace(0.0, 1.0, (n_images + 1) * between + 1)
    _, x = _plan(symbols, a, b, shared, mobile, image, times)
    x = x[::between]
    x[0], x[-1] = a, b
    return x


def match_ligands(positions, final, symbols, bonds: Iterable,
                  bonds_final: Iterable, *, held: Iterable = (), keep: Iterable = (),
                  exchange_ligands: bool = True, cell=None, pbc=(False, False, False),
                  tried: int = 8) -> tuple[list[int], dict]:
    """``(order, record)``: ``final[order]`` is numbered like ``positions``.

    ``bonds_final`` is in the numbering of ``final``.  Exchanged are ligands
    with the same graph, the same donors and the same metal, and atoms within
    them; ``keep`` -- atoms whose numbers mean something: their ligands stay
    as they are, as does any piece with no equal at the other end (its bonds
    are what the step changes).  Metals keep their numbers.  With
    ``exchange_ligands`` false the numbers do say which ligand goes where, and
    only equal atoms inside a ligand are exchanged.  ``tried``
    assignments of the ligands, the best by superposition and the best by
    displacement, are followed through :func:`ligand_images`.

    ``record``: ``price`` of the numbering taken and ``given`` that of the
    numbering as it was (``None`` where its bonds do not even agree), A;
    ``assignments`` -- how many there were; ``exchanged`` -- atoms renumbered.
    """
    a, b, mobile, image = _setting(positions, final, symbols, held, cell, pbc)
    first, last, keep = _pairs(bonds), _pairs(bonds_final), set(keep)
    a = _unwrapped(a, a, first, mobile, image)
    b = _unwrapped(a, b, last, mobile, image)
    times = np.linspace(0.0, 1.0, PATH_STEPS + 1)
    # a donor is not the same as an atom of its element that is none
    here, there = _split(symbols, first, mobile), _split(symbols, last, mobile)
    donors = [{d for p in some for d in p.donors} for some in (here, there)]
    tag_a = [(s, i in donors[0]) for i, s in enumerate(symbols)]
    tag_b = [(s, i in donors[1]) for i, s in enumerate(symbols)]

    def onto(p, q, turn):
        """Atom maps of ligand ``p`` onto ``q`` after ``turn``, best first."""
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
                rotation_about(*_axes(unit_vector(ua), unit_vector(ub))[0])]
        found: dict = {}
        at_b = dict(zip(q.atoms, vb))
        for swing, twist in product(swings, np.deg2rad(np.arange(-150, 181, 30))):
            r = rotation_about(own, twist) @ swing @ turn
            at_a = dict(zip(p.atoms, va @ r.T))
            size = len(p.atoms)
            got = fragment_map_tagged(p, q, lambda i, j, at_a=at_a: float(
                ((at_b[j] - at_a[i]) ** 2).sum()))
            # the twist itself is a way to go: a little for each radian
            price = np.sqrt(got[0] / size) + 0.3 * abs(twist)
            key = tuple(sorted(got[1].items()))
            found[key] = min(price, found.get(key, np.inf))
        return [dict(k) for k in sorted(found, key=found.get)][:MAPS_TRIED]

    def fragment_map_tagged(p, q, sq):
        n = len(symbols)
        tags = tag_a + tag_b                  # one list, the final end shifted
        shifted = [(i + n, j + n) for i, j in last]
        got = fragment_map(tags, list(p.atoms), [j + n for j in q.atoms], first,
                           shifted, lambda i, j: sq(i, j - n), 200)
        return None if got is None else (got[0], {i: j - n for i, j in got[1].items()})

    same = {(k, h) for k, p in enumerate(here) for h, q in enumerate(there)
            if p.metal == q.metal
            and (exchange_ligands or set(p.atoms) == set(q.atoms))
            and fragment_map_tagged(p, q, lambda i, j: 0.0) is not None}
    # a piece without an equal is one the step changes: its atoms are named,
    # and so is the piece they are in at the other end
    for side, some in enumerate((here, there)):
        equal = {pair[side] for pair in same}
        keep |= {i for k, p in enumerate(some) if k not in equal for i in p.atoms}
    same = {(k, h) for k, h in same
            if not (keep & set(here[k].atoms) or keep & set(there[h].atoms))}
    kinds: dict = {}
    for k in range(len(here)):
        partners = tuple(h for h in range(len(there)) if (k, h) in same)
        if partners:
            kinds.setdefault(partners, []).append(k)
    free = {i for ks in kinds.values() for k in ks for i in here[k].atoms}
    if (free != {i for hs in kinds for h in hs for i in there[h].atoms}
            or any(len(h) != len(k) for h, k in kinds.items())):
        raise ValueError(
            "the pieces a step changes hold different atoms at the two ends: "
            "number those alike first")
    assignments = 1
    for h in kinds:
        assignments *= factorial(len(h))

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
        pa = np.array([spot(here[k], a) for k, _ in pairs if here[k].metal is not None])
        pb = np.array([spot(there[h], b) for k, h in pairs if here[k].metal is not None])
        moved = sum(float(((spot(here[k], a) - spot(there[h], b)) ** 2).sum())
                    for k, h in pairs)
        turn = _rotation(pa, pb) if len(pa) > 1 else np.eye(3)
        off = float(((pa @ turn.T - pb) ** 2).sum()) if len(pa) else moved
        ranked.append((off, moved, pairs, turn))
    chosen = sorted(ranked, key=lambda r: round(r[0], 2))[:tried]
    chosen += [r for r in sorted(ranked, key=lambda r: r[1])[:tried]
               if not any(r is c for c in chosen)]

    prices: dict = {}

    def price_of(maps):
        order = list(range(len(a)))
        for m in maps:
            for i, j in m.items():
                order[i] = j
        if tuple(order) not in prices:
            prices[tuple(order)] = _numbered_price(
                order, a, b, symbols, first, last, mobile, image, times)
        return prices[tuple(order)], order

    best, options = (np.inf, list(range(len(a)))), []
    for _, _, pairs, turn in chosen:
        for r in (turn, np.eye(3)):
            maps = [onto(here[k], there[h], r) for k, h in pairs]
            found = price_of([m[0] for m in maps])
            if found[0] < best[0] - 1e-6:
                best, options = found, maps
    pick = [m[0] for m in options]                 # then ligand by ligand
    for k, some in enumerate(options):
        for m in some[1:]:
            found = price_of([*pick[:k], m, *pick[k + 1:]])
            if found[0] < best[0] - 1e-6:
                best, pick[k] = found, m
    given = None
    as_given = list(range(len(a)))
    if all((i, j) in last or not (i in free and j in free) for i, j in first):
        given = _numbered_price(as_given, a, b, symbols, first, last, mobile, image, times)
        if given <= best[0] + 1e-6:
            best = (given, as_given)
    return best[1], dict(price=best[0], given=given, assignments=assignments,
                         exchanged=[i for i, j in enumerate(best[1]) if i != j])


def _numbered_price(order, a, b, symbols, first, last, mobile, image, times) -> float:
    back = {j: i for i, j in enumerate(order)}
    shared = first & _pairs((back[i], back[j]) for i, j in last)
    y = _unwrapped(a, b[order], shared, mobile, image)
    return _plan(symbols, a, y, shared, mobile, image, times)[0]


@dataclass(frozen=True)
class ImageReport:
    """What images do to the atoms, between images as well as at them.

    ``finite`` -- no coordinate is NaN or infinite; the rest is ``nan`` when
    one is.  ``closest`` -- the nearest any two atoms come, bonded or not, over
    the sum of their covalent radii, and ``closest_pair``.

    ``through_metal`` -- the nearest an atom comes to a metal, over the sum
    of their covalent radii or their distance at an end, if less (1: no nearer
    than a bond), and ``through_pair``;
    ``contact`` -- the nearest any two atoms not bonded come, over the
    distance they should keep, and ``contact_pair``; ``stretch`` and
    ``squeeze`` -- the longest and shortest a kept bond gets, over the
    lengths it has at the ends, and ``stretch_bond``, ``squeeze_bond``;
    ``length`` -- the root mean square path of the mobile atoms, A."""

    through_metal: float
    through_pair: tuple
    contact: float
    contact_pair: tuple
    stretch: float
    stretch_bond: tuple
    squeeze: float
    squeeze_bond: tuple
    length: float
    closest: float
    closest_pair: tuple
    finite: bool = True

    def sound(self) -> bool:
        """No atom inside a metal, no two atoms through each other, no bond
        torn or crushed."""
        return (self.finite and self.through_metal > 0.85 and self.contact > 0.6
                and self.stretch < 1.25 and self.squeeze > 0.75)


def image_report(images, symbols, bonds: Iterable, bonds_final: Iterable | None = None,
                 *, held: Iterable = (), cell=None,
                 pbc=(False, False, False)) -> ImageReport:
    """Measure ``images``, ``(images, atoms, 3)``, ends included.  Between two
    images every atom is taken to move in a straight line, so that a crossing
    is seen even when no image falls on it."""
    x = np.asarray(images, float)
    if not np.isfinite(x).all():
        nan = float("nan")
        return ImageReport(nan, (), nan, (), nan, (), nan, (), nan, nan, (), False)
    _, _, mobile, image = _setting(x[0], x[-1], symbols, held, cell, pbc)
    first = _pairs(bonds)
    last = first if bonds_final is None else _pairs(bonds_final)
    shared, either = first & last, first | last
    moving = set(mobile)
    i, j = np.triu_indices(len(symbols), 1)
    some = np.array([p in moving or q in moving for p, q in zip(i.tolist(), j.tolist())],
                    bool)
    i, j = i[some], j[some]
    d = image(x[:, j] - x[:, i])
    step = image(d[1:] - d[:-1])
    s = np.clip(-(d[:-1] * step).sum(-1) / np.maximum((step**2).sum(-1), 1e-12), 0, 1)
    nearest = np.linalg.norm(d[:-1] + s[..., None] * step, axis=-1).min(axis=0)
    r = np.linalg.norm(d, axis=-1)
    pairs = list(zip(i.tolist(), j.tolist()))
    metal = np.array([is_metal(symbols[p]) != is_metal(symbols[q]) for p, q in pairs])
    radius = np.array([covalent_radius(s) for s in symbols])
    kept = np.array([p in shared for p in pairs])
    # neighbors but one are held apart by their angle, not by contact
    near = bonded_neighbors(range(len(symbols)), either)
    loose = np.array([p not in either and not (near[p[0]] & near[p[1]]) for p in pairs])
    floor = np.array([contact_distance(symbols[p], symbols[q]) for p, q in pairs])
    floor = np.minimum(floor, np.minimum(r[0], r[-1]))

    def least(value, where):
        if not where.any():
            return float("inf"), ()
        k = int(np.flatnonzero(where)[np.argmin(value[where])])
        return float(value[k]), pairs[k]

    bond = np.minimum(radius[i] + radius[j], np.minimum(r[0], r[-1]))
    through = least(nearest / bond, metal)
    closest = least(nearest / (radius[i] + radius[j]), np.ones(len(pairs), bool))
    contact = least(nearest / floor, loose)
    longest = least(-r.max(axis=0) / np.maximum(r[0], r[-1]), kept)
    shortest = least(nearest / np.minimum(r[0], r[-1]), kept)
    path = np.linalg.norm(image(np.diff(x[:, mobile], axis=0)), axis=-1).sum(axis=0)
    return ImageReport(through[0], through[1], contact[0], contact[1],
                       -longest[0] if longest[1] else 1.0, longest[1],
                       shortest[0] if shortest[1] else 1.0, shortest[1],
                       float(np.sqrt((path**2).mean())) if len(path) else 0.0, *closest)
