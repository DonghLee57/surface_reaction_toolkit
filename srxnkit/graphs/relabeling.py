"""Relabeling a structure's atoms onto another's without breaking a bond.

Endpoints built or relaxed separately can number equivalent atoms
differently.  Matching them by least motion, element by element (a Hungarian
assignment per element), ignores bonds: the hydrogens of one methyl can be
given another's, and anything interpolated between the two tears every C-H
bond it exchanges.

Here only exchanges that keep every bond are admitted.  The atoms allowed to
move are split into the metal centers and the fragments the centers hold
(each ligand, each free molecule); fragments are matched to fragments of the
same graph, and inside a fragment the skeleton (atoms with more than one
bond) is mapped by its graph isomorphisms while the terminal atoms on each
skeleton atom -- a methyl's hydrogens, a CCl3's chlorines -- are assigned to
the least motion, which is exact for them because they are interchangeable
among themselves.  Fragments are then paired by least motion over those
costs, and the centers element by element.  Atoms of a fragment whose graph
has no partner in the other structure (bonds made or broken inside it) fall
back to least motion by element, and are listed.

In a periodic cell a fragment moves as one: its atoms all take the same
lattice image, the one that brings its center nearest.  Taking each atom to
its own nearest image would let one hydrogen of a methyl hop the other way
round a small cell, and find a "shorter" motion that tears it.

Everything here takes plain data -- symbols, positions, bonds as index
pairs -- so a band's endpoints and an adsorbate's hops share it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from srxnkit.numerics import minimum_image

from .bonds import bond_graph_isomorphisms, bonded_neighbors, connected_pieces
from .elements import is_metal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import ArrayLike

__all__ = [
    "ISOMORPHISM_LIMIT",
    "SAME_STATE_A",
    "fragment_map",
    "least_motion_relabeling",
    "metal_centers_and_fragments",
    "unwrapped_piece",
    "whole_piece",
]

#: skeleton isomorphisms tried per pair of fragments; a skeleton is the
#: atoms with more than one bond, so a tert-butyl has 6 and a
#: pentamethylcyclopentadienyl 10
ISOMORPHISM_LIMIT = 2000

#: two structures whose movable atoms all lie within this of their partners
#: are the same state (A)
SAME_STATE_A = 0.2


def unwrapped_piece(positions: ArrayLike, piece: Iterable[int], bonds: Iterable[tuple],
                    image: Callable) -> np.ndarray:
    """The positions of the connected ``piece``, each atom put bond by bond
    next to the one it is reached from, starting from the first atom where it
    stands.  ``image`` gives the shortest periodic image of a displacement.
    A piece bonded to its own image is cut open somewhere
    (:func:`whole_piece` refuses it)."""
    piece = [int(i) for i in piece]
    inside = set(piece)
    near = bonded_neighbors(piece, ((i, j) for i, j in bonds
                                    if i in inside and j in inside))
    x = np.asarray(positions, float)
    placed, stack = {piece[0]: x[piece[0]]}, [piece[0]]
    while stack:
        i = stack.pop()
        for j in near[i]:
            if j not in placed:
                placed[j] = placed[i] + image(x[j] - placed[i])
                stack.append(j)
    if len(placed) != len(piece):
        raise ValueError("the piece is not connected over these bonds")
    return np.array([placed[i] for i in piece])


def whole_piece(positions: ArrayLike, piece: Iterable[int], bonds: Iterable[tuple],
                cell: ArrayLike, pbc: Sequence[bool]) -> np.ndarray | None:
    """The positions of the connected ``piece``, each atom on the lattice image
    its bonds put it on, starting from the first atom where it stands; ``None``
    when the piece is bonded to its own image (a chain or a layer through the
    cell), which has no whole."""
    cell, pbc = np.asarray(cell, float), np.asarray(pbc, bool)

    def image(d):
        return minimum_image(d, cell, pbc)

    whole = unwrapped_piece(positions, piece, bonds, image)
    row = {int(i): k for k, i in enumerate(piece)}
    for i, j in bonds:
        if i in row and j in row:
            d = whole[row[j]] - whole[row[i]]
            if np.abs(d - image(d)).max() > 1.0e-6:
                return None
    return whole


def metal_centers_and_fragments(symbols: Sequence[str], movable: Iterable[int],
                                bonds: Iterable[tuple]) -> tuple:
    """``(centers, fragments)``: the metal atoms among ``movable``, and the
    connected pieces the rest of ``movable`` forms over ``bonds`` -- each
    ligand a center holds, each free molecule."""
    centers = [i for i in movable if is_metal(symbols[i])]
    rest = [i for i in movable if not is_metal(symbols[i])]
    return centers, connected_pieces(rest, bonds)


def _local(piece, bonds):
    index = {g: k for k, g in enumerate(piece)}
    return [(index[i], index[j]) for i, j in bonds if i in index and j in index]


def _hungarian(cost):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(cost)


def fragment_map(symbols: Sequence, piece_a: Sequence[int], piece_b: Sequence[int],
                 bonds_a: Iterable[tuple], bonds_b: Iterable[tuple], sq: Callable,
                 limit: float) -> tuple | None:
    """The bond-preserving map of fragment ``piece_a`` onto ``piece_b`` with
    the least summed squared displacement: ``(cost, {a: b}, truncated)``,
    or ``None`` when the two are not the same graph."""
    la, lb = _local(piece_a, bonds_a), _local(piece_b, bonds_b)
    sa, sb = [symbols[i] for i in piece_a], [symbols[i] for i in piece_b]
    if sorted(sa) != sorted(sb) or len(la) != len(lb):
        return None
    deg_a, deg_b = np.zeros(len(sa), int), np.zeros(len(sb), int)
    for i, j in la:
        deg_a[[i, j]] += 1
    for i, j in lb:
        deg_b[[i, j]] += 1
    if len(sa) <= 2 or (deg_a > 1).sum() == 0:
        skel_a, skel_b = list(range(len(sa))), list(range(len(sb)))
    else:
        skel_a = [k for k in range(len(sa)) if deg_a[k] > 1]
        skel_b = [k for k in range(len(sb)) if deg_b[k] > 1]
    if len(skel_a) != len(skel_b):
        return None
    # terminal atoms hang on one skeleton atom each
    def hanging(local, skel):
        on = {k: [] for k in skel}
        inside = set(skel)
        for i, j in local:
            if i in inside and j not in inside:
                on[i].append(j)
            elif j in inside and i not in inside:
                on[j].append(i)
        return on
    hang_a, hang_b = hanging(la, skel_a), hanging(lb, skel_b)
    ka = {k: n for n, k in enumerate(skel_a)}
    kb = {k: n for n, k in enumerate(skel_b)}
    skel_bonds_a = [(ka[i], ka[j]) for i, j in la if i in ka and j in ka]
    skel_bonds_b = [(kb[i], kb[j]) for i, j in lb if i in kb and j in kb]
    # a skeleton atom's color includes what hangs on it
    def label(sym, hang, k):
        return (sym[k], tuple(sorted(sym[t] for t in hang.get(k, []))))
    best, tried = None, 0
    for m in bond_graph_isomorphisms(
            [label(sa, hang_a, k) for k in skel_a], skel_bonds_a,
            [label(sb, hang_b, k) for k in skel_b], skel_bonds_b):
        tried += 1
        mapping, cost = {}, 0.0
        for n, k in enumerate(skel_a):
            j = skel_b[m[n]]
            mapping[piece_a[k]] = piece_b[j]
            cost += sq(piece_a[k], piece_b[j])
            ta, tb = hang_a.get(k, []), hang_b.get(j, [])
            for element in {sa[t] for t in ta}:
                xa = [t for t in ta if sa[t] == element]
                xb = [t for t in tb if sb[t] == element]
                c = np.array([[sq(piece_a[p], piece_b[q]) for q in xb] for p in xa])
                rows, cols = _hungarian(c)
                cost += float(c[rows, cols].sum())
                for r, q in zip(rows, cols):
                    mapping[piece_a[xa[r]]] = piece_b[xb[q]]
        if best is None or cost < best[0]:
            best = (cost, mapping)
        if tried >= limit:
            break
    if best is None:
        return None
    return best[0], best[1], tried >= limit


class _Displacements:
    """Squared displacements from ``xa`` to ``xb``, to the nearest periodic
    image when there is a cell and something periodic."""

    def __init__(self, xa, xb, cell, pbc):
        self.xa, self.xb = xa, xb
        self.periodic = cell is not None and pbc is not None and bool(np.any(pbc))
        self.cell = None if cell is None else np.asarray(cell, float)
        self.pbc = np.asarray(pbc, bool) if self.periodic else pbc

    def squared(self, i, j) -> float:
        d = self.xb[j] - self.xa[i]
        if self.periodic:
            d = minimum_image(d, self.cell, self.pbc)
        return float(d @ d)

    def between_pieces(self, piece_a, whole_a, piece_b, whole_b):
        """``squared`` with ``piece_b`` moved as one, ``whole_*`` the pieces
        unwrapped.  A lattice shift enters their sum only through the centers'
        displacement, whatever the numbering, so the nearest center is the
        least motion."""
        if whole_a is None or whole_b is None:
            return self.squared
        d = whole_b.mean(axis=0) - whole_a.mean(axis=0)
        b = whole_b + minimum_image(d, self.cell, self.pbc) - d
        at_a, at_b = dict(zip(piece_a, whole_a)), dict(zip(piece_b, b))
        return lambda i, j: float((at_b[j] - at_a[i]) @ (at_b[j] - at_a[i]))


def _matched_fragments(symbols, frags_a, frags_b, bonds_a, bonds_b,
                       moves: _Displacements, limit: int) -> tuple:
    """``({fragment: (partner, atom map)}, truncated)``: the fragments of the
    two ends paired to the least motion."""
    def whole(x, frags, bonds):
        return [whole_piece(x, f, bonds, moves.cell, moves.pbc) if moves.periodic else None
                for f in frags]

    whole_a, whole_b = whole(moves.xa, frags_a, bonds_a), whole(moves.xb, frags_b, bonds_b)
    big = 1.0e12
    cost = np.full((len(frags_a), len(frags_b)), big)
    maps, truncated = {}, False
    for p, fa in enumerate(frags_a):
        for q, fb in enumerate(frags_b):
            got = fragment_map(symbols, fa, fb, bonds_a, bonds_b,
                               moves.between_pieces(fa, whole_a[p], fb, whole_b[q]), limit)
            if got is not None:
                cost[p, q], maps[p, q] = got[0], got[1]
                truncated |= got[2]
    if not (frags_a and frags_b):
        return {}, truncated
    return {p: (q, maps[p, q]) for p, q in zip(*_hungarian(cost))
            if cost[p, q] < big}, truncated


def _why_kept(perm, movable, squared) -> str | None:
    """Why the numbering as given is better left than changed to ``perm``;
    ``None`` when it is not."""
    moved = {i: j for i, j in enumerate(perm) if j != i}
    if set(moved) != set(moved.values()):
        return ("the fragments to exchange do not close on themselves; "
                "the numbering is kept as given")
    if moved:
        given = max(squared(i, i) for i in movable) ** 0.5
        after = max(squared(i, perm[i]) for i in movable) ** 0.5
        if after < SAME_STATE_A <= given:
            return (f"relabeled, the endpoints would be the same state "
                    f"(largest displacement {given:.2f} -> {after:.2f} A): "
                    "the numbering asks for this motion and is kept")
    return None


def _match_singly(perm, leftover_a, leftover_b, symbols, squared) -> None:
    """Pair the atoms of no matched fragment, element by element, in ``perm``."""
    for element in sorted({symbols[i] for i in leftover_a}):
        ia = [i for i in leftover_a if symbols[i] == element]
        ib = [j for j in leftover_b if symbols[j] == element]
        if len(ia) != len(ib):
            raise ValueError(f"the endpoints hold different numbers of {element} "
                             "among the movable atoms")
        for r, k in zip(*_hungarian(np.array([[squared(i, j) for j in ib] for i in ia]))):
            perm[ia[r]] = ib[k]


def least_motion_relabeling(symbols: Sequence[str], x_reference: np.ndarray,
                            x_other: np.ndarray, bonds_reference: Iterable[tuple],
                            bonds_other: Iterable[tuple] | None = None, *,
                            movable: Iterable[int] | None = None,
                            cell: ArrayLike | None = None,
                            pbc: Sequence[bool] | None = None,
                            limit: int = ISOMORPHISM_LIMIT,
                            keep_numbering: bool = False) -> tuple:
    """``(perm, record)``: atom ``i`` of the reference is atom ``perm[i]`` of
    the other, chosen to the least summed squared displacement among the
    relabelings that keep every bond (see the module docstring).

    ``bonds_*`` are global index pairs; ``bonds_other`` defaults to the
    reference's (the same molecule, moved).  Only ``movable`` atoms (default
    all) are relabeled; ``cell``/``pbc`` measure displacements to the nearest
    periodic image, a fragment's atoms all to the same one.

    ``keep_numbering`` leaves the caller's numbering wherever it carries a
    choice.  Atoms of no matched fragment -- those whose bonds are made or
    broken, and the metal centers -- keep their numbers, so which hydrogen a
    reaction moves stays the caller's.  And nothing is relabeled when the
    relabeling would make the two structures the same (every movable atom
    within ``SAME_STATE_A`` of its partner) although the numbering as given
    does not: a methyl turned by 120 degrees with its numbers is a rotation
    asked for, and undoing it would leave nothing to interpolate.  Nor when
    the fragments it would exchange do not close on themselves (an atom
    would have to take a kept atom's number).  The record says which.
    """
    symbols = list(symbols)
    n = len(symbols)
    moves = _Displacements(np.asarray(x_reference, float), np.asarray(x_other, float),
                           cell, pbc)
    movable = list(range(n)) if movable is None else sorted(int(i) for i in movable)
    bonds_a = {tuple(sorted(map(int, b))) for b in bonds_reference}
    bonds_b = bonds_a if bonds_other is None else \
        {tuple(sorted(map(int, b))) for b in bonds_other}
    centers, frags_a = metal_centers_and_fragments(symbols, movable, bonds_a)
    _, frags_b = metal_centers_and_fragments(symbols, movable, bonds_b)
    matched, truncated = _matched_fragments(symbols, frags_a, frags_b, bonds_a, bonds_b,
                                            moves, limit)
    perm = list(range(n))
    for _, atom_map in matched.values():
        for i, j in atom_map.items():
            perm[i] = j
    partners = {q for q, _ in matched.values()}
    leftover_a = centers + [i for p, f in enumerate(frags_a) if p not in matched for i in f]
    leftover_b = centers + [j for q, f in enumerate(frags_b) if q not in partners for j in f]
    declined = None
    if keep_numbering:
        declined = _why_kept(perm, movable, moves.squared)
        if declined:
            perm = list(range(n))
    else:
        _match_singly(perm, leftover_a, leftover_b, symbols, moves.squared)
        if sorted(perm) != list(range(n)):
            raise RuntimeError("relabeling is not a permutation")
    return perm, dict(centers=len(centers), fragments=len(frags_a),
                      fragments_matched=len(matched),
                      unmatched_atoms=sorted(set(leftover_a) - set(centers)),
                      relabeled=[i for i in range(n) if perm[i] != i],
                      truncated=truncated, keep_numbering=bool(keep_numbering),
                      declined=declined)
