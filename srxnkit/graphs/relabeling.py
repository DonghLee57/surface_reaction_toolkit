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

import numpy as np

from srxnkit.numerics import minimum_image

from .bonds import bond_graph_isomorphisms
from .elements import is_metal

__all__ = [
    "ISOMORPHISM_LIMIT",
    "SAME_STATE_A",
    "connected_pieces",
    "fragment_map",
    "least_motion_relabeling",
    "metal_centers_and_fragments",
    "whole_piece",
]

#: skeleton isomorphisms tried per pair of fragments; a skeleton is the
#: atoms with more than one bond, so a tert-butyl has 6 and a
#: pentamethylcyclopentadienyl 10
ISOMORPHISM_LIMIT = 2000

#: two structures whose movable atoms all lie within this of their partners
#: are the same state (A)
SAME_STATE_A = 0.2


def connected_pieces(members, bonds) -> list:
    """The connected pieces of ``members`` over ``bonds`` (pairs of the same
    indices), each sorted; bonds to atoms outside ``members`` are ignored."""
    members = sorted(int(i) for i in members)
    inside = set(members)
    neighbors = {i: set() for i in members}
    for i, j in bonds:
        if i in inside and j in inside:
            neighbors[i].add(j)
            neighbors[j].add(i)
    seen, out = set(), []
    for start in members:
        if start in seen:
            continue
        piece, stack = [], [start]
        seen.add(start)
        while stack:
            k = stack.pop()
            piece.append(k)
            for m in neighbors[k] - seen:
                seen.add(m)
                stack.append(m)
        out.append(sorted(piece))
    return out


def whole_piece(positions, piece, bonds, cell, pbc) -> np.ndarray | None:
    """The positions of the connected ``piece``, each atom on the lattice image
    its bonds put it on, starting from the first atom where it stands; ``None``
    when the piece is bonded to its own image (a chain or a layer through the
    cell), which has no whole."""
    piece = [int(i) for i in piece]
    x, cell, pbc = np.asarray(positions, float), np.asarray(cell, float), np.asarray(pbc, bool)
    inside = set(piece)
    near = {i: [] for i in piece}
    for i, j in bonds:
        if i in inside and j in inside:
            near[i].append(j)
            near[j].append(i)
    placed, stack = {piece[0]: x[piece[0]]}, [piece[0]]
    while stack:
        i = stack.pop()
        for j in near[i]:
            at = placed[i] + minimum_image(x[j] - x[i], cell, pbc)
            if j not in placed:
                placed[j] = at
                stack.append(j)
            elif np.abs(placed[j] - at).max() > 1.0e-6:
                return None
    if len(placed) != len(piece):
        raise ValueError("the piece is not connected over these bonds")
    return np.array([placed[i] for i in piece])


def metal_centers_and_fragments(symbols, movable, bonds):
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


def fragment_map(symbols, piece_a, piece_b, bonds_a, bonds_b, sq, limit):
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


def least_motion_relabeling(symbols, x_reference, x_other, bonds_reference,
                            bonds_other=None, *, movable=None, cell=None, pbc=None,
                            limit: int = ISOMORPHISM_LIMIT,
                            keep_numbering: bool = False):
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
    xa, xb = np.asarray(x_reference, float), np.asarray(x_other, float)
    movable = list(range(n)) if movable is None else sorted(int(i) for i in movable)
    bonds_a = {tuple(sorted(map(int, b))) for b in bonds_reference}
    bonds_b = bonds_a if bonds_other is None else \
        {tuple(sorted(map(int, b))) for b in bonds_other}
    use_mic = cell is not None and pbc is not None and np.any(pbc)
    cell_ = None if cell is None else np.asarray(cell, float)

    def sq(i, j):
        d = xb[j] - xa[i]
        if use_mic:
            d = minimum_image(d, cell_, np.asarray(pbc, bool))
        return float(d @ d)

    centers, frags_a = metal_centers_and_fragments(symbols, movable, bonds_a)
    _, frags_b = metal_centers_and_fragments(symbols, movable, bonds_b)
    whole_a = whole_b = None
    if use_mic:
        whole_a = [whole_piece(xa, f, bonds_a, cell_, pbc) for f in frags_a]
        whole_b = [whole_piece(xb, f, bonds_b, cell_, pbc) for f in frags_b]

    def pair_sq(p, q):
        """Squared displacements with fragment ``q`` moved as one.  A lattice
        shift enters their sum only through the centers' displacement,
        whatever the numbering, so the nearest center is the least motion."""
        if not use_mic or whole_a[p] is None or whole_b[q] is None:
            return sq
        a, b = whole_a[p], whole_b[q]
        d = b.mean(axis=0) - a.mean(axis=0)
        b = b + minimum_image(d, cell_, np.asarray(pbc, bool)) - d
        at_a, at_b = dict(zip(frags_a[p], a)), dict(zip(frags_b[q], b))
        return lambda i, j: float((at_b[j] - at_a[i]) @ (at_b[j] - at_a[i]))

    perm = list(range(n))
    big = 1.0e12
    cost = np.full((len(frags_a), len(frags_b)), big)
    maps, truncated = {}, False
    for p, fa in enumerate(frags_a):
        for q, fb in enumerate(frags_b):
            got = fragment_map(symbols, fa, fb, bonds_a, bonds_b,
                                pair_sq(p, q), limit)
            if got is not None:
                cost[p, q], maps[p, q] = got[0], got[1]
                truncated |= got[2]
    leftover_a, leftover_b = list(centers), list(centers)
    matched = 0
    if frags_a and frags_b:
        rows, cols = _hungarian(cost)
        paired_a, paired_b = set(), set()
        for p, q in zip(rows, cols):
            if cost[p, q] < big:
                for i, j in maps[p, q].items():
                    perm[i] = j
                paired_a.add(p)
                paired_b.add(q)
                matched += 1
        leftover_a += [i for p, f in enumerate(frags_a) if p not in paired_a for i in f]
        leftover_b += [j for q, f in enumerate(frags_b) if q not in paired_b for j in f]
    else:
        leftover_a += [i for f in frags_a for i in f]
        leftover_b += [j for f in frags_b for j in f]
    unmatched = sorted(set(leftover_a) - set(centers))
    declined = None
    if keep_numbering:
        moved = {i: perm[i] for i in range(n) if perm[i] != i}
        if set(moved) != set(moved.values()):
            declined = ("the fragments to exchange do not close on themselves; "
                        "the numbering is kept as given")
        elif moved:
            given = max(sq(i, i) for i in movable) ** 0.5
            after = max(sq(i, perm[i]) for i in movable) ** 0.5
            if after < SAME_STATE_A <= given:
                declined = (f"relabeled, the endpoints would be the same state "
                            f"(largest displacement {given:.2f} -> {after:.2f} A): "
                            "the numbering asks for this motion and is kept")
        if declined:
            perm = list(range(n))
        record = dict(centers=len(centers), fragments=len(frags_a),
                      fragments_matched=matched, unmatched_atoms=unmatched,
                      relabeled=[i for i in range(n) if perm[i] != i],
                      truncated=truncated, keep_numbering=True, declined=declined)
        return perm, record
    for element in sorted({symbols[i] for i in leftover_a}):
        ia = [i for i in leftover_a if symbols[i] == element]
        ib = [j for j in leftover_b if symbols[j] == element]
        if len(ia) != len(ib):
            raise ValueError(f"the endpoints hold different numbers of {element} "
                             "among the movable atoms")
        c = np.array([[sq(i, j) for j in ib] for i in ia])
        rows, cols = _hungarian(c)
        for r, k in zip(rows, cols):
            perm[ia[r]] = ib[k]
    if sorted(perm) != list(range(n)):
        raise RuntimeError("relabeling is not a permutation")
    record = dict(centers=len(centers), fragments=len(frags_a),
                  fragments_matched=matched, unmatched_atoms=unmatched,
                  relabeled=[i for i in range(n) if perm[i] != i],
                  truncated=truncated, keep_numbering=False, declined=None)
    return perm, record
