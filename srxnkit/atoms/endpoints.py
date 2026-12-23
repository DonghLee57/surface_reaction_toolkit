"""A band's two endpoints: which atoms are the molecule, and the second
numbered like the first.

``molecule_atoms`` tells the adsorbate from the substrate it sits on, even
when it is bound to it at both ends; ``match_endpoint`` renumbers the final
structure onto the initial one by bond-preserving least motion
(:mod:`srxnkit.graphs.relabeling`).
"""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import BOND_SCALE, molecule_bonds
from ..graphs.relabeling import (
    ISOMORPHISM_LIMIT,
    connected_pieces,
    least_motion_relabeling,
)
from ..numerics import minimum_image

__all__ = ["match_endpoint", "molecule_atoms"]


def _global_bonds(atoms, indices, scale):
    indices = [int(i) for i in indices]
    return {tuple(sorted((indices[i], indices[j])))
            for i, j in molecule_bonds(atoms, indices, scale=scale)}


def _bridges(members, bonds) -> set:
    """The bonds among ``members`` whose removal disconnects them (Tarjan)."""
    neighbors = {i: [] for i in members}
    for i, j in bonds:
        if i in neighbors and j in neighbors:
            neighbors[i].append(j)
            neighbors[j].append(i)
    order, low, out, clock = {}, {}, set(), 0
    for root, near in neighbors.items():
        if root in order:
            continue
        order[root] = low[root] = clock
        clock += 1
        stack = [(root, -1, iter(near))]
        while stack:
            node, parent, it = stack[-1]
            child = next(it, None)
            if child is None:
                stack.pop()
                if parent >= 0:
                    low[parent] = min(low[parent], low[node])
                    if low[node] > order[parent]:
                        out.add(tuple(sorted((parent, node))))
            elif child == parent:
                continue
            elif child in order:
                low[node] = min(low[node], order[child])
            else:
                order[child] = low[child] = clock
                clock += 1
                stack.append((child, node, iter(neighbors[child])))
    return out


def molecule_atoms(initial, final, candidates, *, scale: float = BOND_SCALE,
                   moved_A: float = 0.5) -> list:
    """The ``candidates`` that are not substrate.

    In a free structure all of them.  In a periodic one the substrate is the
    largest connected piece of the bonds both endpoints share, less what
    hangs off it and changes: the piece is cut at its bridges into a core
    (bound in rings, as a periodic network is) and trees hanging off the
    core.  An atom *changes* when its bonded neighbors differ between the
    endpoints (a bond made or broken, or a separately numbered endpoint) or
    it moves by more than ``moved_A``.  In each tree the smallest subtree
    holding all its changing atoms is molecule, so an adsorbate bound to the
    surface at both ends -- a precursor turning on its site -- is found
    whole, down to its metal center, without the surface atom it binds.
    """
    candidates = sorted(int(i) for i in candidates)
    if not np.any(initial.pbc):
        return candidates
    n = len(initial)
    bonds_i = _global_bonds(initial, range(n), scale)
    bonds_f = _global_bonds(final, range(n), scale)
    shared = bonds_i & bonds_f
    pieces = connected_pieces(range(n), shared)
    if not pieces:
        return candidates
    substrate = set(max(pieces, key=len))

    def neighborhoods(bonds):
        out = {i: set() for i in range(n)}
        for i, j in bonds:
            out[i].add(j)
            out[j].add(i)
        return out

    near_i, near_f = neighborhoods(bonds_i), neighborhoods(bonds_f)
    d = np.asarray(final.positions, float) - np.asarray(initial.positions, float)
    d = minimum_image(d, np.asarray(initial.cell, float), np.asarray(initial.pbc, bool))
    moved = np.linalg.norm(d, axis=1) > moved_A
    changing = {i for i in substrate if near_i[i] != near_f[i] or moved[i]}

    bridges = _bridges(substrate, shared)
    unbridged = {b for b in shared if b[0] in substrate and b[1] in substrate} - bridges
    core = set(max(connected_pieces(substrate, unbridged), key=len))
    tree = neighborhoods([b for b in shared if b[0] in substrate and b[1] in substrate
                          and not (b[0] in core and b[1] in core)])
    molecule = set()
    for top in sorted(substrate - core):
        if not tree[top] & core:
            continue                                  # not where a tree hangs
        # the tree under ``top``, with each atom's children
        children, seen, stack = {top: []}, {top}, [top]
        while stack:
            k = stack.pop()
            for m in tree[k] - seen - core:
                seen.add(m)
                children[k].append(m)
                children[m] = []
                stack.append(m)

        def has_change(k, children=children):
            return k in changing or any(has_change(c) for c in children[k])

        node = top
        while node not in changing:
            down = [c for c in children[node] if has_change(c)]
            if len(down) != 1:
                break
            node = down[0]
        if not has_change(node):
            continue
        sub, stack = {node}, [node]
        while stack:
            k = stack.pop()
            sub.update(children[k])
            stack.extend(children[k])
        molecule |= sub
    substrate -= molecule
    return [i for i in candidates if i not in substrate]


def match_endpoint(initial, final, movable, *, scale: float = BOND_SCALE,
                   limit: int = ISOMORPHISM_LIMIT, keep_numbering: bool = False):
    """``final`` with its ``movable`` atoms relabeled onto ``initial``'s by
    :func:`least_motion_relabeling`, and the record.  Every other atom keeps
    its index; each endpoint's bonds are its own.  ``keep_numbering``
    relabels only the fragments whose numbering as given tears bonds."""
    movable = sorted(int(i) for i in movable)
    perm, record = least_motion_relabeling(
        initial.get_chemical_symbols(), initial.get_positions(), final.get_positions(),
        _global_bonds(initial, movable, scale), _global_bonds(final, movable, scale),
        movable=movable, cell=initial.get_cell(), pbc=initial.pbc, limit=limit,
        keep_numbering=keep_numbering)
    out = final[perm]
    out.set_cell(final.get_cell())
    out.pbc = final.pbc
    out.set_constraint(final.constraints)   # constraints index the fixed, unmoved atoms
    return out, record
