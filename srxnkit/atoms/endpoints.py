"""A band's two endpoints: which atoms are the molecule, and the second
numbered like the first.

``molecule_atoms`` tells the adsorbate from the substrate it sits on, even
when it is bound to it at both ends; ``match_endpoint`` renumbers the final
structure onto the initial one, keeping every bond: by least motion
(:mod:`srxnkit.graphs.relabeling`), then by the path the ligands need
(:func:`srxnkit.paths.match_ligands`).
"""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import BOND_SCALE, molecule_bonds
from ..graphs.relabeling import (
    ISOMORPHISM_LIMIT,
    SAME_STATE_A,
    connected_pieces,
    least_motion_relabeling,
)
from ..numerics import minimum_image
from ..paths.ligand_motion import match_ligands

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


def _by_path(initial, final, movable, perm, record, scale, keep_numbering) -> list:
    """``perm`` followed by the renumbering of least path; ``record`` updated.
    When the numbering asks for a motion (``declined``), which ligand goes
    where is kept, and only equal atoms inside each are renumbered."""
    first = final[perm]
    still = sorted(set(range(len(initial))) - set(movable))
    cell, pbc = np.asarray(initial.get_cell(), float), np.asarray(initial.pbc, bool)
    try:
        order, found = match_ligands(
            initial.get_positions(), first.get_positions(),
            initial.get_chemical_symbols(), _global_bonds(initial, movable, scale),
            _global_bonds(first, movable, scale), held=still, cell=cell, pbc=pbc,
            exchange_ligands=record["declined"] is None)
    except ValueError:                 # a changed piece holds other atoms at the far end
        return perm
    record["path_price"] = dict(least_motion=found["given"], taken=found["price"])
    taken = [perm[i] for i in order]
    if keep_numbering:
        def largest(numbers):
            d = final.get_positions()[numbers] - initial.get_positions()
            return np.linalg.norm(minimum_image(d, cell, pbc)[movable], axis=1).max()
        if largest(taken) < SAME_STATE_A <= largest(list(range(len(taken)))):
            return perm
    record["relabeled"] = [i for i, j in enumerate(taken) if i != j]
    return taken


def match_endpoint(initial, final, movable, *, scale: float = BOND_SCALE,
                   limit: int = ISOMORPHISM_LIMIT, keep_numbering: bool = False):
    """``final`` with its ``movable`` atoms relabeled onto ``initial``'s, and
    the record.  Every other atom keeps its index; each endpoint's bonds are
    its own.

    :func:`least_motion_relabeling` comes first (``keep_numbering`` is its:
    the numbers of atoms whose bonds change, and a motion that relabeling
    would undo, are kept).  The least displacement can still exchange two
    hydrogens of a methyl, which turns it inside out on the way, so of the
    numberings that keep every bond :func:`match_ligands` then takes the one
    with the least path -- when a motion is kept, of those that send each
    ligand where the caller's does.  The record gives the ``path_price`` of both
    (``least_motion``, ``taken``; ``None`` when the pieces at the two ends
    cannot be compared, and least motion stands)."""
    movable = sorted(int(i) for i in movable)
    perm, record = least_motion_relabeling(
        initial.get_chemical_symbols(), initial.get_positions(), final.get_positions(),
        _global_bonds(initial, movable, scale), _global_bonds(final, movable, scale),
        movable=movable, cell=initial.get_cell(), pbc=initial.pbc, limit=limit,
        keep_numbering=keep_numbering)
    record["path_price"] = None
    perm = _by_path(initial, final, movable, perm, record, scale, keep_numbering)
    out = final[perm]
    out.set_cell(final.get_cell())
    out.pbc = final.pbc
    out.set_constraint(final.constraints)   # constraints index the fixed, unmoved atoms
    return out, record
