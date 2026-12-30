"""A band's two endpoints: which atoms are the molecule, and the second
numbered like the first.

``molecule_atoms`` tells the adsorbate from the substrate it sits on, even
when it is bound to it at both ends; ``match_endpoint`` renumbers the final
structure onto the initial one, keeping every bond: by least motion
(:mod:`srxnkit.graphs.relabeling`), then by the path the ligands need
(:func:`srxnkit.paths.match_ligands`).  :func:`prepared_final` and
:func:`aligned_endpoints` do both for a search, across periodic boundaries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bonded_neighbors,
    bridge_bonds,
    connected_pieces,
    molecule_bonds,
    reached_atoms,
)
from ..graphs.relabeling import (
    ISOMORPHISM_LIMIT,
    SAME_STATE_A,
    least_motion_relabeling,
)
from ..graphs.roles import read_roles
from ..numerics import kabsch_align, minimum_image
from ..paths.ligand_motion import match_ligands
from .objective import largest_displacement, unwrap_to

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms

    from .objective import AtomsObjective

__all__ = ["aligned_endpoints", "match_endpoint", "molecule_atoms", "prepared_final"]


def bonds_among(atoms: Atoms, indices: Iterable[int], scale: float) -> set:
    """The bonds among ``indices`` of ``atoms``, by their numbers there."""
    indices = [int(i) for i in indices]
    return {tuple(sorted((indices[i], indices[j])))
            for i, j in molecule_bonds(atoms, indices, scale=scale)}


def molecule_atoms(initial: Atoms, final: Atoms, candidates: Iterable[int], *,
                   scale: float = BOND_SCALE, moved_A: float = 0.5) -> list:
    """The ``candidates`` that are not substrate: by the roles kept with
    ``initial`` (:func:`~srxnkit.graphs.roles.read_roles`), those that may react
    and are not frozen, and without roles as follows.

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
    roles = read_roles(initial)
    if roles is not None:
        return [i for i in candidates if i not in roles.obstacles]
    if not np.any(initial.pbc):
        return candidates
    n = len(initial)
    bonds_i = bonds_among(initial, range(n), scale)
    bonds_f = bonds_among(final, range(n), scale)
    shared = bonds_i & bonds_f
    pieces = connected_pieces(range(n), shared)
    if not pieces:
        return candidates
    substrate = set(max(pieces, key=len))

    near_i, near_f = bonded_neighbors(range(n), bonds_i), bonded_neighbors(range(n), bonds_f)
    d = np.asarray(final.positions, float) - np.asarray(initial.positions, float)
    d = minimum_image(d, np.asarray(initial.cell, float), np.asarray(initial.pbc, bool))
    moved = np.linalg.norm(d, axis=1) > moved_A
    changing = {i for i in substrate if near_i[i] != near_f[i] or moved[i]}

    within = {b for b in shared if b[0] in substrate and b[1] in substrate}
    unbridged = within - bridge_bonds(substrate, within)
    core = set(max(connected_pieces(substrate, unbridged), key=len))
    tree = bonded_neighbors(range(n), [b for b in within
                                       if not (b[0] in core and b[1] in core)])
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
        molecule |= reached_atoms(node, children)
    substrate -= molecule
    return [i for i in candidates if i not in substrate]


def _by_path(initial, final, movable, perm, record, scale, keep_numbering) -> list:
    """``perm`` followed by the renumbering of least path; ``record`` updated.
    When the numbering asks for a motion (``declined``), which ligand goes
    where is kept, and only equal atoms inside each are renumbered."""
    if not movable:
        return perm
    first = final[perm]
    still = sorted(set(range(len(initial))) - set(movable))
    cell, pbc = np.asarray(initial.get_cell(), float), np.asarray(initial.pbc, bool)
    try:
        order, found = match_ligands(
            initial.get_positions(), first.get_positions(),
            initial.get_chemical_symbols(), bonds_among(initial, movable, scale),
            bonds_among(first, movable, scale), held=still, cell=cell, pbc=pbc,
            exchange_ligands=record["declined"] is None, roles=read_roles(initial))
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


def match_endpoint(initial: Atoms, final: Atoms, movable: Iterable[int], *,
                   scale: float = BOND_SCALE, limit: int = ISOMORPHISM_LIMIT,
                   keep_numbering: bool = False) -> tuple:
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
    (``least_motion``, ``taken``; ``None`` when nothing is ``movable`` or the pieces
    at the two ends cannot be compared, and least motion stands)."""
    movable = sorted(int(i) for i in movable)
    perm, record = least_motion_relabeling(
        initial.get_chemical_symbols(), initial.get_positions(), final.get_positions(),
        bonds_among(initial, movable, scale), bonds_among(final, movable, scale),
        movable=movable, cell=initial.get_cell(), pbc=initial.pbc, limit=limit,
        keep_numbering=keep_numbering)
    record["path_price"] = None
    perm = _by_path(initial, final, movable, perm, record, scale, keep_numbering)
    out = final[perm]
    out.set_cell(final.get_cell())
    out.pbc = final.pbc
    out.set_constraint(final.constraints)   # constraints index the fixed, unmoved atoms
    return out, record


def prepared_final(initial: Atoms, final: Atoms, active: Iterable[int], kind: str,
                   relabel: str | bool | Sequence) -> tuple:
    """``(final, movable, relabel_record)``: ``final`` unwrapped onto
    ``initial`` (and, for a free molecule, rotated onto it), with -- as
    ``relabel`` asks -- its equivalent atoms renumbered onto ``initial``'s;
    ``movable`` the active atoms that are not substrate."""
    movable = molecule_atoms(initial, final, active)

    def aligned(atoms):
        out = atoms.copy()
        out.set_positions(unwrap_to(initial, atoms, movable))
        if kind == "all":
            out.set_positions(kabsch_align(initial.get_positions(), out.get_positions()))
        return out

    final_aligned = aligned(final)
    if relabel is False or relabel is None:
        return final_aligned, movable, None
    if isinstance(relabel, str):
        if relabel != "auto":
            raise ValueError("relabel must be 'auto', True, False or atom indices")
        allowed, keep = movable, True
    else:
        allowed = movable if relabel is True else sorted(
            {int(i) for i in relabel} & {int(i) for i in active})
        keep = False
    relabeled, record = match_endpoint(initial, final_aligned, allowed,
                                       keep_numbering=keep)
    record["mode"] = "auto" if keep else "least_motion"
    return aligned(relabeled), movable, record


def aligned_endpoints(objective: AtomsObjective, kind: str, initial: Atoms,
                      final: Atoms) -> tuple:
    """``final`` unwrapped across periodic boundaries onto ``initial`` (and, for
    a free molecule, rotated onto it), and both as coordinate vectors over
    the active atoms.  Frozen atoms must be identical at the two ends."""
    final_aligned = final.copy()
    final_aligned.set_positions(unwrap_to(
        initial, final, molecule_atoms(initial, final, objective.active)))
    if kind == "all":
        final_aligned.set_positions(kabsch_align(initial.get_positions(),
                                                 final_aligned.get_positions()))
    frozen_moved = largest_displacement(
        np.delete(initial.get_positions(), objective.active, axis=0),
        np.delete(final_aligned.get_positions(), objective.active, axis=0),
    ) if objective.active.size < objective.natoms else 0.0
    if frozen_moved > 1.0e-6:
        raise ValueError(f"a frozen atom differs by {frozen_moved:.3g} A between "
                         "the endpoints; frozen atoms must be identical")
    return final_aligned, objective.x_of(initial), objective.x_of(final_aligned)
