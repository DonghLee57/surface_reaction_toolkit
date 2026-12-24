"""Relabeling one structure's atoms onto another's: only exchanges that keep
every bond, fragments moved as one, and a numbering the caller asked for kept."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from scipy.spatial.transform import Rotation

from srxnkit.graphs.bonds import (
    bond_graph_isomorphisms,
    bonded_neighbors,
    connected_pieces,
    ligands_around,
    molecule_bonds,
    reached_atoms,
)
from srxnkit.graphs.relabeling import (
    least_motion_relabeling,
    metal_centers_and_fragments,
    whole_piece,
)

LIGANDS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]


def _tma():
    """Planar Al(CH3)3, 3 A above z = 0."""
    pos, sym = [[0.0, 0.0, 0.0]], ["Al"]
    for k in range(3):
        a = 2 * np.pi * k / 3
        c = 1.96 * np.array([np.cos(a), np.sin(a), 0.0])
        pos.append(c)
        sym.append("C")
        u = c / np.linalg.norm(c)
        v = np.cross(u, [0.0, 0.0, 1.0])
        for m in range(3):
            b = 2 * np.pi * m / 3 + 0.3
            pos.append(c + 1.09 * (0.34 * u + 0.94 * (np.cos(b) * v + np.sin(b) * np.array([0, 0, 1.0]))))
            sym.append("H")
    out = Atoms(sym, positions=pos)
    out.positions += [0.0, 0.0, 3.0]
    return out


def _turned(atoms, axis, degrees, shift=(0.0, 0.0, 0.0)):
    out = atoms.copy()
    r = Rotation.from_euler(axis, degrees, degrees=True).as_matrix()
    out.positions = (atoms.positions - atoms.positions[0]) @ r.T + atoms.positions[0] + shift
    return out


def _bonds(atoms):
    return {tuple(sorted(b)) for b in molecule_bonds(atoms)}


def test_the_admissible_relabelings_of_methane_are_its_24_hydrogen_orders():
    bonds = [(0, k) for k in range(1, 5)]
    maps = list(bond_graph_isomorphisms("CHHHH", bonds, "CHHHH", bonds))
    assert len(maps) == 24 and maps[0] == [0, 1, 2, 3, 4]
    assert all(m[0] == 0 for m in maps)          # carbon never trades with a hydrogen


def test_relabeling_keeps_every_bond_where_least_motion_by_element_tears_them():
    """Turned by 40 degrees, the nearest hydrogen of one methyl's position is
    often another methyl's; element-by-element assignment then gives a band
    that pulls C-H bonds 3.4 A apart.  Bond-preserving relabeling cannot."""
    from scipy.optimize import linear_sum_assignment
    a = _tma()
    b = _turned(a, "z", 40.0)
    sym = np.array(a.get_chemical_symbols())
    by_element = list(range(len(a)))
    for e in set(sym):
        idx = np.flatnonzero(sym == e)
        d = np.linalg.norm(a.positions[idx][:, None] - b.positions[idx][None], axis=2)
        rows, cols = linear_sum_assignment(d ** 2)
        for r, c in zip(rows, cols):
            by_element[idx[r]] = idx[c]
    assert _bonds(b[by_element]) != _bonds(a)
    perm, record = least_motion_relabeling(a.get_chemical_symbols(), a.positions,
                                           b.positions, _bonds(a))
    assert _bonds(b[perm]) == _bonds(a)
    assert record["fragments_matched"] == record["fragments"] == 3
    assert not record["unmatched_atoms"]


def _auto(a, b):
    perm, record = least_motion_relabeling(a.get_chemical_symbols(), a.positions,
                                           b.positions, _bonds(a), _bonds(b),
                                           keep_numbering=True)
    return perm, record


def test_auto_relabeling_undoes_a_separate_numbering():
    a = _tma()
    order = [0] + [k for lig in (1, 2, 0) for k in (LIGANDS[lig][0], *LIGANDS[lig][:0:-1])]
    b = _turned(a, "z", 70.0)[order]
    perm, record = _auto(a, b)
    assert _bonds(b[perm]) == _bonds(a) and record["relabeled"]


def test_auto_relabeling_keeps_a_rotation_the_numbering_asks_for():
    """Turned by 120 degrees with its numbers, TMA is the same state; least
    motion would relabel the turn away and leave a band of zero length."""
    a = _tma()
    b = _turned(a, "z", 120.0)
    perm, record = _auto(a, b)
    assert perm == list(range(len(a))) and "same state" in record["declined"]
    full, _ = least_motion_relabeling(a.get_chemical_symbols(), a.positions, b.positions,
                                      _bonds(a), _bonds(b))
    assert full != list(range(len(a)))          # the plain relabeling undoes it


def test_auto_relabeling_leaves_the_reacting_atoms_as_numbered():
    """A methyl hydrogen moved onto the metal: which one is the caller's
    choice, so it and its carbon keep their numbers while the other
    ligands, listed in another order, are matched."""
    a = _tma()
    b = _turned(a, "z", 0.0)
    b.positions[4] = b.positions[0] + [0.0, 0.0, 1.6]      # H 4 now on the Al
    order = [0] + LIGANDS[0] + LIGANDS[2] + LIGANDS[1]     # ligands 2 and 3 swapped
    b = b[order]
    perm, record = _auto(a, b)
    assert all(perm[i] == i for i in [0, *LIGANDS[0]])
    assert {perm[i] for i in LIGANDS[1]} == set(LIGANDS[2])
    assert record["unmatched_atoms"] and not record["declined"]


def test_a_chain_through_the_cell_has_no_whole():
    x = np.array([[0.0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]])
    cell, pbc = np.diag([4.5, 9.0, 9.0]), (True, False, False)
    assert whole_piece(x, [0, 1, 2], [(0, 1), (1, 2), (0, 2)], cell, pbc) is None
    assert np.allclose(whole_piece(x, [0, 1, 2], [(0, 1), (0, 2)], cell, pbc)[2],
                       [-1.5, 0, 0])


def test_connected_pieces_split_the_members_by_their_bonds():
    pieces = connected_pieces([0, 1, 2, 3, 4], [(0, 1), (1, 2), (3, 4), (2, 5)])
    assert sorted(sorted(p) for p in pieces) == [[0, 1, 2], [3, 4]]


def test_a_walk_stops_at_the_blocked_atoms_and_a_chelate_is_one_ligand():
    # 0 holds the chelate 1-2-3 by both ends and the ligand 4-5
    bonds = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5)]
    near = bonded_neighbors(range(7), bonds)
    assert near[0] == {1, 3, 4} and near[6] == set()
    assert reached_atoms(1, near, blocked={0}) == {1, 2, 3}
    assert reached_atoms(5, near) == set(range(6))
    assert ligands_around(0, near) == [(1, {1, 2, 3}), (4, {4, 5})]
    with pytest.raises(KeyError):
        bonded_neighbors(range(3), bonds)


def test_the_metal_center_holds_its_ligands_as_fragments():
    a = _tma()
    centers, fragments = metal_centers_and_fragments(a.get_chemical_symbols(),
                                                     range(len(a)), _bonds(a))
    assert list(centers) == [0]
    assert sorted(sorted(f) for f in fragments) == LIGANDS


def test_bare_atoms_are_left_alone():
    a = Atoms("Cu3", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0]])
    b = a.copy()
    b.positions[0] += [1.2, 1.2, 0.0]
    perm, record = _auto(a, b)
    assert perm == [0, 1, 2] and not record["relabeled"]
