"""What the embedding of a bond graph keeps apart, and its restarts."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from srxnkit.geometry.embedding import APART_SCALE, Embedding, _rank, embed_graph
from srxnkit.graphs.bonds import BOND_SCALE, bond_pairs, covalent_radius


def test_atoms_two_bonds_apart_are_kept_beyond_a_bond():
    """Ti-O-H with the Ti and the H started next to each other: the Ti...H
    pair is not bonded by the graph, and must not be read as bonded either.
    Ti's covalent radius makes that distance (1.2 x 1.91 A) longer than the
    1-3 distance of a 104-degree angle."""
    x = [[0.0, 0.0, 0.0], [1.9, 0.1, 0.0], [1.0, 0.3, 0.0]]
    got = embed_graph(x, ["O", "Ti", "H"], [(0, 1), (0, 2)], [1, 2])
    ti_h = np.linalg.norm(got.positions[1] - got.positions[2])
    reach = covalent_radius("Ti") + covalent_radius("H")
    assert ti_h > BOND_SCALE * reach
    assert ti_h > 0.95 * APART_SCALE * reach
    assert sorted(bond_pairs(got.positions, ["O", "Ti", "H"], np.eye(3) * 20,
                             [False] * 3)) == [(0, 1), (0, 2)]
    assert got.sound()


@pytest.mark.parametrize("name", ["C2H6", "Si2H6"])
def test_a_molecule_made_between_two_atoms_gets_out_of_their_way(name):
    """X2H6 -> X2H4 + H2, one H from each X: the H2 starts between the two X,
    where it held them apart however it was turned."""
    molecule = pytest.importorskip("ase.build").molecule
    atoms = molecule(name)
    x, symbols, cell = atoms.positions, atoms.get_chemical_symbols(), np.eye(3) * 20
    before = bond_pairs(x, symbols, cell, [False] * 3)
    ends = [next(b for b in before if c in b and "H" in (symbols[b[0]], symbols[b[1]]))
            for c in (0, 1)]
    hydrogens = tuple(max(b) for b in ends)
    after = sorted({*before, hydrogens} - set(ends))
    got = embed_graph(x, symbols, after, range(len(x)), restarts=8)
    assert got.sound()
    assert sorted(bond_pairs(got.positions, symbols, cell, [False] * 3)) == after


def test_restarts_never_make_an_embedding_worse():
    """Six H2 piled on one point over a held layer: restarts turn the pieces
    and keep the best result, never a worse one; a sound first result is
    returned as it is."""
    rng = np.random.default_rng(3)
    layer = [[i * 2.8, j * 2.8, 0.0] for i in range(3) for j in range(3)]
    pile = (np.array([4.2, 4.2, 1.6]) + 0.05 * rng.standard_normal((12, 3))).tolist()
    symbols = ["Pt"] * 9 + ["H"] * 12
    bonds = [(9 + 2 * k, 10 + 2 * k) for k in range(6)]
    mobile = range(9, 21)
    once = embed_graph(layer + pile, symbols, bonds, mobile)
    again = embed_graph(layer + pile, symbols, bonds, mobile, restarts=6)
    assert _rank(again) <= _rank(once)
    sound = embed_graph(again.positions, symbols, bonds, mobile, restarts=6)
    if sound.sound():
        same = embed_graph(again.positions, symbols, bonds, mobile)
        np.testing.assert_allclose(sound.positions, same.positions)


def test_of_equally_many_faults_the_right_bonds_are_kept():
    """An inverted center has the graph asked for, a missing bond has not;
    the crowding, which round-off changes, decides only after that (F97)."""
    x = np.zeros((2, 3))
    inverted = Embedding(x, (), (), 0.90, (0, 1), 0.2, (0,))
    unbound = Embedding(x, ((0, 1),), (), 0.99, (0, 1), 0.1, ())
    both = Embedding(x, (), (), 0.99, (0, 1), 0.1, (0, 1))
    assert _rank(inverted) < _rank(unbound) < _rank(both)


def test_a_molecule_with_a_zero_cell_is_embedded():
    """A gas-phase molecule read from a file has a zero cell and no periodic
    axis; the embedding takes it as free space."""
    x = [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [-0.2, 1.1, 0.0]]
    got = embed_graph(x, ["O", "H", "H"], [(0, 1), (0, 2)], [1, 2], cell=np.zeros((3, 3)))
    free = embed_graph(x, ["O", "H", "H"], [(0, 1), (0, 2)], [1, 2])
    np.testing.assert_allclose(got.positions, free.positions)
    assert got.sound()
