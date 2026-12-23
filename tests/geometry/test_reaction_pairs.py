"""Reactant and product of a step over a held surface, without a calculator:
the graph, the contacts, what is kept, and what does not move."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from srxnkit.geometry import embed_graph, reaction_pairs
from srxnkit.graphs.contacts import contact_distance
from srxnkit.numerics import minimum_image

CELL = np.array([[7.0, 0.0, 0.0], [3.5, 6.06, 0.0], [0.0, 0.0, 25.0]])
PBC = (True, True, False)


def _silanol_and(mol, bonds):
    """A held patch, O-Si(-O)2-O-H, its H at the cell's edge; and a molecule."""
    patch = Atoms("SiOOOOH", positions=[
        [0, 0, 5], [0, 0, 6.6], [1.5, 0, 4.5], [-0.75, 1.3, 4.5], [-0.75, -1.3, 4.5],
        [0.9, 0, 6.95]])
    graph = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]
    both = patch + mol
    both.set_cell(CELL)
    both.set_pbc(PBC)
    return both, graph + [(i + 6, j + 6) for i, j in bonds], set(range(5))


CHLOROSILANE = Atoms(
    "SiClHHH", positions=[[0, 0, 0], [0, 0, 2.05], [1.4, 0, -0.5],
                          [-0.7, 1.21, -0.5], [-0.7, -1.21, -0.5]])
STAR = [(0, 1), (0, 2), (0, 3), (0, 4)]


@pytest.fixture(scope="module")
def exchange():
    atoms, bonds, held = _silanol_and(CHLOROSILANE, STAR)
    broken, formed = [(1, 5), (6, 7)], [(1, 6), (5, 7)]       # Si-Cl + H-O
    pairs = reaction_pairs(atoms.positions, atoms.symbols, bonds, broken, formed,
                           held, cell=CELL, pbc=PBC, starts=6)
    return atoms, bonds, held, broken, formed, pairs


def _d(x, i, j):
    return np.linalg.norm(minimum_image(x[j] - x[i], CELL, PBC))


def test_the_surface_stays_and_the_ends_have_their_graphs(exchange):
    atoms, _, held, _, _, pairs = exchange
    assert pairs
    rows = sorted(held)
    for p in pairs:
        for end in (p.reactant, p.product):
            assert np.array_equal(end.positions[rows], atoms.positions[rows])
            assert end.sound()


def test_the_ends_differ_by_the_step_only(exchange):
    atoms, bonds, _, broken, formed, pairs = exchange
    best = pairs[0]
    r, p = best.reactant.positions, best.product.positions
    for i, j in set(bonds) - set(broken):
        assert _d(r, i, j) == pytest.approx(_d(atoms.positions, i, j), abs=0.05)
        assert _d(p, i, j) == pytest.approx(_d(atoms.positions, i, j), abs=0.05)
    s = atoms.get_chemical_symbols()
    for i, j in formed:                         # in contact before they bond
        assert _d(r, i, j) < 1.25 * contact_distance(s[i], s[j])
    for i, j in broken:                         # and after they part
        assert _d(p, i, j) < 1.25 * contact_distance(s[i], s[j])
    assert [q.displacement for q in pairs] == sorted(q.displacement for q in pairs)


def test_a_new_siloxane_bridge_is_open(exchange):
    for p in exchange[-1]:
        x = p.product.positions
        a, b = (minimum_image(x[i] - x[1], CELL, PBC) for i in (0, 6))
        assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) < np.cos(np.deg2rad(118))


def test_the_same_seed_gives_the_same_pairs(exchange):
    atoms, bonds, held, broken, formed, pairs = exchange
    again = reaction_pairs(atoms.positions, atoms.symbols, bonds, broken, formed,
                           held, cell=CELL, pbc=PBC, starts=6)
    assert [p.start for p in again] == [p.start for p in pairs]
    assert np.allclose(again[0].product.positions, pairs[0].product.positions)


def test_a_new_double_bond_is_shorter_and_flat():
    ethyl_chloride = molecule("CH3CH2Cl")
    x, s = ethyl_chloride.positions, ethyl_chloride.get_chemical_symbols()
    d = ethyl_chloride.get_all_distances()
    bonds = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if d[i, j] < (2.0 if "Cl" in (s[i], s[j]) else 1.7 if s[i] == s[j] == "C"
                           else 1.25 if {s[i], s[j]} == {"C", "H"} else 0.5)]
    cl = s.index("Cl")
    alpha = next(i + j - cl for i, j in bonds if cl in (i, j))
    beta = next(i for i in range(8) if s[i] == "C" and i != alpha)
    h = min((i for i in range(8) if s[i] == "H" and d[i, beta] < 1.25),
            key=lambda i: d[i, cl])
    (pair, *_) = reaction_pairs(x, s, bonds, [(alpha, cl), (beta, h)], [(cl, h)], [],
                                starts=1)
    y = pair.product.positions
    assert np.linalg.norm(y[alpha] - y[beta]) == pytest.approx(1.32, abs=0.08)
    around = [y[i] - y[beta] for i in range(8) if i != h and i != beta
              and tuple(sorted((i, beta))) in bonds]
    angles = [np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
              for k, a in enumerate(around) for b in around[k + 1:]]
    assert sum(angles) == pytest.approx(360, abs=6)


def test_overlaps_are_pushed_apart_and_reported():
    x = np.array([[0.0, 0, 0], [0, 0, 0.74], [0.5, 0, 0.3], [0.5, 0, 1.04]])
    pushed = embed_graph(x, "HHHH", [(0, 1), (2, 3)], [2, 3], known_bonds=[(0, 1), (2, 3)])
    assert pushed.sound() and pushed.closest > 0.95
    stuck = embed_graph(x, "HHHH", [(0, 1), (2, 3)], [], known_bonds=[(0, 1), (2, 3)])
    assert np.array_equal(stuck.positions, x)


def test_new_hydrogen_has_its_own_length():
    made = embed_graph([[0.0, 0, 0], [0, 0, 1.5]], "HH", [(0, 1)], [1], known_bonds=[])
    assert np.linalg.norm(np.diff(made.positions, axis=0)) == pytest.approx(0.74, abs=0.01)


def test_a_step_inside_the_held_part_is_refused():
    atoms, bonds, held = _silanol_and(CHLOROSILANE, STAR)
    with pytest.raises(ValueError, match="held"):
        reaction_pairs(atoms.positions, atoms.symbols, bonds, [(0, 1)], [(1, 6)], held)
