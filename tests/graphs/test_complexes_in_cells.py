"""Complexes with many ligands, in cells described the hard way: atoms listed
in another order, a left-handed or skewed cell, coordinates at 0 and 1 or
three cells away.  The bonds are those the complex was built with, and every
network state conserves atoms and has the same key."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms

from srxnkit.graphs.bonds import bond_pairs, connected_pieces, haptic_donors
from srxnkit.graphs.identity import graph_name
from srxnkit.graphs.relabeling import whole_piece
from srxnkit.networks import BondChange, NetworkState, enumerate_network
from srxnkit.networks.keys import canonical_key
from srxnkit.numerics import rotation_about
from srxnkit.symmetry import crystal_operations

OCTAHEDRON = np.r_[np.eye(3), -np.eye(3)]


def _ring(n, r, z, turn=0.0):
    t = 2 * np.pi * np.arange(n) / n + turn
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def _star(center, ends, length, directions):
    return ([center, *ends], np.r_[[[0, 0, 0]], length * np.asarray(directions, float)],
            {(0, k + 1) for k in range(len(ends))})


def _chelates(n):
    """Zirconium with ``n`` S-C=C-S chelates, bite 82 degrees, about an axis."""
    symbols, x, bonds = ["Zr"], [[0, 0, 0]], set()
    for k in range(n):
        turn = rotation_about([0, 0, 1], 2 * np.pi * k / n) @ rotation_about([1, 0, 0], 0.7)
        first = len(symbols)
        symbols += ["S", "C", "C", "S", "H", "H"]
        x += [turn @ v for v in ([1.90, 1.60, 0], [3.40, 0.67, 0], [3.40, -0.67, 0],
                                 [1.90, -1.60, 0], [4.35, 1.20, 0], [4.35, -1.20, 0])]
        bonds |= {(0, first), (0, first + 3)}
        bonds |= {(first + i, first + j) for i, j in ((0, 1), (1, 2), (2, 3), (1, 4), (2, 5))}
    return symbols, np.array(x), bonds


def _bridged_half_sandwiches():
    """(C5H5)Zr(mu-Cl)2Zr(C5H5): each ring on its metal by five carbons, each
    chlorine on both metals, the metals 3.9 A apart."""
    symbols = ["Zr", "Zr", "Cl", "Cl"]
    x = [[1.95, 0, 0], [-1.95, 0, 0], [0, 1.60, 0], [0, -1.60, 0]]
    bonds = {(m, c) for m in (0, 1) for c in (2, 3)}
    for m, side in ((0, 1), (1, -1)):
        first = len(symbols)
        symbols += ["C"] * 5 + ["H"] * 5
        for r in (1.21, 2.29):
            x += [[side * (1.95 + v[2]), v[0], v[1]] for v in _ring(5, r, 2.2)]
        for k in range(5):
            bonds |= {(m, first + k), (first + k, first + k + 5),
                      tuple(sorted((first + k, first + (k + 1) % 5)))}
    return symbols, np.array(x), bonds


COMPLEXES = {
    "octahedral": lambda: _star("W", ["Cl"] * 6, 2.28, OCTAHEDRON),
    "octahedral, two ligands": lambda: _star("W", ["F"] * 2 + ["Cl"] * 4, 2.2, OCTAHEDRON),
    "trigonal bipyramidal": lambda: _star("Ta", ["Cl"] * 5, 2.28,
                                          np.r_[_ring(3, 1, 0), [[0, 0, 1], [0, 0, -1]]]),
    "two chelates": lambda: _chelates(2),
    "three chelates": lambda: _chelates(3),
    "five-fold rings and bridges": _bridged_half_sandwiches,
}
CELLS = {
    "cube": np.eye(3) * 16.0,
    "left-handed": np.diag([16.0, 17.0, -18.0]),
    "left-handed, skewed": np.array([[8.0, 15.0, 0], [17.0, 0, 0], [6.0, 5.0, 16.0]]),
}


#: 3.9 A across two bridges is within the bond distance of two zirconium atoms
#: by their tabulated radii; a radius of its own tells the contact from a bond
NARROW = {"Zr": 1.5}


def _as_set(bonds):
    return {tuple(sorted(map(int, b))) for b in bonds}


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("name", COMPLEXES)
def test_the_bonds_are_those_it_was_built_with(name, cell):
    symbols, x, bonds = COMPLEXES[name]()
    bonds, n, cell = _as_set(bonds), len(symbols), CELLS[cell]
    if cell[1, 0] == 17.0 or cell[2, 2] < 0:
        assert np.linalg.det(cell) < 0
    rng = np.random.default_rng(len(name))
    free = graph_name(dict(enumerate(symbols)), bonds)
    seen = set()
    for _ in range(5):
        order = rng.permutation(n)
        place = np.argsort(order)
        turn = rotation_about(rng.normal(size=3), rng.uniform(0, 6))
        # the first atom at a corner of the cell: 0.0 along some axes, 1.0 along others
        y = x @ turn.T
        fractional = (y - y[0]) @ np.linalg.inv(cell) + rng.integers(0, 2, 3)
        wrapped = (fractional + rng.integers(-3, 4, (n, 3)))[order] @ cell
        here = [symbols[i] for i in order]
        found = _as_set(bond_pairs(wrapped, here, cell, [True] * 3, radii=NARROW))
        assert found == {tuple(sorted((int(place[i]), int(place[j])))) for i, j in bonds}
        assert graph_name(dict(enumerate(here)), found) == free
        assert len(connected_pieces(range(n), found)) == 1
        state = NetworkState.from_graph(dict(enumerate(here)), found)
        seen.add(canonical_key(state, ()))
        # made whole again, the distances are those of the free complex
        whole = whole_piece(wrapped, list(range(n)), found, cell, [True] * 3)
        d = np.linalg.norm(whole[:, None] - whole[None], axis=-1)
        d0 = np.linalg.norm(x[order][:, None] - x[order][None], axis=-1)
        assert np.allclose(d, d0, atol=1e-9)
    assert len(seen) == 1


def test_a_ring_holds_by_five_beside_two_bridges():
    symbols, _, bonds = _bridged_half_sandwiches()
    state = NetworkState.from_graph(dict(enumerate(symbols)), bonds)
    assert haptic_donors(0, 5, state.symbols, state.neighbors) == set(range(4, 9))
    assert haptic_donors(1, 15, state.symbols, state.neighbors) == set(range(14, 19))
    assert haptic_donors(0, 2, state.symbols, state.neighbors) == {2}


def test_two_metals_across_a_bridge_are_within_reach_of_the_distance_rule():
    symbols, x, bonds = _bridged_half_sandwiches()
    assert _as_set(bond_pairs(x, symbols)) - _as_set(bonds) == {(0, 1)}
    assert _as_set(bond_pairs(x, symbols, radii=NARROW)) == _as_set(bonds)


@pytest.mark.parametrize("name", ["octahedral, two ligands", "trigonal bipyramidal",
                                  "two chelates", "five-fold rings and bridges"])
def test_a_network_of_a_complex_does_not_depend_on_its_numbers(name):
    symbols, _, bonds = COMPLEXES[name]()
    rng = np.random.default_rng(3)
    # with a water to react with
    n = len(symbols)
    symbols, bonds = [*symbols, "O", "H", "H"], bonds | {(n, n + 1), (n, n + 2)}
    found = []
    for _ in range(3):
        place = rng.permutation(n + 3)
        root = NetworkState.from_graph(
            {int(place[i]): s for i, s in enumerate(symbols)},
            [(int(place[i]), int(place[j])) for i, j in bonds])
        net = enumerate_network(root, [BondChange(breaks=1, forms=1)],
                                framework=(), max_depth=1)
        balance = next(v for v in net.verdicts if v.id == "law.atom_balance")
        assert balance.severity.name == "PASS"
        found.append((set(net.states), {(e.source, e.target) for e in net.edges}))
    assert len(found[0][0]) > 1
    assert found[0] == found[1] == found[2]


@pytest.mark.parametrize("seed", range(3))
def test_the_operations_of_a_crystal_do_not_depend_on_the_hand_of_its_cell(seed):
    """Rock salt, 48 operations in its primitive cell; the same crystal with
    two vectors exchanged, atoms at 0 or 1 and up to three cells away."""
    cell = np.array([[0, 2.8, 2.8], [2.8, 0, 2.8], [2.8, 2.8, 0]])
    rng = np.random.default_rng(seed)
    f = np.array([[0.0, 0, 0], [0.5, 0.5, 0.5]])
    for basis in (cell, cell[[1, 0, 2]]):
        x = (f + rng.integers(-3, 4, (2, 3))) @ basis
        operations = crystal_operations(x, basis, [11, 17])
        assert len(operations) == 48
        for op in operations:
            assert np.allclose(op.rotation @ op.rotation.T, np.eye(3))
            assert op.permutation.tolist() == [0, 1]


@pytest.mark.parametrize("seed", range(3))
def test_a_left_handed_slab_has_the_sites_and_operations_of_the_right_handed(seed):
    from collections import Counter

    from ase.build import fcc111, fcc211

    from srxnkit.surfaces import find_adsorption_sites
    from srxnkit.symmetry import layer_operations
    rng = np.random.default_rng(seed)
    for slab in (fcc111("Pt", (2, 2, 3), a=3.92, vacuum=8.0),
                 fcc211("Pt", (3, 1, 3), a=3.92, vacuum=8.0)):
        other = Atoms(slab.numbers, slab.positions + rng.integers(-3, 4, (len(slab), 2))
                      @ slab.cell[:2], cell=slab.cell[:][[1, 0, 2]], pbc=slab.pbc)
        assert np.linalg.det(other.cell[:]) * np.linalg.det(slab.cell[:]) < 0
        said = [(len(layer_operations(s.positions, s.cell[:], s.numbers)),
                 Counter((t.kind, t.coordination, t.beneath_layer, t.multiplicity)
                         for t in find_adsorption_sites(s.positions, s.cell[:], s.numbers)))
                for s in (slab, other)]
        assert said[0] == said[1]
