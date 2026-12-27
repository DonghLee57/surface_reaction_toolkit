"""New multiple bonds are built with the lengths they have: against the
measured ones of small molecules."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

pytest.importorskip("scipy")

from srxnkit.geometry import embed_graph
from srxnkit.reactions import multiple_bonds

#: symbols, bonds, and the measured length of the multiple ones, A
#: (NIST Computational Chemistry Comparison and Benchmark Database)
MOLECULES = {
    "CO2": ("COO", [(0, 1), (0, 2)], {(0, 1): 1.162, (0, 2): 1.162}),
    "CO": ("CO", [(0, 1)], {(0, 1): 1.128}),
    "N2": ("NN", [(0, 1)], {(0, 1): 1.098}),
    "HCN": ("CNH", [(0, 1), (0, 2)], {(0, 1): 1.156}),
    "acetylene": ("CCHH", [(0, 1), (0, 2), (1, 3)], {(0, 1): 1.203}),
    "ethene": ("CCHHHH", [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)], {(0, 1): 1.339}),
}


def built(symbols, bonds, known):
    """From a start with every bond a third too long."""
    rng = np.random.default_rng(0)
    x = np.zeros((len(symbols), 3))
    for i, j in bonds:
        d = rng.normal(size=3)
        x[j] = x[i] + 2.0 * d / np.linalg.norm(d)
    return embed_graph(x, list(symbols), bonds, range(len(symbols)), known_bonds=known)


@every("name", MOLECULES)
def test_a_new_multiple_bond_has_its_length(name):
    symbols, bonds, measured = MOLECULES[name]
    got = built(symbols, bonds, [])
    assert not got.missing and not got.extra
    for (i, j), length in measured.items():
        here = np.linalg.norm(got.positions[i] - got.positions[j])
        assert here == pytest.approx(length, abs=0.03)


def test_carbon_dioxide_from_carbon_monoxide_starts_unstrained():
    """CO + O: the old bond goes from triple to double, the new one is double.
    With the stretching constant of CO2, 16.0 mdyn/A = 100 eV/A^2, a length of
    1.24 A, the one it used to get, starts with 7.5 eV/A."""
    x = [[0.0, 0.0, 0.0], [1.128, 0.0, 0.0], [-2.0, 0.6, 0.0]]
    got = embed_graph(x, ["C", "O", "O"], [(0, 1), (0, 2)], range(3), known_bonds=[(0, 1)])
    for j in (1, 2):
        length = np.linalg.norm(got.positions[j] - got.positions[0])
        assert length == pytest.approx(1.17, abs=0.03)
        assert 100.0 * abs(length - 1.162) < 3.0
    a, b = got.positions[1] - got.positions[0], got.positions[2] - got.positions[0]
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) < np.cos(np.deg2rad(170))


def test_which_bonds_are_multiple():
    def orders(symbols, bonds):
        neighbors = {i: set() for i in range(len(symbols))}
        for i, j in bonds:
            neighbors[i].add(j)
            neighbors[j].add(i)
        return multiple_bonds(dict(enumerate(symbols)), neighbors)

    chain = [(0, 1), (1, 2), (2, 3)]
    hydrogens = [(0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (3, 9)]
    assert orders("CCCCHHHHHH", chain + hydrogens) == {(0, 1): 2, (2, 3): 2}
    ring = [(i, (i + 1) % 6) for i in range(6)]
    benzene = orders("C" * 6 + "H" * 6, ring + [(i, i + 6) for i in range(6)])
    assert len(benzene) == 6 and set(benzene.values()) == {2}
    assert orders("CO", [(0, 1)]) == {(0, 1): 3}
    assert orders("CNH", [(0, 1), (0, 2)]) == {(0, 1): 3}
    assert orders("COHH", [(0, 1), (0, 2), (0, 3)]) == {(0, 1): 2}
    assert orders("CHHHH", [(0, i) for i in range(1, 5)]) == {}
