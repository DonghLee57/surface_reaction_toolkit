"""Bond graphs: covalent radii, minimum image, layer operations as permutations."""

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms

from srxnkit.graphs.bonds import (
    bond_graph_mapping,
    bond_lengths,
    bond_pairs,
    covalent_distance,
    covalent_radius,
)


def test_bonds_cross_the_periodic_boundary():
    chain = Atoms("H2", positions=[[0.1, 0, 0], [2.9, 0, 0]], cell=[3.0, 10, 10],
                  pbc=[True, False, False])
    assert bond_pairs(chain.get_positions(), ["H", "H"], chain.cell, chain.pbc) == [(0, 1)]
    assert bond_pairs(chain.get_positions(), ["H", "H"]) == []
    with pytest.raises(ValueError):
        bond_pairs(chain.get_positions(), ["H", "H"], None, chain.pbc)


def test_a_molecule_across_the_cell_boundary_keeps_its_bonds():
    """Measured without periodic images, a water molecule wrapped across the
    boundary of a slab cell would read as broken, and an intact adsorbate as
    dissociated."""
    from srxnkit.graphs.bonds import molecule_bonds
    water = Atoms("OH2", positions=[(0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)])
    whole = molecule_bonds(water)
    assert whole == {(0, 1), (0, 2)}
    slab = Atoms("Cu", positions=[(1.0, 1.0, 1.0)], cell=[5.0, 5.0, 20.0],
                 pbc=(True, True, False)) + water
    slab.positions[1:] += (0.1, 2.0, 5.0)        # O at x = 0.1, one H at x = -0.14
    slab.wrap()                                  # that H wrapped to x = 4.86
    assert np.ptp(slab.positions[1:, 0]) > 3.0
    assert molecule_bonds(slab, [1, 2, 3]) == whole
    assert set(bond_pairs(slab.positions[1:], ["O", "H", "H"])) != whole


def test_a_gas_molecule_in_a_box_of_zero_cell_is_not_periodic():
    from srxnkit.graphs.bonds import molecule_bonds
    co = Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.13)], pbc=True)   # cell zero
    assert molecule_bonds(co) == {(0, 1)}
    assert covalent_distance("C", "O") == pytest.approx(0.76 + 0.66)
    assert covalent_distance("C", "O", {"C": 0.70}) == pytest.approx(0.70 + 0.66)


# ethyl acetate, CC(=O)OCC: 0 CH3, 1 C, 2 O=, 3 O, 4 CH2, 5 CH3, H 6-13
ESTER = ["C", "C", "O", "O", "C", "C"] + ["H"] * 8
ESTER_BONDS = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5),
               (0, 6), (0, 7), (0, 8), (4, 9), (4, 10), (5, 11), (5, 12), (5, 13)]


def test_the_same_labeled_graph_maps_onto_itself():
    assert bond_graph_mapping(ESTER, ESTER_BONDS, ESTER, ESTER_BONDS) == list(range(14))


def test_graphs_of_other_molecules_or_elements_do_not_map():
    # same element counts and bond count, different molecule: methyl formate
    # skeleton rearranged into a C-C-O-C-O chain
    chain = [(0, 1), (1, 3), (3, 4), (4, 2), (4, 5)] + ESTER_BONDS[5:]
    assert bond_graph_mapping(ESTER, ESTER_BONDS, ESTER, chain) is None
    assert bond_graph_mapping(ESTER, ESTER_BONDS, ["N"] + ESTER[1:], ESTER_BONDS) is None
    assert bond_graph_mapping(ESTER, ESTER_BONDS, ESTER, ESTER_BONDS[:-1]) is None


def test_a_carbon_with_four_bonds_is_not_bonded_to_a_metal_beside_it():
    h = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * 1.09 / np.sqrt(3)
    x = np.vstack([[[0, 0, 0]], h, [[0, 0, 2.9]]])
    names = ["C", "H", "H", "H", "H", "Zr"]
    assert (0, 5) not in bond_pairs(x, names)
    # a methyl, with room for it, is
    assert (0, 4) in bond_pairs(np.delete(x, 1, axis=0), ["C", "H", "H", "H", "Zr"])


@every("element, length, nearest", [("H", 0.74, 0.90), ("F", 1.42, 1.72)])
def test_the_molecules_longer_than_their_radii_are_bonded(element, length, nearest):
    """H2 as potentials give it, 0.75 A, was past 1.2 times the radii by 0.006 A; F2 never
    had a bond."""
    from srxnkit.graphs.bonds import molecule_bonds

    def pair(d, copies=1):
        x = [[20.0 * k + s, 0, 0] for k in range(copies) for s in (0.0, d)]
        return Atoms([element] * len(x), positions=x)

    assert covalent_distance(element, element) == length
    assert molecule_bonds(pair(1.1 * length)) == {(0, 1)}
    assert molecule_bonds(pair(nearest)) == set()
    # so by the search of neighbors, for many atoms
    assert len(molecule_bonds(pair(1.19 * length, copies=40))) == 40
    # a radius that is given is the one used
    assert covalent_distance(element, element, {element: 0.5}) == 1.0
    assert molecule_bonds(pair(1.1), radii={element: 0.5}) == {(0, 1)}


def test_bond_lengths_are_those_of_the_pairs():
    symbols, others = ["H", "C", "F"], ["F", "H"]
    table = bond_lengths(symbols, others)
    assert table.shape == (3, 2) and bond_lengths([]).shape == (0, 0)
    for i, a in enumerate(symbols):
        for j, b in enumerate(others):
            assert table[i, j] == covalent_distance(a, b)
    assert table[1, 1] == pytest.approx(covalent_radius("C") + covalent_radius("H"))
