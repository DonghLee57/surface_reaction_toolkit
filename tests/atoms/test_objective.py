"""Distances between configurations through the shortest periodic image, and
when two numberings of a structure are the same minimum.

In the 60-degree cell of a hexagonal surface, rounding fractional coordinates
is not the shortest image: 0.4 a1 + 0.4 a2 (0.69 a) rounds to itself while
-0.6 a1 + 0.4 a2 is 0.53 a.  The distances below are checked on exactly that
displacement (the image itself is :func:`srxnkit.numerics.minimum_image`,
tested there).
"""

import numpy as np
import pytest

A = 2.0


CELL = np.array([[A, 0.0, 0.0], [A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]])


D = 0.4 * CELL[0] + 0.4 * CELL[1]                # rounds to itself


SHORT = np.sqrt(0.28) * A                        # |-0.6 a1 + 0.4 a2|


def test_vibrational_region_distances():
    from srxnkit.validation.modes import minimum_image_distances
    cell = np.array([[A, 0, 0], [A / 2, A * np.sqrt(3) / 2, 0], [0, 0, A]]) * 3
    x = np.array([[0.0, 0.0, 0.0], 0.4 * cell[0] + 0.4 * cell[1]])
    got = minimum_image_distances(x, cell, [0])
    assert got[1] == pytest.approx(np.sqrt(0.28) * 3 * A)


def test_displacements_between_configurations():
    pytest.importorskip("ase")
    from ase import Atoms

    from srxnkit.atoms.objective import largest_displacement, unwrap_to
    a = Atoms("H", positions=[[0, 0, 10.0]], cell=CELL, pbc=[True, True, False])
    b = a.copy()
    b.positions[0] += D
    assert largest_displacement(a.positions, b.positions, CELL, (True, True, False)) \
        == pytest.approx(SHORT)
    moved = unwrap_to(a, b)
    assert np.linalg.norm(moved[0] - a.positions[0]) == pytest.approx(SHORT)


def test_like_atoms_that_traded_places_are_the_same_structure():
    """Two Al atoms swapped, one of them across the periodic boundary: the
    largest displacement is zero after reordering within the element, and a
    lone O is left where it is."""
    from srxnkit.atoms.objective import largest_displacement, permuted_onto
    symbols = ["Al", "Al", "O", "Al"]
    a = np.array([[0.1, 0.0, 5.0], [1.0, 1.0, 5.0], [0.5, 0.5, 7.0], [1.9, 0.2, 6.0]])
    b = a[[3, 1, 2, 0]].copy()
    b[0] -= CELL[0]                       # the swapped atom, one cell over
    assert largest_displacement(a, b, CELL, (True, True, False)) > 1.0
    moved = permuted_onto(a, b, symbols, CELL, (True, True, False))
    assert largest_displacement(a, moved, CELL, (True, True, False)) == pytest.approx(0.0)
    assert np.allclose(moved[2], a[2])


def test_a_reordering_that_moves_hydrogens_to_other_carbons_is_not_kept():
    """Two CH2 groups, each turned and shifted. The nearest assignment hands
    hydrogens of one group to the other: four C-H bonds that no reaction
    broke.
    With ``preserve_bonding`` (the default) the labels stay as they were;
    the like-atom exchange of the test above is still found."""
    from srxnkit.atoms.objective import permuted_onto
    from srxnkit.graphs.bonds import bond_pairs
    symbols = ["C", "H", "H", "C", "H", "H"]
    reference = np.array([[0.0, 0.0, 0.0], [-0.6, 0.9, 0.0], [-0.6, -0.9, 0.0],
                          [3.0, 0.0, 0.0], [3.6, 0.9, 0.0], [3.6, -0.9, 0.0]])
    turned = np.array([[-0.41, -0.24, -0.42], [-0.06, -0.28, 0.60], [0.35, -0.53, -1.13],
                       [1.52, 1.25, -0.08], [1.07, 1.85, 0.70], [2.53, 1.56, -0.30]])
    bonds = set(bond_pairs(reference, symbols))
    assert set(bond_pairs(turned, symbols)) == bonds
    nearest = permuted_onto(reference, turned, symbols, preserve_bonding=False)
    assert len(set(bond_pairs(nearest, symbols)) ^ bonds) == 4
    kept = permuted_onto(reference, turned, symbols)
    assert set(bond_pairs(kept, symbols)) == bonds
    assert np.allclose(kept, turned)


def test_rotamers_are_one_minimum_by_bonds_and_two_by_positions():
    """Ethane with one methyl turned by 60 degrees: every hydrogen of that
    group moves by more than 1 A, the bonds are the same. A methyl carbon
    moved off its hydrogens is a different bond graph."""
    from ase.build import molecule
    from ase.calculators.emt import EMT

    from srxnkit.atoms.objective import AtomsObjective
    from srxnkit.atoms.verify import same_minimum
    ethane = molecule("C2H6")
    ethane.center(vacuum=5.0)
    turned = ethane.copy()
    axis = turned.positions[1] - turned.positions[0]
    group = [1] + [i for i in range(2, 8) if turned.get_distance(1, i) < 1.3]
    turned.rotate(60.0, axis, center=turned.positions[1].copy())
    turned.positions[[i for i in range(8) if i not in group]] = \
        ethane.positions[[i for i in range(8) if i not in group]]
    objective = AtomsObjective(ethane, EMT())
    x = objective.x_of(turned)
    assert not same_minimum(objective, "positions", "all")(x, ethane)
    assert same_minimum(objective, "bond_graph", "all")(x, ethane)
    broken = turned.copy()
    broken.positions[1] += 1.5 * axis / np.linalg.norm(axis)
    assert not same_minimum(objective, "bond_graph", "all")(objective.x_of(broken), ethane)
    with pytest.raises(ValueError):
        same_minimum(objective, "conformer", "all")


def test_like_atoms_that_traded_bonds_are_one_state_unless_held():
    """Two hydrogens of ethane, one on each carbon, trading places: the same
    bonds on exchanged atoms. One state by bonds while all may move. Held in
    place with its first carbon, the frozen hydrogen pins its label (one
    frozen hydrogen alone does not: the two carbons can still trade)."""
    from ase.build import molecule
    from ase.calculators.emt import EMT

    from srxnkit.atoms.objective import AtomsObjective
    from srxnkit.atoms.verify import same_minimum
    ethane = molecule("C2H6")
    ethane.center(vacuum=5.0)
    a = next(i for i in range(2, 8) if ethane.get_distance(0, i) < 1.3)
    b = next(i for i in range(2, 8) if ethane.get_distance(1, i) < 1.3)
    traded = ethane.copy()
    traded.positions[[a, b]] = ethane.positions[[b, a]]
    free = AtomsObjective(ethane, EMT())
    assert same_minimum(free, "bond_graph", "all")(free.x_of(traded), ethane)
    # hydrogen a frozen where it now sits, on carbon 1, and carbon 0 with it
    held = AtomsObjective(traded, EMT(), active=[i for i in range(1, 8) if i != a])
    x = held.x_of(traded)
    assert len(held.structure(x)) == 8 and held.structure(x).get_distance(a, b) > 1.5
    assert not same_minimum(held, "bond_graph", "auto")(x, ethane)
    assert same_minimum(held, "bond_graph", "auto")(x, traded)
