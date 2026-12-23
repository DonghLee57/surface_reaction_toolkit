"""The direction a bond-change hypothesis pushes along."""

import numpy as np
import pytest

from srxnkit.saddles import bond_change_direction

X = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [5.0, 5.0, 5.0]])


def test_a_bond_formed_brings_its_atoms_together():
    d = bond_change_direction(X, forming=[(0, 1)])
    assert d.shape == (4, 3)
    assert np.linalg.norm(d) == pytest.approx(1.0)
    assert d[0] @ (X[1] - X[0]) > 0 and d[1] @ (X[0] - X[1]) > 0
    np.testing.assert_allclose(d[2:], 0.0)


def test_a_bond_broken_moves_its_atoms_apart():
    d = bond_change_direction(X, breaking=[(0, 2)])
    assert d[0] @ (X[2] - X[0]) < 0 and d[2] @ (X[0] - X[2]) < 0


def test_a_group_moves_rigidly_with_its_atom():
    d = bond_change_direction(X, forming=[(0, 1)], groups={1: [3]})
    np.testing.assert_allclose(d[3], d[1])        # the fragment translates
    assert np.linalg.norm(d[3]) > 0


def test_a_bond_across_the_cell_boundary_uses_the_nearest_image():
    cell = np.diag([10.0, 10.0, 10.0])
    x = np.array([[0.5, 0.0, 0.0], [9.5, 0.0, 0.0]])
    d = bond_change_direction(x, forming=[(0, 1)], cell=cell, pbc=(True, True, True))
    # the image of atom 1 is at -0.5, so atom 0 moves toward -x, not +x
    assert d[0, 0] < 0 and d[1, 0] > 0


def test_impossible_hypotheses_are_refused():
    with pytest.raises(ValueError, match="at least one"):
        bond_change_direction(X)
    with pytest.raises(ValueError, match="cancel"):
        bond_change_direction(X, forming=[(0, 1)], breaking=[(0, 1)])
    with pytest.raises(ValueError, match="coincide"):
        bond_change_direction(np.zeros((2, 3)), forming=[(0, 1)])
    with pytest.raises(ValueError, match="not in the structure"):
        bond_change_direction(X, forming=[(0, 7)])
    with pytest.raises(ValueError, match="not in the structure"):
        bond_change_direction(X, forming=[(0, 1)], groups={1: [9]})
