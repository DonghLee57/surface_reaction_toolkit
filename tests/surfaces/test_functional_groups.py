"""Reactive groups: found by bonds, on the chosen side, grouped by symmetry."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111

from srxnkit.surfaces.functional_groups import (
    find_groups,
    group_clearance_A,
    group_density_per_nm2,
)
from srxnkit.symmetry import layer_operations


def _hydroxylated(n_top=4, bottom=False):
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=7.0)
    x = slab.get_positions()
    top = [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1][:n_top]
    for i in top:
        slab += Atoms("OH", positions=[x[i] + [0, 0, 2.0], x[i] + [0, 0, 2.97]])
    if bottom:
        low = int(np.argmin(x[:, 2]))
        slab += Atoms("OH", positions=[x[low] - [0, 0, 2.0], x[low] - [0, 0, 2.97]])
    return slab


def _ops(slab):
    return layer_operations(slab.get_positions(), slab.cell, slab.get_atomic_numbers())


def test_four_equivalent_hydroxyls_are_one_orbit():
    slab = _hydroxylated()
    groups = find_groups(slab, "O-H", operations=_ops(slab))
    assert len(groups) == 4
    assert {g.label for g in groups} == {"O-H#1"}
    assert all(g.multiplicity == 4 for g in groups)
    for g in groups:
        assert slab[g.parent].symbol == "O" and slab[g.terminal].symbol == "H"
    area_nm2 = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])) / 100
    assert group_density_per_nm2(4, slab) == pytest.approx(4 / area_nm2)


def test_the_slab_symmetry_is_found_when_not_given():
    slab = _hydroxylated()
    assert ([g.label for g in find_groups(slab, "O-H")]
            == [g.label for g in find_groups(slab, "O-H", operations=_ops(slab))])


def test_with_no_operations_each_group_is_its_own_orbit():
    groups = find_groups(_hydroxylated(), "O-H", operations=())
    assert [g.label for g in groups] == ["O-H#1", "O-H#2", "O-H#3", "O-H#4"]


def test_the_side_is_respected_and_the_pattern_checked():
    slab = _hydroxylated(n_top=1, bottom=True)
    assert len(find_groups(slab, "O-H")) == 1
    assert len(find_groups(slab, "O-H", side="bottom")) == 1
    assert len(find_groups(slab, "O-H", side="both")) == 2
    assert find_groups(slab, "N-H") == []
    with pytest.raises(ValueError):
        find_groups(slab, "OH")


def test_a_bond_through_the_short_image_of_a_skewed_cell_is_found():
    # a 60-degree cell, a = 2 A: H at 0.4 a1 + 0.4 a2 from O rounds to itself
    # (1.39 A, not bonded) but its image -0.6 a1 + 0.4 a2 is 1.06 A (bonded)
    a = 2.0
    cell = [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]]
    c = np.array(cell)
    oh = 0.4 * c[0] + 0.4 * c[1] + [0, 0, 0.1]
    atoms = Atoms("OH", positions=[[0, 0, 10.0], [0, 0, 10.0] + oh], cell=cell,
                  pbc=[True, True, False])
    (g,) = find_groups(atoms, "O-H")
    assert (g.parent, g.terminal) == (0, 1)


def test_a_group_under_another_atom_has_a_narrow_channel():
    alone = _hydroxylated(n_top=1)
    # only the hydroxyl's own hydrogen is further out than its oxygen
    assert np.all(np.isinf(group_clearance_A(alone, find_groups(alone, "O-H"))))
    slab = _hydroxylated(n_top=2)
    groups = find_groups(slab, "O-H", operations=())
    spaced = group_clearance_A(slab, groups)      # the neighbor's hydrogen
    roof = slab.get_positions()[groups[0].parent] + [1.0, 0.0, 3.5]
    slab += Atoms("Pt", positions=[roof])
    covered = group_clearance_A(slab, groups)
    assert covered[0] == pytest.approx(1.0)
    assert np.all(spaced > 2.0)
    under = _hydroxylated(n_top=0, bottom=True)
    below = group_clearance_A(under, find_groups(under, "O-H", side="bottom"),
                              side="bottom")
    assert np.all(np.isinf(below))
