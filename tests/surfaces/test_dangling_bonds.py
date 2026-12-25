"""Dangling bonds point where the crystal would have continued.

The ground truth needs no reference calculation: cut atoms off a slab and the
dangling bonds of the atoms left behind must point at the atoms that were
removed.  That checks the bond rule, the fitted arrangement, the choice of the
azimuth and its two conformations, on diamond (staggered) and wurtzite
(eclipsed).
"""

from math import comb

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.build import bulk, diamond100, diamond111, fcc111, surface

from srxnkit.graphs.bonds import bond_pairs
from srxnkit.graphs.elements import TYPICAL_VALENCE
from srxnkit.numerics import minimum_image
from srxnkit.surfaces import dangling_bonds
from srxnkit.surfaces.dangling_bonds import (
    bond_permutations,
    distinct_choices,
    find_dangling_bonds,
    passivate,
    probe_position,
    undercoordinated_atoms,
    vsepr_directions,
)
from srxnkit.symmetry import from_atoms, layer_operations

TETRA = np.degrees(np.arccos(-1.0 / 3.0))     # 109.47


def _cut(slab, n_planes):
    """Remove the ``n_planes`` outermost atomic planes on top."""
    z = np.round(slab.positions[:, 2], 2)
    planes = sorted(set(z), reverse=True)
    removed = np.flatnonzero(z >= planes[n_planes - 1])
    kept = np.setdiff1d(np.arange(len(slab)), removed)
    return slab[kept], kept, removed


def _worst_angle_to_removed(slab, n_planes, **kwargs):
    cut, kept, removed = _cut(slab, n_planes)
    bonds = find_dangling_bonds(cut, depth_A=0.5, **kwargs)
    cell, pbc = np.asarray(slab.cell), slab.pbc
    worst, checked = 0.0, 0
    for bond in bonds:
        parent = kept[bond.atom]
        targets = [minimum_image(slab.positions[r] - slab.positions[parent], cell, pbc)
                   for r in removed]
        targets = [t / np.linalg.norm(t) for t in targets if np.linalg.norm(t) < 2.9]
        assert targets, "every dangling bond was a bond to a removed atom"
        angle = min(np.degrees(np.arccos(np.clip(bond.direction @ t, -1, 1)))
                    for t in targets)
        worst = max(worst, angle)
        checked += 1
    return worst, checked, bonds


def test_three_tetrahedral_bonds_leave_one_along_the_fourth():
    ideal = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    fit = vsepr_directions(ideal[1:] * 2.35, 1)
    np.testing.assert_allclose(fit["directions"][0], ideal[0], atol=1e-9)
    assert fit["misfit_deg"] == pytest.approx(0.0, abs=1e-6)
    assert fit["azimuth"] == "bonds"


def test_two_bonds_leave_two_at_the_tetrahedral_angle():
    a, b = np.array([0.0, 0.8165, -0.5774]), np.array([0.0, -0.8165, -0.5774])
    d = vsepr_directions([a, b], 2)["directions"]
    assert np.degrees(np.arccos(d[0] @ d[1])) == pytest.approx(TETRA, abs=0.05)
    assert np.all(d[:, 2] > 0.5)                    # out of the surface


def test_an_isolated_atom_points_one_domain_out():
    fit = vsepr_directions(np.zeros((0, 3)), 4)
    assert fit["azimuth"] == "convention"
    assert np.max(fit["directions"][:, 2]) == pytest.approx(1.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("off_plane", [0.0, 1e-11, -1e-11])
def test_coplanar_bonds_leave_the_free_vertex_on_the_outward_side(sign, off_plane):
    """Three coplanar bonds fit a tetrahedron equally well with its free vertex
    above or below the plane; only the outward one is a dangling bond, whichever
    side round-off prefers."""
    planar = [0, 0, off_plane] + np.array([[1.0, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [-0.5, -np.sqrt(3) / 2, 0]])
    fit = vsepr_directions(planar, 1, outward=(0, 0, sign))
    assert fit["directions"][0][2] * sign > 0.99
    assert fit["misfit_deg"] == pytest.approx(19.47, abs=0.01)


def test_distorted_bonds_report_their_misfit():
    bonds = np.array([[0.0, 0.0, -1.0], [0.3, 0.0, -1.0], [0.0, 0.3, -1.0]])
    assert vsepr_directions(bonds, 1)["misfit_deg"] > 30.0


def test_arrangement_limits_are_refused():
    with pytest.raises(ValueError, match="more than 6"):
        vsepr_directions(np.ones((5, 3)), 2)
    with pytest.raises(ValueError, match="zero length"):
        vsepr_directions(np.zeros((1, 3)), 1)
    with pytest.raises(ValueError, match="conformation"):
        vsepr_directions(np.ones((1, 3)), 1, conformation="gauche")


@pytest.mark.parametrize("build, planes, bonded", [
    (lambda: diamond100("Si", size=(2, 2, 8), vacuum=8.0), 1, 2),
    (lambda: diamond111("Si", size=(2, 2, 10), vacuum=8.0), 1, 3),
    (lambda: diamond111("Si", size=(2, 2, 10), vacuum=8.0), 2, 1),
])
def test_diamond_dangling_bonds_point_at_the_removed_atoms(build, planes, bonded):
    worst, checked, bonds = _worst_angle_to_removed(build(), planes)
    assert checked and {b.bonded for b in bonds} == {bonded}
    assert worst < 0.01


def test_an_eclipsed_diamond_misses_the_crystal():
    """Defect: the wrong conformation for a hanging atom puts its bonds 60
    degrees off, where no crystal atom was."""
    slab = diamond111("Si", size=(2, 2, 10), vacuum=8.0)
    right, _, bonds = _worst_angle_to_removed(slab, 2, conformation="staggered")
    wrong, _, _ = _worst_angle_to_removed(slab, 2, conformation="eclipsed")
    assert {b.azimuth for b in bonds} == {"staggered"}
    assert right < 0.01 and wrong > 50.0


def test_wurtzite_c_axis_is_eclipsed():
    zno = surface(bulk("ZnO", "wurtzite", a=3.25, c=5.21), (0, 0, 1), 6,
                  vacuum=8.0) * (2, 2, 1)
    valences = {"Zn": 4, "O": 4}            # tetrahedral coordination in the crystal
    eclipsed, checked, _ = _worst_angle_to_removed(zno, 1, valences=valences,
                                                   conformation="eclipsed")
    staggered, _, _ = _worst_angle_to_removed(zno, 1, valences=valences)
    assert checked
    assert eclipsed < 1.5                    # the wurtzite u is not exactly 3/8
    assert staggered > 50.0


def test_si100_dangling_bonds_form_one_orbit():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    ops = layer_operations(*from_atoms(slab))
    bonds = find_dangling_bonds(slab, operations=ops)
    assert len(bonds) == 8 and len({b.atom for b in bonds}) == 4
    assert {(b.orbit, b.multiplicity) for b in bonds} == {(1, 8)}
    assert {b.label for b in bonds} == {"Si*#1"}


def test_distinct_choices_partition_every_choice():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    ops = layer_operations(*from_atoms(slab))
    bonds = find_dangling_bonds(slab, operations=ops)
    perms = bond_permutations(bonds, ops)
    assert len(perms) == len(ops)
    for count in range(len(bonds) + 1):
        choices = distinct_choices(len(bonds), count, perms)
        assert sum(m for _, m in choices) == comb(len(bonds), count)
    assert len(distinct_choices(len(bonds), 1, perms)) == 1
    with pytest.raises(ValueError, match="exceed"):
        distinct_choices(40, 20)
    with pytest.raises(ValueError, match="cannot choose"):
        distinct_choices(4, 5)


def test_passivation_caps_every_bond_at_the_covalent_length():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    bonds = find_dangling_bonds(slab)
    capped = passivate(slab, bonds)
    assert capped.get_chemical_formula() == "H8Si24"
    assert find_dangling_bonds(capped, elements=["Si"]) == []
    from ase.data import covalent_radii
    expected = covalent_radii[14] + covalent_radii[1]
    for k, bond in enumerate(bonds):
        h = capped.positions[len(slab) + k]
        assert np.linalg.norm(h - slab.positions[bond.atom]) == pytest.approx(expected)
        np.testing.assert_allclose(h, probe_position(slab, bond))


def test_passivation_refuses_a_clash():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    bond = find_dangling_bonds(slab)[0]
    with pytest.raises(ValueError, match="would sit"):
        passivate(slab, [bond, bond])


def test_bonds_into_the_slab_and_the_other_face_are_not_sites():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    top = find_dangling_bonds(slab, side="top")
    both = find_dangling_bonds(slab, side="both")
    assert all(b.direction[2] > 0 for b in top)
    assert len(both) == 2 * len(top)
    assert any(b.direction[2] < 0 for b in both)


def test_an_element_without_a_valence_is_refused_not_guessed():
    copper = fcc111("Cu", size=(2, 2, 4), vacuum=8.0)
    assert "Cu" not in TYPICAL_VALENCE
    with pytest.raises(ValueError, match=r"no valence for \['Cu'\]"):
        find_dangling_bonds(copper)
    assert find_dangling_bonds(copper, elements=["Si"]) == []


def test_undercoordinated_atoms_include_both_faces_and_depth():
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    records = undercoordinated_atoms(slab)
    assert len(records) == 8
    assert {r[5] for r in records} == {"top", "bottom"}
    assert max(r[4] for r in records) < 0.01


def test_long_cell_vectors_do_not_enlarge_the_neighbor_search(monkeypatch):
    """The lattice sets how many copies of the atoms are looked at, not the
    vectors it is given by."""
    slab = diamond100("Si", (2, 2, 4), vacuum=6.0)
    other = slab.copy()
    other.set_cell(np.array([[1, -2, 0], [3, -5, 0], [0, 0, 1]]) @ slab.cell[:])
    other.wrap()
    looked_at = []

    def counted(positions, *args, **kwargs):
        looked_at.append(len(positions))
        return bond_pairs(positions, *args, **kwargs)
    monkeypatch.setattr(dangling_bonds, "bond_pairs", counted)
    found = [sorted(b.multiplicity for b in find_dangling_bonds(s)) for s in (slab, other)]
    assert found[0] == found[1]
    assert looked_at[0] == looked_at[-1]
