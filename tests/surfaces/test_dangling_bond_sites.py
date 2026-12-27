"""Molecules bound along dangling bonds, placed and reduced by symmetry like
on any other site."""

import numpy as np
import pytest
from every_case import every

ase = pytest.importorskip("ase")

from ase.build import diamond100, molecule
from ase.constraints import FixAtoms
from ase.data import covalent_radii

from srxnkit.surfaces import place_molecule, slab_sites
from srxnkit.surfaces.dangling_bonds import find_dangling_bonds
from srxnkit.surfaces.orientations import Orientation
from srxnkit.surfaces.starts import enumerate_starts
from srxnkit.symmetry import surface_operations


@pytest.fixture(scope="module")
def slab():
    s = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    s.set_constraint(FixAtoms(indices=np.flatnonzero(s.positions[:, 2] < s.positions[:, 2].min() + 1.0)))
    return s


def _spin(degrees):
    return Orientation(0.0, float(degrees), 0.0)


def test_the_binding_atom_sits_along_the_dangling_bond(slab):
    bond = find_dangling_bonds(slab)[0]
    assert bond.direction[2] < 0.8                       # tilted, not along the normal
    placed = place_molecule(slab, molecule("NH3"), bond)
    n = placed.positions[len(slab)]
    si = slab.positions[bond.atom]
    assert np.linalg.norm(n - si) == pytest.approx(covalent_radii[14] + covalent_radii[7])
    np.testing.assert_allclose((n - si) / np.linalg.norm(n - si), bond.direction, atol=1e-9)
    # the N-H bonds point away along the bond, the lone pair at the Si
    rest = placed.positions[len(slab) + 1:].mean(axis=0) - n
    np.testing.assert_allclose(rest / np.linalg.norm(rest), bond.direction, atol=1e-6)
    assert placed.info["clear"] and placed.info["lifted_A"] == 0.0
    assert placed.info["site"] == bond.label


def test_a_given_bond_length_replaces_the_covalent_sum(slab):
    bond = find_dangling_bonds(slab)[0]
    placed = place_molecule(slab, molecule("NH3"), bond, bond_length_A=2.5)
    assert np.linalg.norm(placed.positions[len(slab)]
                          - slab.positions[bond.atom]) == pytest.approx(2.5)


def test_spin_turns_the_molecule_about_the_bond(slab):
    bond = find_dangling_bonds(slab)[0]
    a = place_molecule(slab, molecule("H2O"), bond, orientation=_spin(0.0))
    b = place_molecule(slab, molecule("H2O"), bond, orientation=_spin(90.0))
    n = len(slab)
    axis_point = a.positions[n]
    np.testing.assert_allclose(b.positions[n], axis_point)
    for k in (n + 1, n + 2):
        da, db = a.positions[k] - axis_point, b.positions[k] - axis_point
        # same distance from the bond line, same height along it, turned
        assert np.linalg.norm(np.cross(da, bond.direction)) == pytest.approx(
            np.linalg.norm(np.cross(db, bond.direction)))
        assert da @ bond.direction == pytest.approx(db @ bond.direction)
    assert not np.allclose(a.positions[n + 1], b.positions[n + 1])


def test_tilt_is_measured_from_the_bond(slab):
    bond = find_dangling_bonds(slab)[0]
    placed = place_molecule(slab, molecule("CO"), bond, binding=1,
                            orientation=Orientation(90.0, 0.0, 0.0))
    n = len(slab)
    axis = placed.positions[n] - placed.positions[n + 1]
    assert axis @ bond.direction == pytest.approx(0.0, abs=1e-9)


def test_the_slab_keeps_its_constraints_and_the_molecule_comes_last(slab):
    placed = place_molecule(slab, molecule("NH3"), find_dangling_bonds(slab)[0])
    assert placed.get_chemical_symbols()[len(slab):] == molecule("NH3").get_chemical_symbols()
    fixed = placed.constraints[0].get_indices()
    np.testing.assert_array_equal(fixed, slab.constraints[0].get_indices())


def test_a_clash_moves_the_molecule_out_along_the_bond(slab):
    bond = find_dangling_bonds(slab)[0]
    pushed = place_molecule(slab, molecule("NH3"), bond, clearance=2.0)
    assert pushed.info["lifted_A"] > 0.0
    n = pushed.positions[len(slab)] - slab.positions[bond.atom]
    np.testing.assert_allclose(n / np.linalg.norm(n), bond.direction, atol=1e-9)


def test_a_group_that_ends_in_no_hydrogen_needs_a_distance(slab):
    """A molecule is held a hydrogen bond beyond the H of a group; a group
    ending in another atom has no default distance."""
    from srxnkit.surfaces.sites import Site
    group = Site(slab.positions[0].copy(), "Si-X", "group", atom=0)
    with pytest.raises(ValueError, match="bond_length_A"):
        place_molecule(slab, molecule("H2O"), group)
    placed = place_molecule(slab, molecule("H2O"), group, bond_length_A=3.0)
    assert np.linalg.norm(placed.positions[len(slab)] - slab.positions[0]) >= 3.0


def test_dangling_bonds_are_sites_with_their_own_orbits(slab):
    reps, every = slab_sites(slab, ("dangling",))
    assert [s.kind for s in reps] == ["dangling"]
    assert len(every) == 8 and reps[0].multiplicity == 8
    both, _ = slab_sites(slab, ("top", "dangling"))
    assert len({s.orbit for s in both}) == len(both)    # families numbered apart


@every("name, expected", [("NH3", 3), ("H2O", 4)])
def test_starts_are_reduced_by_the_molecule_and_the_bond_symmetry(slab, name, expected):
    """A 30-degree grid about the bond gives 12 turns; the molecule's own
    rotation axis (C3 for NH3, C2 for H2O) and the mirror through the bond
    leave 3 and 4 -- the general enumeration, as on a metal site."""
    ops = surface_operations(slab)
    reps, _ = slab_sites(slab, ("dangling",), operations=ops)
    starts, n_grid = enumerate_starts(slab, reps, ops, [(0, molecule(name))], [0],
                                      azimuth_step_deg=30.0)
    assert n_grid == 12
    assert len(starts) == expected
    assert {s["site"].multiplicity for s in starts} == {8}  # one orbit of 8 bonds
    assert all(s["structure"].info["clear"] for s in starts)


def test_one_turn_gives_one_start_per_orbit_and_binding_atom(slab):
    ops = surface_operations(slab)
    reps, _ = slab_sites(slab, ("dangling",), operations=ops)
    starts, _ = enumerate_starts(slab, reps, ops, [(0, molecule("H2O"))], [0, 1])
    assert len(starts) == 2
    assert [s["binding"] for s in starts] == [0, 1]


def test_a_surface_without_dangling_bonds_is_refused():
    from ase.build import fcc111
    copper = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    with pytest.raises(ValueError, match="no dangling bonds|no \\['dangling'\\] sites"):
        slab_sites(copper, ("dangling",), valences={"Cu": 0})
