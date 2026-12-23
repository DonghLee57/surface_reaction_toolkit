"""One site record from every kind of place: metal sites, dangling bonds,
reactive groups; and a site lattice built from any of them."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import bcc110, diamond100, fcc110, fcc111

from srxnkit.graphs.bonds import covalent_distance
from srxnkit.surfaces.adsorption_sites import find_adsorption_sites
from srxnkit.surfaces.dangling_bonds import (
    bond_permutations,
    find_dangling_bonds,
)
from srxnkit.surfaces.functional_groups import find_groups
from srxnkit.surfaces.sites import Site, as_site, as_sites
from srxnkit.symmetry import from_atoms, surface_operations
from srxnkit.symmetry.site_lattice import SurfaceLattice


def _si100():
    return diamond100("Si", size=(2, 2, 6), vacuum=8.0)


def test_a_metal_site_keeps_its_position_label_orbit_and_the_normal():
    slab = fcc111("Pt", size=(1, 1, 3), vacuum=8.0)
    x, cell, numbers = from_atoms(slab)
    found = find_adsorption_sites(x, cell, numbers, operations=surface_operations(slab))
    hollow = next(s for s in found if s.kind == "hollow")
    site = as_site(hollow)
    assert np.allclose(site.position, hollow.position) and site.label == hollow.label
    assert (site.kind, site.orbit, site.multiplicity) == ("hollow", hollow.orbit,
                                                          hollow.multiplicity)
    assert np.allclose(site.direction, (0, 0, 1)) and site.atom is None
    assert np.allclose(site.raised(1.0).position, hollow.position + (0, 0, 1.0))


@pytest.mark.parametrize("build, metal, expected", [
    (fcc111, "Cu", {"top1": 4, "bridge2": 12, "hollow3-L1": 4, "hollow3-L2": 4}),
    (fcc110, "Cu", {"top1": 4, "bridge2-2.55A": 4, "bridge2-3.61A": 4,
                    "hollow4-L1": 4}),
    (bcc110, "Fe", {"top1": 4, "bridge2-2.49A": 8, "bridge2-2.87A": 4,
                    "hollow3": 8}),
])
def test_every_orbit_has_its_own_label(build, metal, expected):
    slab = build(metal, size=(2, 2, 4), vacuum=8.0)
    x, cell, numbers = from_atoms(slab)
    found = find_adsorption_sites(x, cell, numbers, operations=surface_operations(slab))
    by_orbit = {s.orbit: s for s in found}
    labels = {s.label: s.multiplicity for s in by_orbit.values()}
    assert labels == expected                 # one label per orbit, none shared
    assert len(found) == sum(expected.values())


def test_a_dangling_bond_site_is_where_the_capping_atom_goes():
    slab = _si100()
    bonds = find_dangling_bonds(slab, operations=surface_operations(slab))
    assert bonds
    site = as_site(bonds[0], slab)
    parent = slab.positions[bonds[0].atom]
    assert site.kind == "dangling" and site.atom == bonds[0].atom
    assert np.linalg.norm(site.position - parent) == pytest.approx(
        covalent_distance("Si", "H"))
    assert np.allclose(site.direction, bonds[0].direction)
    assert np.linalg.norm(as_site(bonds[0], slab, element="O").position - parent) == \
        pytest.approx(covalent_distance("Si", "O"))
    with pytest.raises(ValueError, match="needs the slab"):
        as_site(bonds[0])


def test_a_reactive_group_site_is_its_terminal_atom_along_the_bond():
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    top = slab.positions[:, 2].max()
    oh = Atoms("OH", positions=[(0.0, 0.0, top + 2.0), (0.3, 0.0, top + 2.9)])
    slab += oh
    group = find_groups(slab, "O-H")[0]
    site = as_site(group, slab)
    assert site.kind == "group" and site.atom == group.parent
    assert np.allclose(site.position, slab.positions[group.terminal])
    bond = slab.positions[group.terminal] - slab.positions[group.parent]
    assert np.allclose(site.direction, bond / np.linalg.norm(bond))


def test_plain_records_and_an_empty_list():
    assert as_site(((1.0, 2.0, 3.0), "a")).label == "a"
    assert as_site({"position": (0, 0, 1), "label": "b", "orbit": 2}).orbit == 2
    s = Site(np.zeros(3), "c")
    assert as_site(s) is s
    with pytest.raises(ValueError, match="no sites"):
        as_sites([])


def test_a_site_lattice_from_the_dangling_bonds_of_si100():
    """What one record buys: the lattice gas of a coverage on a covalent
    surface, built exactly as on a metal's hollows."""
    slab = _si100()
    ops = surface_operations(slab)
    bonds = find_dangling_bonds(slab, operations=ops)
    # the operations that are symmetries of the bonds, directions included
    kept = [op for op in ops if bond_permutations(bonds, [op])]
    lattice = SurfaceLattice.from_sites(slab.cell.array, as_sites(bonds, slab), kept)
    assert lattice.n_basis == len(bonds) == 2 * 4        # two per atom, 2x2 cell
    assert lattice.n_orbits == len({b.orbit for b in bonds})
