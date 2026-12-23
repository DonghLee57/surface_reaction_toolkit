"""Molecules bound through a group of atoms at once (eta-n).

A pi system binds across its plane: the ring of a cyclopentadienyl or arene
lies parallel to the surface over its site, and an olefin presents the face of
its C=C, not its end.  These pin that geometry, the bond rule that finds an
olefin's plane, and the rules for the distance and for one atom as a group.
"""

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.build import diamond100, fcc111, molecule

from srxnkit.graphs.bonds import bond_pairs
from srxnkit.surfaces import place_molecule, slab_sites
from srxnkit.surfaces.dangling_bonds import find_dangling_bonds
from srxnkit.surfaces.orientations import binding_indices, site_frame
from srxnkit.surfaces.starts import _binding_choices, enumerate_starts
from srxnkit.symmetry import surface_operations


@pytest.fixture(scope="module")
def copper():
    return fcc111("Cu", size=(3, 3, 3), vacuum=8.0)


@pytest.fixture(scope="module")
def top(copper):
    return next(s for s in slab_sites(copper)[0] if s.kind == "top")


def _carbons(m):
    return tuple(i for i, s in enumerate(m.get_chemical_symbols()) if s == "C")


def test_an_arene_lies_flat_over_its_site(copper, top):
    benzene = molecule("C6H6")
    ring = _carbons(benzene)
    placed = place_molecule(copper, benzene, top, binding=ring, height_A=2.1)
    carbons = placed.positions[len(copper):][list(ring)]
    assert np.ptp(carbons[:, 2]) < 1e-9                          # parallel to the surface
    assert carbons[:, 2].mean() - copper.positions[:, 2].max() == pytest.approx(2.1)
    np.testing.assert_allclose(carbons.mean(axis=0)[:2], top.position[:2], atol=1e-9)
    assert placed.info["clear"]


def test_an_olefin_presents_the_face_of_its_double_bond(copper, top):
    ethylene = molecule("C2H4")
    placed = place_molecule(copper, ethylene, top, binding=_carbons(ethylene),
                            height_A=2.0)
    x = placed.positions[len(copper):]
    # the whole planar molecule lies parallel to the surface
    assert np.ptp(x[:, 2]) < 1e-9


def test_the_olefin_plane_comes_from_its_bonds_not_the_whole_molecule():
    """Defect: taking the rest of the molecule for the olefin's neighbors.

    In cyclopropane, binding one C-C, the third carbon and the hydrogens are
    the rest of the molecule; their centroid lies in the ring plane, so a
    plane through them and the C-C is the ring, not the face of the bond.
    The bond rule picks the atoms bonded to the two carbons instead.
    """
    ring = molecule("C3H6_D3h")
    symbols = ring.get_chemical_symbols()
    pairs = bond_pairs(ring.positions, symbols)
    cc = (0, 1)
    assert cc in pairs
    bonded = sorted({j for i, j in pairs if i in cc} | {i for i, j in pairs if j in cc}
                    - set(cc))

    def normal_z(x):
        pts = x[list(cc) + bonded]
        return abs(np.linalg.svd(pts - pts.mean(axis=0))[2][2][2])

    assert normal_z(site_frame(ring.positions, cc, symbols)) == pytest.approx(1.0, abs=1e-4)
    assert normal_z(site_frame(ring.positions, cc)) < 0.5


def test_an_alkyne_takes_a_perpendicular_axis(copper, top):
    acetylene = molecule("C2H2")
    placed = place_molecule(copper, acetylene, top, binding=_carbons(acetylene),
                            height_A=2.0)
    x = placed.positions[len(copper):]
    assert np.ptp(x[:, 2]) < 1e-9                               # the line lies flat


def test_one_atom_as_a_group_is_that_atom(copper, top):
    nh3 = molecule("NH3")
    as_int = place_molecule(copper, nh3, top, binding=0)
    as_group = place_molecule(copper, nh3, top, binding=(0,))
    np.testing.assert_allclose(as_group.positions, as_int.positions)
    assert binding_indices([4, 2, 2]) == (2, 4)


def test_a_group_on_a_dangling_bond_needs_its_distance():
    """A ring centroid has no covalent radius: the distance must be given."""
    slab = diamond100("Si", size=(2, 2, 6), vacuum=8.0)
    bond = find_dangling_bonds(slab)[0]
    benzene = molecule("C6H6")
    ring = _carbons(benzene)
    with pytest.raises(ValueError, match="bond_length_A"):
        place_molecule(slab, benzene, bond, binding=ring)
    placed = place_molecule(slab, benzene, bond, binding=ring, bond_length_A=2.4)
    centroid = placed.positions[len(slab):][list(ring)].mean(axis=0)
    offset = centroid - slab.positions[bond.atom]
    # a flat ring on a tilted bond meets the neighboring atoms, and is moved out
    # along the bond until it clears them
    lifted = placed.info["lifted_A"]
    assert np.linalg.norm(offset) == pytest.approx(2.4 + lifted)
    np.testing.assert_allclose(offset / np.linalg.norm(offset), bond.direction, atol=1e-9)


def test_starts_mix_single_atoms_and_groups(copper):
    ethylene = molecule("C2H4")
    choices = _binding_choices([0, (0, 1)], len(ethylene))
    assert choices == [0, (0, 1)]
    with pytest.raises(ValueError, match="not in the molecule"):
        _binding_choices([(0, 9)], len(ethylene))
    representatives, _ = slab_sites(copper, kinds=("top",))
    starts, _ = enumerate_starts(copper, representatives, surface_operations(copper),
                                 [(0, ethylene)], choices, azimuth_step_deg=90.0)
    labels = {s["label"] for s in starts}
    assert any("eta2-0.1" in label for label in labels)
    assert any(label.endswith("C0") or "_C0" in label for label in labels)
