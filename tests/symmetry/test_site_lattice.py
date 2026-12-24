"""The lattice of adsorption sites: pair classes are orbits of pairs under the
surface's operations, not distance shells, and supercell permutations reduce
arrangements of adsorbates to orbits with the right multiplicities."""

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("ase")
from ase.build import fcc100, fcc111

from srxnkit.symmetry import from_atoms, layer_operations
from srxnkit.symmetry.site_lattice import SurfaceLattice

A_PT = 3.92
D = A_PT / math.sqrt(2)


class _Site:
    def __init__(self, position, label):
        self.position, self.label = np.asarray(position, float), label


def _lattice(builder, tags):
    """Hollow sites 1 A above the top layer, over the atoms of the layers
    ``tags`` counts down (``fcc111``: 3 is the fcc hollow, 2 the hcp)."""
    slab = builder("Pt", (1, 1, 4), a=A_PT, vacuum=7.0)
    x, cell, z = from_atoms(slab)
    ops = layer_operations(x, cell, z)
    top = x[:, 2].max() + 1.0
    sites = [_Site((*x[k, :2], top), f"hollow-{t}")
             for t in tags for k in np.flatnonzero(slab.get_tags() == t)]
    return SurfaceLattice.from_sites(cell, sites, ops)


@pytest.fixture(scope="module")
def fcc():
    return _lattice(fcc111, (3,))


@pytest.fixture(scope="module")
def hollows():
    return _lattice(fcc111, (3, 2))


def _orbit_sizes(lattice, size, n):
    perms = lattice.supercell_permutations(size)
    ns = perms.shape[1]
    seen, sizes = set(), []
    for combo in itertools.combinations(range(ns), n):
        if combo in seen:
            continue
        orbit = {tuple(sorted(p[list(combo)])) for p in perms}
        seen |= orbit
        sizes.append(len(orbit))
    return sorted(sizes)


def test_pair_classes_are_orbits_not_distances(fcc, hollows):
    assert [round(c.distance_A / D, 3) for c in fcc.pair_classes(2.01 * D)] == \
        [1.0, 1.732, 2.0]
    assert all(c.coordination == {0: 6} for c in fcc.pair_classes(2.01 * D))
    classes = hollows.pair_classes(1.01 * D)
    # fcc-hcp exclusion, then fcc-fcc and hcp-hcp: same distance, two classes
    assert [round(c.distance_A / D, 3) for c in classes] == [0.577, 1.0, 1.0]
    assert sorted(c.basis_pair for c in classes[1:]) == [(0, 0), (1, 1)]
    assert hollows.n_orbits == 2


def test_without_operations_every_direction_is_its_own_class(fcc):
    bare = SurfaceLattice(fcc.a[:, 0], fcc.a[:, 1], fcc.basis)
    assert len(bare.pair_classes(1.01 * D)) == 3          # +-a1, +-a2, +-(a1-a2)


def test_a_3x3_supercell_has_its_translations_times_c3v(fcc):
    perms = fcc.supercell_permutations((3, 3))
    assert perms.shape == (9 * 6, 9)
    assert sorted(perms[0]) == list(range(9))


def test_two_adsorbates_in_3x3_are_neighbors_or_sqrt3_apart(fcc):
    assert _orbit_sizes(fcc, (3, 3), 2) == [9, 27]
    for n in range(1, 5):
        assert sum(_orbit_sizes(fcc, (3, 3), n)) == math.comb(9, n)


def test_neighbors_list_every_partner_with_its_class(fcc):
    classes = fcc.pair_classes(1.01 * D)
    table = fcc.neighbors((3, 3), classes)
    assert len(table) == 9 and all(len(row) == 6 for row in table)
    assert fcc.unravel((3, 3), fcc.site_index((3, 3), 2, 1, 0)) == (2, 1, 0)


def test_the_square_lattice_works_the_same_way():
    hollow = _lattice(fcc100, (2,))
    classes = hollow.pair_classes(1.5 * D)
    assert [c.coordination for c in classes] == [{0: 4}, {0: 4}]
    assert sum(_orbit_sizes(hollow, (3, 3), 3)) == math.comb(9, 3)


def test_a_lattice_of_sites_refuses_what_is_no_symmetry_of_it():
    from types import SimpleNamespace

    from srxnkit.symmetry import SurfaceLattice
    a1, a2 = (3.0, 0, 0), (0, 3.0, 0)
    sites = [SimpleNamespace(position=(0, 0, 1.0), label="top"),
             SimpleNamespace(position=(1.5, 1.5, 0.5), label="hollow")]
    lattice = SurfaceLattice.from_sites([a1, a2, (0, 0, 9)], sites)
    assert lattice.cell_area_A2 == pytest.approx(9.0) and lattice.n_basis == 2
    assert lattice.locate(lattice.position(2, -1, 1)) == (2, -1, 1)
    with pytest.raises(ValueError, match="no site"):
        lattice.locate((1.0, 0.0))

    def operation(turn_deg, shift=(0, 0)):
        t = np.radians(turn_deg)
        return SimpleNamespace(rotation=np.array([[np.cos(t), -np.sin(t)],
                                                  [np.sin(t), np.cos(t)]]), translation=shift)
    xy, names = [s.position for s in sites], [s.label for s in sites]
    assert SurfaceLattice(a1, a2, xy, names, [operation(0), operation(90)]).n_operations == 2
    with pytest.raises(ValueError, match="preserve the lattice"):
        SurfaceLattice(a1, a2, xy, names, [operation(60)])
    with pytest.raises(ValueError, match="another kind"):
        SurfaceLattice(a1, a2, xy, names, [operation(0, (1.5, 1.5))])
    with pytest.raises(ValueError, match="one name"):
        SurfaceLattice(a1, a2, xy, ["top"])
