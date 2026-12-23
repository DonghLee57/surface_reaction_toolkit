"""Pairs of sites found on a slab, classed by the slab's operations, not by
their distances."""

import math

import pytest

pytest.importorskip("ase")
from ase.build import fcc111

from srxnkit.surfaces.adsorption_sites import find_adsorption_sites
from srxnkit.symmetry import from_atoms, layer_operations
from srxnkit.symmetry.site_lattice import SurfaceLattice

A_PT = 3.92


D = A_PT / math.sqrt(2)


def _lattice(builder, labels):
    x, cell, z = from_atoms(builder("Pt", (1, 1, 4), a=A_PT, vacuum=7.0))
    ops = layer_operations(x, cell, z)
    sites = [s for s in find_adsorption_sites(x, cell, z, operations=ops)
             if s.label in labels]
    return SurfaceLattice.from_sites(cell, sites, ops)


@pytest.fixture(scope="module")
def fcc():
    return _lattice(fcc111, {"hollow3-L2"})


@pytest.fixture(scope="module")
def hollows():
    return _lattice(fcc111, {"hollow3-L2", "hollow3-L1"})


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
