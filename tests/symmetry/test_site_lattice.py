"""The lattice of adsorption sites: pair classes are orbits of pairs under the
surface's operations, not distance shells, and supercell permutations reduce
arrangements of adsorbates to orbits with the right multiplicities."""

import math

import numpy as np
import pytest

pytest.importorskip("ase")
from ase.build import fcc111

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


def test_neighbors_list_every_partner_with_its_class(fcc):
    classes = fcc.pair_classes(1.01 * D)
    table = fcc.neighbors((3, 3), classes)
    assert len(table) == 9 and all(len(row) == 6 for row in table)
    assert fcc.unravel((3, 3), fcc.site_index((3, 3), 2, 1, 0)) == (2, 1, 0)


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
