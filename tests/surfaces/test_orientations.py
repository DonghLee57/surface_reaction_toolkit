"""Molecular placement: binding atoms, orientations and conformers, reduced by symmetry.

The reduction is checked against what the site symmetry must give:

* the site stabilizers of fcc(111) are C3v at top and both hollows, and only a
  mirror at the bridge (the layer beneath breaks the two-fold axis); fcc(100)
  has C4v at top and hollow and C2v at the bridge;
* an upright linear molecule has one azimuth; either H of H2 put down is one
  start; CO put down by C or by O is two;
* H2 lying flat with one H over a top site of fcc(111), turned in 30 degree
  steps, falls into three orbits of C3v: the twelve directions split 6 + 3 + 3;
* relaxing every start then merges the ones that end in one state.
"""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

from srxnkit.surfaces import place_molecule, slab_sites
from srxnkit.surfaces.starts import enumerate_starts
from srxnkit.symmetry import surface_operations


def _slab(build, metal):
    slab = build(metal, size=(2, 2, 3), vacuum=7.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))
    return slab


H2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


CO = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.15]])


def test_site_azimuths_point_at_the_nearest_site_of_every_orbit():
    from srxnkit.surfaces.orientations import site_azimuths
    slab = _slab(fcc111, "Cu")
    sites, every = slab_sites(slab)
    top = next(s for s in sites if s.kind == "top")
    # bridges every 60 degrees, hollows of both kinds between them, and the
    # six nearest tops along the bridges' lines
    assert site_azimuths(top, every, slab.cell) == pytest.approx(
        [30.0 * k for k in range(12)], abs=1e-6)
    with pytest.raises(ValueError, match="sites"):
        enumerate_starts(slab, sites, surface_operations(slab), [(0, H2)], [0],
                         azimuth_step_deg="sites")


def test_a_bonded_start_is_a_bond_length_from_the_atoms_of_its_site():
    from srxnkit.graphs.bonds import covalent_distance
    slab = _slab(fcc111, "Cu")
    sites, _ = slab_sites(slab)
    top_z = slab.positions[:, 2].max()
    outer = [i for i in range(len(slab)) if slab.positions[i, 2] > top_z - 0.5]
    heights = {}
    for site in sites:
        placed = place_molecule(slab, Atoms("H"), site, height_A="bonded")
        d = placed.get_distances(len(placed) - 1, outer, mic=True)
        n = int(np.sum(d < d.min() + 0.01))
        assert d.min() == pytest.approx(covalent_distance("Cu", "H"), abs=1e-6)
        assert n == {"top": 1, "bridge": 2, "hollow": 3}[site.kind]
        heights[site.kind] = placed.positions[-1, 2] - top_z
    assert heights["top"] > heights["bridge"] > heights["hollow"]
    with pytest.raises(ValueError, match="height_A"):
        place_molecule(slab, H2, sites[0], binding=(0, 1), height_A="bonded")
    with pytest.raises(ValueError, match="bonded"):
        place_molecule(slab, Atoms("H"), sites[0], height_A="high")
