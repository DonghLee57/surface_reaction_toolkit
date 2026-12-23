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
from ase.build import fcc100, fcc111
from ase.constraints import FixAtoms

from srxnkit.surfaces import place_molecule, slab_sites
from srxnkit.surfaces.orientations import (
    Orientation,
    same_arrangement,
    site_frame,
    site_rotations,
)
from srxnkit.surfaces.starts import enumerate_starts
from srxnkit.symmetry import surface_operations


def _slab(build, metal):
    slab = build(metal, size=(2, 2, 3), vacuum=7.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))
    return slab


H2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])


CO = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.15]])


@pytest.mark.parametrize("build, orders", [
    (fcc111, {"top1": 6, "bridge2": 2, "hollow3-L1": 6, "hollow3-L2": 6}),
    (fcc100, {"top1": 8, "bridge2": 4, "hollow4-L1": 8}),
])
def test_site_stabilizers_follow_the_slab(build, orders):
    slab = _slab(build, "Cu")
    ops = surface_operations(slab)
    sites, _ = slab_sites(slab, operations=ops)
    got = {s.label: len(site_rotations(s, ops, slab.cell)) for s in sites}
    assert got == orders
    for s in sites:
        assert np.allclose(site_rotations(s, ops, slab.cell)[0], np.eye(3))


def _starts(slab, molecule, kinds=("top",), **grid):
    ops = surface_operations(slab)
    sites, _ = slab_sites(slab, kinds, operations=ops)
    binding = grid.pop("binding", [0])
    return enumerate_starts(slab, sites, ops, [(0, molecule)], binding, **grid)


def test_symmetry_leaves_one_start_per_distinct_arrangement():
    slab = _slab(fcc111, "Cu")
    starts, n = _starts(slab, CO, azimuth_step_deg=30)       # upright, 12 azimuths
    assert n == 12 and len(starts) == 1
    starts, _ = _starts(slab, H2, binding=[0, 1])             # either H down
    assert len(starts) == 1
    starts, _ = _starts(slab, CO, binding=[0, 1])             # C down, O down
    assert [s["label"] for s in starts] == ["top1_C0", "top1_O1"]
    starts, n = _starts(slab, H2, binding=[0, 1], tilts_deg=(0, 90),
                        azimuth_step_deg=30)
    assert n == 2 * (12 + 12 * 12)
    flat = [s for s in starts if s["orientation"].tilt_deg == 90]
    assert len(starts) == 4 and len(flat) == 3
    # the three flat starts are not related by any site operation, and every
    # grid direction is related to one of them
    ops = surface_operations(slab)
    site = starts[0]["site"]
    rotations = site_rotations(site, ops, slab.cell)
    rel = [s["structure"].positions[-2:] - s["structure"].positions[-2] for s in flat]
    for i in range(3):
        for j in range(i):
            assert not same_arrangement(rel[i], rel[j], ["H", "H"], rotations)
    for azimuth in range(0, 360, 30):
        x = np.array([[0, 0, 0], [0.74, 0, 0]]) @ \
            Orientation(0, azimuth, 0).rotation().T
        assert sum(same_arrangement(r, x, ["H", "H"], rotations) for r in rel) == 1


def test_a_molecule_turned_into_the_surface_is_lifted_clear():
    slab = _slab(fcc111, "Cu")
    sites, _ = slab_sites(slab, ("top",))
    upright = place_molecule(slab, CO, sites[0], height_A=1.0)
    assert upright.info["lifted_A"] == 0.0
    flat = place_molecule(slab, CO, sites[0], height_A=0.5,
                          orientation=Orientation(90.0, 0.0, 0.0))
    assert flat.info["lifted_A"] > 0.0
    assert flat.positions[-1, 2] == pytest.approx(flat.positions[-2, 2])


def _centered_axes(slab, step):
    """In-plane H2 axes (degrees mod 180) of the eta-2 starts, per site."""
    ops = surface_operations(slab)
    sites, every = slab_sites(slab, operations=ops)
    starts, _ = enumerate_starts(slab, sites, ops, [(0, H2)], [(0, 1)],
                                 tilts_deg=(0.0, 90.0), azimuth_step_deg=step,
                                 every_site=every)
    out = {}
    for s in starts:
        v = s["structure"].positions[-1] - s["structure"].positions[-2]
        key = "perpendicular" if abs(v[2]) > 0.7 else \
            round(float(np.degrees(np.arctan2(v[1], v[0])) % 180.0), 2)
        out.setdefault(s["site"].label, []).append(key)
    return out


def test_h2_bound_side_on_lies_along_its_azimuth_and_stands_at_90():
    frame = site_frame(H2.positions, (0, 1), ["H", "H"])
    assert np.allclose(frame[:, 1:], 0.0, atol=1e-9)          # along +x
    up = frame @ Orientation(90.0, 0.0, 0.0).rotation().T
    assert np.allclose(up[:, :2], 0.0, atol=1e-9)              # on end


def test_site_directions_follow_the_rows_a_fixed_step_misses():
    from ase.build import bcc110
    slab = bcc110("Fe", size=(3, 3, 4), vacuum=8.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 2 for atom in slab]))
    row = float(np.degrees(np.arctan(np.sqrt(2.0))))           # <111>, 54.74
    by_sites = _centered_axes(slab, "sites")
    by_step = _centered_axes(slab, 30.0)
    # every site has one perpendicular start, and the close-packed rows are
    # among the directions -- never on a 30 degree grid
    assert all(axes.count("perpendicular") == 1 for axes in by_sites.values())
    rows = [a for axes in by_sites.values() for a in axes
            if a != "perpendicular" and min(abs(a - row), abs(a - 180 + row)) < 0.1]
    assert rows
    assert not [a for axes in by_step.values() for a in axes
                if a != "perpendicular" and min(abs(a - row), abs(a - 180 + row)) < 0.1]
    assert sum(map(len, by_sites.values())) < sum(map(len, by_step.values()))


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
