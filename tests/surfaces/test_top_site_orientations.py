"""Distinct orientations on a three-fold top site: a flat H2 has three, a lone
atom or an upright molecule one, a skewed molecule six."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

ase = pytest.importorskip("ase")

from ase.build import fcc111


@every("molecule, expected", [
    ([[0.0, 0.0, 1.8]], 1),                                   # an atom
    ([[0.0, 0.0, 1.8], [0.0, 0.0, 2.54]], 1),                 # upright
    ([[-0.37, 0.0, 1.8], [0.37, 0.0, 1.8]], 3),               # flat, across a mirror
    ([[0.0, -0.37, 1.8], [0.0, 0.37, 1.8]], 3),               # flat, in a mirror
    ([[-0.357, -0.096, 1.8], [0.357, 0.096, 1.8]], 6),        # flat, skewed by 15 deg
])
def test_distinct_orientations_on_a_three_fold_top_site(molecule, expected):
    from srxnkit.surfaces.orientations import site_rotations
    from srxnkit.surfaces.placement import slab_sites
    from srxnkit.surfaces.readback import _orientation_multiplicity
    from srxnkit.symmetry import surface_operations
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=7.0)
    ops = surface_operations(slab)
    top = next(s for s in slab_sites(slab, ("top",), operations=ops)[0])
    stabilizer = site_rotations(top, ops, slab.cell)
    assert len(stabilizer) == 6
    symbols = ["H"] * len(molecule)
    assert _orientation_multiplicity(np.asarray(molecule), symbols,
                                     stabilizer) == expected
