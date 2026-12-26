"""The searches return the keys that their types name, and no others."""

from __future__ import annotations

import pytest

pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import (
    ConnectedPathArtifact,
    MinimumArtifact,
    PathArtifact,
    SaddleArtifact,
    StepRecord,
    barrier_between,
    connected_path,
    find_saddle,
    relax_to_minimum,
)

#: only with a ``workdir``
WRITTEN = {"path", "structures"}


def _adatom(site):
    slab = fcc111("Al", (2, 2, 1), vacuum=6)
    slab.set_constraint(FixAtoms(range(4)))
    add_adsorbate(slab, "Cu", 1.9, site)
    return slab


def test_the_keys_are_those_of_the_types(tmp_path):
    ends = [relax_to_minimum(_adatom(site), EMT(), verify=False, workdir=tmp_path)
            for site in ("fcc", "hcp")]
    assert set(ends[0]) == set(MinimumArtifact.__annotations__)
    a, b = (end["atoms"] for end in ends)
    step = barrier_between(a, b, EMT())
    assert set(step) == set(StepRecord.__annotations__) and step["elementary"]
    assert set(step["path"]) == set(PathArtifact.__annotations__) - WRITTEN
    saddle = find_saddle(step["ts_atoms"], EMT())
    assert set(saddle) == set(SaddleArtifact.__annotations__) - WRITTEN
    chain = connected_path(a, b, EMT())
    assert set(chain) == set(ConnectedPathArtifact.__annotations__) - WRITTEN
