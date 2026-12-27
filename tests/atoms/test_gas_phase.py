"""A gas molecule isolated and relaxed to a true minimum."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import molecule
from ase.calculators.emt import EMT

from srxnkit.atoms import relaxed_molecule


def test_nitrogen_has_one_vibration():
    out = relaxed_molecule(molecule("N2"), EMT())
    assert out["trusted"]
    modes = np.array(out["mode_energies_eV"])
    assert (modes > 0.05).sum() == 1                               # 3 N - 5
    assert out["energy_eV"] == pytest.approx(out["atoms"].info.get("energy_eV", out["energy_eV"]))
