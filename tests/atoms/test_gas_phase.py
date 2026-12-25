"""A gas molecule isolated and relaxed to a true minimum."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import isolated, relaxed_molecule
from srxnkit.atoms.gas_phase import GAS_VACUUM_A


def test_a_molecule_is_taken_out_of_its_cell_and_let_go():
    water = molecule("H2O", cell=[4, 4, 4], pbc=True)
    water.set_constraint(FixAtoms([0]))
    alone = isolated(water)
    assert not alone.pbc.any() and not alone.constraints
    assert alone.positions.min(axis=0) == pytest.approx(3 * [GAS_VACUUM_A])
    assert water.pbc.all() and water.constraints                   # the given one is kept
    assert alone.get_all_distances() == pytest.approx(water.get_all_distances())


def test_nitrogen_has_one_vibration():
    out = relaxed_molecule(molecule("N2"), EMT())
    assert out["trusted"]
    modes = np.array(out["mode_energies_eV"])
    assert (modes > 0.05).sum() == 1                               # 3 N - 5
    assert out["energy_eV"] == pytest.approx(out["atoms"].info.get("energy_eV", out["energy_eV"]))
