"""A minimum is held to one floor by the relaxation and by the count of its modes."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

from srxnkit.atoms import relax_to_minimum


class SoftWells(Calculator):
    """An H atom in two wells 0.7 A apart, 0.16 meV deep, with a top of -0.005 eV/A^2."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=None, system_changes=None):
        x = atoms.positions[0]
        stiff = np.array([0.0, 2.0, 3.0])
        force = -stiff * x + [0.005 * x[0] - 0.04 * x[0] ** 3, 0.0, 0.0]
        energy = 0.5 * stiff @ x ** 2 - 0.0025 * x[0] ** 2 + 0.01 * x[0] ** 4
        self.results = {"energy": float(energy), "forces": force[None]}


def test_a_light_atom_does_not_stay_on_a_soft_top():
    """-0.005 eV/A^2 is zero to the relaxation and, for H, 4.6i meV to the analysis (F167)."""
    atoms = Atoms("H", [[0.0, 0.1, 0.0]])
    run = relax_to_minimum(atoms, SoftWells(), rigid="none")
    assert run["trusted"] and run["verification"]["order"] == 0
    assert abs(run["atoms"].positions[0, 0]) == pytest.approx(0.354, abs=0.03)
    assert "minimum.soft_modes_left" in [v["id"] for v in run["guards"]["verdicts"]]
    # a heavy atom has no mode there that counts, and is left where it was
    heavy = Atoms("Au", atoms.positions)
    assert relax_to_minimum(heavy, SoftWells(), rigid="none")["atoms"].positions[0, 0] == 0.0
