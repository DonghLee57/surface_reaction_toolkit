"""Hessians reduced by symmetry against full ones, column by column, on free
molecules and on slabs, and the rigid motions of a molecule that is linear only
as far as a relaxation made it so."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from srxnkit.atoms import relax_to_minimum
from srxnkit.saddles.objective import rigid_basis


class BentSprings(Calculator):
    """Two bonds of 1.17 A and one angle that wants to be 180 degrees."""
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions
        a, b = x[1] - x[0], x[2] - x[0]
        p, q = np.linalg.norm(a), np.linalg.norm(b)
        cosine = a @ b / (p * q)
        ga = 100 * (p - 1.17) * a / p + 3 * (b / (p * q) - cosine * a / p**2)
        gb = 100 * (q - 1.17) * b / q + 3 * (a / (p * q) - cosine * b / q**2)
        self.results = dict(
            energy=50 * ((p - 1.17) ** 2 + (q - 1.17) ** 2) + 3 * (1 + cosine),
            forces=np.array([ga + gb, -ga, -gb]))


@every("off", [0.0, 1e-6, 1e-4, 2e-3])
def test_a_nearly_linear_molecule_keeps_both_its_bends(off):
    """The turn about the axis moves the atoms by ``off``, all of it a bend:
    projected out as a rotation, it took a real mode with it."""
    atoms = Atoms("COO", [[0, off, 0], [0, 0, 1.17], [0, 0, -1.17]])
    assert len(rigid_basis(atoms.positions.ravel(), "all")) == 5
    atoms.calc = BentSprings()
    got = relax_to_minimum(atoms)["verification"]
    modes = np.array(got["mode_energies_meV"])
    assert got["expected_zero_modes"] == 5 and (np.abs(modes) < 1.0).sum() == 5
    assert modes[5] == pytest.approx(modes[6], abs=0.05) and modes[5] > 60
