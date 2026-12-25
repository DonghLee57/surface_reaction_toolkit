"""A gas molecule from a structure: relaxed to a true minimum, its modes measured.

The isolated molecule is centered in vacuum without periodicity, relaxed by
eigenmode-following relaxation (rotations projected, any negative curvature
followed off) and its modes measured by finite differences.  The relaxed
structure, its energy and its mode energies are returned as data, for a
thermochemistry built on top.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..numerics.units import MEV
from ..saddles import FollowingSettings
from ..validation import transition_checks as transition_guards
from .relaxation import relax_to_minimum

if TYPE_CHECKING:
    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["GAS_VACUUM_A", "isolated", "relaxed_molecule"]

#: vacuum around the isolated molecule, A
GAS_VACUUM_A = 8.0


def isolated(molecule: Atoms) -> Atoms:
    """The molecule alone, centered in ``GAS_VACUUM_A`` of vacuum, no periodicity."""
    gas = molecule.copy()
    gas.set_constraint()
    gas.set_pbc(False)
    gas.set_cell(np.zeros((3, 3)))
    gas.center(vacuum=GAS_VACUUM_A)
    gas.set_pbc(False)
    return gas


def relaxed_molecule(molecule: Atoms, calculator: Calculator, *,
                     settings: FollowingSettings = FollowingSettings(fmax=0.005),
                     delta_A: float = 0.01,
                     floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                     tag: str = "gas") -> dict:
    """``molecule`` isolated and relaxed to a true minimum: the relaxation
    artifact of :func:`~.search.relax_to_minimum` (``atoms``,
    ``energy_eV``, ``verification`` with its verdicts, for the caller to
    absorb), with ``mode_energies_eV`` added."""
    relaxed = relax_to_minimum(isolated(molecule), calculator, settings=settings,
                               delta_A=delta_A, floor_meV=floor_meV,
                               tag=f"{tag} gas")
    relaxed["mode_energies_eV"] = [e * MEV for e in
                                   relaxed["verification"]["mode_energies_meV"]]
    return relaxed
