"""Hessians reduced by symmetry against full ones, column by column, on free
molecules and on slabs, and the rigid motions of a molecule that is linear only
as far as a relaxation made it so."""

from __future__ import annotations

import itertools
from typing import ClassVar

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import add_adsorbate, fcc100, fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.morse import MorsePotential

from srxnkit.atoms import relax_to_minimum
from srxnkit.atoms.vibrations import modes_from_calculator
from srxnkit.numerics import rotation_about
from srxnkit.saddles.objective import rigid_basis
from srxnkit.symmetry import from_atoms, layer_operations
from srxnkit.symmetry.operations import SymmetryOperation

#: a mode of less than this is a zero mode, meV: the square root of round-off
ZERO_MEV = 0.05


def _compared(atoms, calculator, operations, active=None, zero=None):
    """Both Hessians at a displacement small enough for the third
    derivatives, which the two sum differently, not to show."""
    full, reduced = (modes_from_calculator(atoms.copy(), calculator, active=active,
                                           delta_A=2e-4, operations=ops)
                     for ops in (None, operations))
    assert reduced["force_evaluations"] < full["force_evaluations"]
    a, b = (r["modes"].energies("meV") for r in (full, reduced))
    assert (np.abs(a) < ZERO_MEV).sum() == (np.abs(b) < ZERO_MEV).sum() == zero
    real = np.abs(a) >= ZERO_MEV
    assert np.abs(a - b)[real].max() < 1e-4
    for r in (full, reduced):
        v = r["modes"].vectors.reshape(len(a), -1)
        assert np.abs(v @ v.T - np.eye(len(a))).max() < 1e-10
    ids = {v.id: v.severity.name for v in reduced["report"].verdicts}
    assert ids["vib.symmetry_reconstruction"] == "PASS"


def _signed_axes():
    """The 48 operations of the cube."""
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            yield np.eye(3)[list(order)] * np.array(signs)[:, None]


def _operations(x, rotations):
    """Those of ``rotations`` that map ``x``, about its center, onto itself."""
    out = []
    for r in rotations:
        d = np.linalg.norm((x @ r.T)[:, None] - x[None], axis=-1)
        if d.min(axis=1).max() < 1e-6:
            out.append(SymmetryOperation(r, np.zeros(3), d.argmin(axis=1)))
    return out


@pytest.mark.parametrize("shape,n_operations", [("Td", 24), ("Oh", 48), ("D3h", 12)])
def test_a_free_cluster_from_one_atom(shape, n_operations):
    cube = list(_signed_axes())
    if shape == "Td":
        x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 8**0.5
        rotations = cube
    elif shape == "Oh":
        x, rotations = np.r_[np.eye(3), -np.eye(3)] / 2**0.5, cube
    else:
        turns = [rotation_about([0, 0, 1], k * np.pi / 3) for k in range(6)]
        flips = [np.diag(s) for s in ((1, 1, 1), (1, -1, 1), (1, 1, -1), (1, -1, -1))]
        rotations = [t @ f for t in turns for f in flips]
        ring = [[np.cos(t), np.sin(t), 0] for t in np.arange(3) * 2 * np.pi / 3]
        x = np.r_[np.array(ring) / 3**0.5, [[0, 0, 0.82], [0, 0, -0.82]]]
    turn = rotation_about([0.3, -0.5, 0.8], 1.1)        # on no Cartesian axis
    operations = _operations(x, rotations)
    assert len(operations) == n_operations
    x = x @ turn.T
    operations = [SymmetryOperation(turn @ o.rotation @ turn.T, o.translation,
                                    o.permutation) for o in operations]
    calculator = MorsePotential(rcut1=8.0, rcut2=9.0)
    # breathe to the minimum along the only totally symmetric directions
    atoms = Atoms("Ar" * len(x), x)
    atoms.calc = calculator
    for _ in range(300):
        atoms.positions += 0.002 * atoms.get_forces()
    _compared(atoms, calculator, operations, zero=6)


@pytest.mark.parametrize("build,site", [(fcc111, "fcc"), (fcc100, "hollow")])
def test_an_adatom_and_the_layer_under_it(build, site):
    slab = build("Cu", (2, 2, 3), a=3.6, vacuum=8.0)
    add_adsorbate(slab, "Cu", 1.7, site)
    operations = layer_operations(*from_atoms(slab))
    top = [i for i, a in enumerate(slab) if a.tag <= 1]
    _compared(slab, EMT(), operations, active=top, zero=0)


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


@pytest.mark.parametrize("off", [0.0, 1e-6, 1e-4, 2e-3])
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
