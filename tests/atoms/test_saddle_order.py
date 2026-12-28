"""Stationary points that are not first-order saddles, on potentials of one atom
where the order is read off the formula: none may pass as a transition state,
whichever method found it."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from srxnkit.atoms import find_saddle

METHODS = ("dimer", "eigenvector", "artn")


class OnePoint(Calculator):
    """``E = sum_c k_c x_c^2 / 2 + q_c x_c^4``."""
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, k, q):
        super().__init__()
        self.k, self.q = np.array(k, float), np.array(q, float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions[0]
        self.results = dict(energy=float(self.k @ x**2 / 2 + self.q @ x**4),
                            forces=-(self.k * x + 4 * self.q * x**3)[None])


def _search(k, q, method):
    atoms = Atoms("H", [[0.0, 0.0, 0.0]])
    atoms.calc = OnePoint(k, q)
    return find_saddle(atoms, method=method, direction=np.array([[1.0, 0.0, 0.0]]),
                       rigid="none")


@every("method", METHODS)
def test_a_first_order_saddle_is_accepted(method):
    got = _search([-2, 2, 2], [1, 0, 0], method)
    assert got["trusted"] and got["verification"]["order"] == 1


@every("method", METHODS)
@every("k,q", [([-2, -1, 2], [1, 0.5, 0]), ([-2, -2, -2], [1, 1, 1])],
       ids=["second order", "third order"])
def test_a_saddle_of_higher_order_is_left_or_rejected(k, q, method):
    """What is trusted has one negative curvature by the formula, too."""
    got = _search(k, q, method)
    x = got["atoms"].positions[0]
    curvature = np.array(k) + 12 * np.array(q) * x**2
    if got["trusted"]:
        assert (curvature < 0).sum() == 1
        assert np.abs(np.array(k) * x + 4 * np.array(q) * x**3).max() < 0.05
    else:
        assert not got["saddle"]["converged"] or got["verification"]["order"] > 1


def test_soft_extra_modes_are_left_one_after_the_other():
    """The reaction along x at the top of two soft double wells: a push leaves one of
    them only, and what it reaches, still of second order, is pushed again."""
    got = _search([-2, -0.2, -0.1], [1, 0.1, 0.1], "dimer")
    x = got["atoms"].positions[0]
    assert got["trusted"] and got["verification"]["order"] == 1
    np.testing.assert_allclose(np.abs(x), [0.0, np.sqrt(0.5), 0.5], atol=0.03)
    assert got["saddle"]["energy_eV"] == pytest.approx(-0.1 / 4 - 0.1 / 16, abs=1e-4)


@every("method", METHODS)
@every("k,q", [([-2, 0, 2], [1, 0, 0]), ([0, 0, 0], [0, 0, 0])],
       ids=["ridge", "plane"])
def test_a_flat_ridge_is_not_a_transition_state(k, q, method):
    got = _search(k, q, method)
    assert not got["trusted"]
    if got["saddle"]["converged"]:
        flat = [v for v in got["guards"]["verdicts"]
                if v["id"] == "transition.no_flat_direction"]
        assert flat and flat[0]["severity"] == "FAIL"
