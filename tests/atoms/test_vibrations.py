"""Symmetry-reduced displacements rebuild the full Hessian.

Exact on a harmonic model -- a force-constant matrix built to have the
structure's symmetry, where central differences are exact -- and to the
finite-difference error on H/Pt(111) with EMT.
"""

import numpy as np
import pytest

pytest.importorskip("ase")
from ase.build import add_adsorbate, fcc111
from ase.calculators.emt import EMT

from srxnkit.symmetry import from_atoms, layer_operations
from srxnkit.validation.mode_reduction import (
    complete_forces,
    reconstruction_error,
    reduce_plan,
)
from srxnkit.validation.modes import (
    displacement_plan,
    hessian_from_forces,
    region_within_radius,
)
from srxnkit.validation.verdicts import Severity


@pytest.fixture(scope="module")
def h_on_pt():
    slab = fcc111("Pt", (3, 3, 3), a=3.92, vacuum=7.0)
    add_adsorbate(slab, "H", 0.9, "fcc")
    ops = layer_operations(*from_atoms(slab))
    h = len(slab) - 1
    active = region_within_radius(slab.positions, slab.cell, [h], 2.4)
    return slab, ops, active


def _symmetric_force_constants(slab, ops, seed=0):
    """A random symmetric 3N x 3N matrix averaged over the group."""
    n = len(slab)
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(3 * n, 3 * n))
    k = k + k.T
    avg = np.zeros_like(k)
    for op in ops:
        p = np.zeros((3 * n, 3 * n))
        for i, j in enumerate(op.permutation):
            p[3 * j:3 * j + 3, 3 * i:3 * i + 3] = op.rotation
        avg += p @ k @ p.T
    return avg / len(ops)


def test_two_directions_suffice_for_an_adatom_in_a_threefold_hollow(h_on_pt):
    slab, ops, _ = h_on_pt
    h = len(slab) - 1
    red = reduce_plan(displacement_plan(len(slab), [h]), ops)
    assert red.directions[h] in ((0, 2), (1, 2))
    assert red.n_force_evaluations == 5


def test_reduction_is_exact_on_a_harmonic_model(h_on_pt):
    slab, ops, active = h_on_pt
    k = _symmetric_force_constants(slab, ops)
    plan = displacement_plan(len(slab), active)
    red = reduce_plan(plan, ops)
    assert red.n_force_evaluations < plan.n_force_evaluations / 2

    def forces(step):
        u = np.zeros(3 * len(slab))
        a, c, s = step
        u[3 * a + c] = s * plan.delta_A
        return -(k @ u).reshape(-1, 3)

    full = hessian_from_forces(plan, {s: forces(s) for s in plan.steps})
    rebuilt = hessian_from_forces(plan, complete_forces(
        red, {s: forces(s) for s in red.steps}))
    assert np.abs(rebuilt["hessian_eV_per_A2"] - full["hessian_eV_per_A2"]).max() < 1e-10
    check = {s: forces(s) for s in red.omitted[:2]}
    assert reconstruction_error(red, {s: forces(s) for s in red.steps},
                                check).severity is Severity.PASS


def test_a_broken_symmetry_is_caught(h_on_pt):
    slab, ops, active = h_on_pt
    k = _symmetric_force_constants(slab, ops)
    h = len(slab) - 1
    k[3 * h + 1, 3 * h + 1] += 3.0                   # stiffen H along y only
    plan = displacement_plan(len(slab), active)
    red = reduce_plan(plan, ops)
    assert (h, 1, 1) in red.omitted                  # y comes from rotating x

    def forces(step):
        u = np.zeros(3 * len(slab))
        a, c, s = step
        u[3 * a + c] = s * plan.delta_A
        return -(k @ u).reshape(-1, 3)

    v = reconstruction_error(red, {s: forces(s) for s in red.steps},
                             {s: forces(s) for s in red.omitted})
    assert v.severity is Severity.FAIL


def test_reduction_matches_the_full_calculation_with_emt(h_on_pt):
    from srxnkit.atoms.vibrations import modes_from_calculator

    slab, ops, active = h_on_pt
    full = modes_from_calculator(slab.copy(), EMT(), active=active)
    red = modes_from_calculator(slab.copy(), EMT(), active=active, operations=ops)
    assert red["force_evaluations"] < full["force_evaluations"] / 2
    assert np.abs(np.abs(red["modes"].energies_eV)
                  - np.abs(full["modes"].energies_eV)).max() < 1e-4
    ids = {v.id: v.severity for v in red["report"].verdicts}
    assert ids["vib.symmetry_reconstruction"] is Severity.PASS


def test_only_the_active_atoms_need_to_be_stationary(h_on_pt):
    """A partial Hessian about a relaxed adsorbate is not spoiled by the
    forces on frozen substrate atoms that were never relaxed."""
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS

    from srxnkit.atoms.vibrations import modes_from_calculator

    slab, _, _ = h_on_pt
    slab = slab.copy()
    slab.positions[0, 2] += 0.3            # strain a substrate atom
    h = len(slab) - 1
    slab.set_constraint(FixAtoms(indices=list(range(h))))
    slab.calc = EMT()
    BFGS(slab, logfile=None).run(fmax=1e-4)
    slab.set_constraint()
    assert abs(slab.get_forces()[0]).max() > 0.1
    r = modes_from_calculator(slab, EMT(), active=[h])
    v = next(v for v in r["report"].verdicts if v.id == "vib.reference_is_stationary")
    assert v.severity == Severity.PASS
