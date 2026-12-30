"""The Hessian of a structure through any ASE calculator, by finite
displacement.

For a structure ASE is already holding -- a relaxed molecule, a slab, a
stationary point of a reaction.  The forces at each displaced structure go to
:mod:`srxnkit.validation.modes`, which is where the physics is, and the
modes are judged by :mod:`srxnkit.validation.mode_checks`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..validation import mode_checks as vibration_guards
from ..validation import mode_reduction as vib_reduction
from ..validation import modes as vib_est
from ..validation.modes import DEFAULT_DELTA_A

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..symmetry.operations import SymmetryOperation

__all__ = ["modes_from_calculator"]


def modes_from_calculator(atoms: Atoms, calculator: Calculator | None = None,
                          active: Iterable[int] | None = None,
                          delta_A: float = DEFAULT_DELTA_A,
                          expected_zero_modes: int | None = None, label: str = "ase",
                          operations: Iterable[SymmetryOperation] | None = None,
                          verify_symmetry: bool = True, expected_order: int = 0) -> dict:
    """The Hessian of ``atoms`` by finite displacement, and its modes.

    For a structure ASE is already holding -- a relaxed molecule, a slab from a
    DFT or MLIP workflow.  The displacement loop is written out rather than
    delegated to ``ase.vibrations.Vibrations`` so that the modes, their
    conventions and their guards are the ones in
    :mod:`srxnkit.validation.modes`: ASE's own class keeps the **last**
    ``3N-6`` of whatever it is handed and returns Cartesian eigenvectors, both
    of which are exactly the details a caller gets wrong.

    ``operations`` -- symmetry operations of the structure, e.g.
    :func:`srxnkit.symmetry.layer_operations` -- displaces one
    atom per orbit along the directions its site symmetry does not already
    supply, and rebuilds the rest (:mod:`srxnkit.validation.mode_reduction`).
    With ``verify_symmetry`` one omitted column is also computed directly and
    compared, two force calls that catch operations the relaxation broke.

    ``expected_order`` is 0 for a minimum, where an imaginary mode is a failure, and 1 for a
    transition state, where the caller counts them
    (:func:`srxnkit.validation.transition_checks.stationary_order`).

    The atoms object's positions are restored before returning, including on
    failure: a half-displaced structure left behind is a defect in whatever runs
    next, not here.
    """
    if calculator is not None:
        atoms.calc = calculator
    if atoms.calc is None:
        raise ValueError("no calculator: pass one, or attach it to the atoms")
    plan = vib_est.displacement_plan(len(atoms), active, delta_A=delta_A)
    reduced = vib_reduction.reduce_plan(plan, operations) if operations else None
    steps = reduced.steps if reduced else plan.steps
    check = reduced.omitted[:2] if reduced and verify_symmetry else ()
    ref = atoms.get_positions().copy()
    forces, check_forces = {}, {}
    try:
        reference_forces = np.asarray(atoms.get_forces(), float)
        for step in steps:
            atoms.set_positions(plan.displaced(ref, step))
            forces[step] = np.asarray(atoms.get_forces(), float)
        for step in check:
            atoms.set_positions(plan.displaced(ref, step))
            check_forces[step] = np.asarray(atoms.get_forces(), float)
    finally:
        atoms.set_positions(ref)

    if reduced:
        computed = forces
        forces = vib_reduction.complete_forces(reduced, computed)
    h = vib_est.hessian_from_forces(plan, forces)
    masses = np.asarray(atoms.get_masses(), float)[list(plan.active)]
    modes = vib_est.modes_from_hessian(h["hessian_eV_per_A2"], masses, plan, h)
    report = vibration_guards.analyze_modes(
        modes, label, expected_zero_modes=expected_zero_modes, expected_order=expected_order)
    # only the moving atoms have to be stationary: a partial Hessian is
    # taken with the rest frozen wherever they are, forces and all
    report.add(vibration_guards.reference_is_stationary(
        float(np.abs(reference_forces[list(plan.active)]).max()), h, label))
    if reduced:
        report.add(reduced.verdict())
        if check_forces:
            report.add(vib_reduction.reconstruction_error(reduced, computed,
                                                          check_forces))
    return dict(modes=modes, hessian=h, report=report,
                force_evaluations=len(steps) + len(check) + 1,
                zero_point_energy_eV=vib_est.zero_point_energy_eV(modes),
                reference_forces=reference_forces)
