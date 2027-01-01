"""A structure relaxed to a true minimum, with its evidence."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import numpy as np

from ..saddles import (
    FollowingSettings,
    MinimumResult,
    minimize,
    relax_with_mode_following,
)
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import MinimumArtifact
from .artifacts import artifact_record, search_setup, write_artifact
from .verify import DESCENT_FORCE_FRACTION, classify_stationary_point

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles.objective import CountedObjective

__all__ = ["relax_to_minimum"]

#: the push along a mode that the vibrational analysis finds imaginary, the steps down after it, and
#: how many are made.  Larger ones, up to 0.4 A, helped none of four structures that kept a mode of 2 meV
SOFT_PUSH_A = 0.1
SOFT_STEPS = 200
MAX_PUSHES = 4
#: forces below this are noise of a potential in single precision
LEAST_FMAX = 5.0e-5


def _verified_minimum(counted: CountedObjective, result: MinimumResult,
                      settings: FollowingSettings, rigid: str, report: GuardReport,
                      **common) -> tuple:
    """``(result, verification)``, moved off the soft modes that only the analysis sees.

    The relaxation takes a curvature above ``-curvature_floor_eV_A2`` for zero whatever atom
    moves; the analysis counts energies of modes, and for a light atom that floor is several
    meV.  So where it counts an imaginary mode, the structure is pushed along it both ways and
    goes down again, as long as the energy falls.
    """
    def checked(x):
        found = classify_stationary_point(counted.function, x, expected_order=0, rigid=rigid,
                                          **common)
        return found.pop("modes"), found.pop("report"), found

    modes, seen, found = checked(result.x)
    first, start, pushes = found["order"], result.energy_eV, 0
    calls = counted.calls
    while found["order"] and result.converged and pushes < MAX_PUSHES:
        pushes += 1
        soft = modes.cartesian()[int(np.argmin(modes.energies("meV")))].ravel()
        soft = soft / np.linalg.norm(soft.reshape(-1, 3), axis=1).max()
        curvature = abs(soft @ modes.hessian["hessian_eV_per_A2"] @ soft) / (soft @ soft)
        # a fixed force is met right where the push leaves it
        fmax = min(settings.fmax, max(DESCENT_FORCE_FRACTION * curvature * SOFT_PUSH_A, LEAST_FMAX))
        low = min((minimize(counted, result.x + sign * SOFT_PUSH_A * soft, fmax=fmax,
                            max_steps=SOFT_STEPS, max_step=settings.max_step, rigid=rigid,
                            optimizer="lbfgs") for sign in (1.0, -1.0)),
                  key=lambda trial: trial.energy_eV)
        if low.fmax > settings.fmax or low.energy_eV >= result.energy_eV:
            break
        modes, seen, found = checked(low.x)
        lowest = float(np.linalg.eigvalsh(modes.hessian["hessian_eV_per_A2"])[0])
        result = replace(result, x=low.x, energy_eV=low.energy_eV, forces=low.forces,
                         lowest_curvature_eV_A2=lowest)
    report.extend(seen.verdicts)
    if pushes:
        report.add(Verdict(
            "minimum.soft_modes_left", Severity.INFO,
            "a structure on a soft imaginary mode is moved off it", float(pushes),
            "0 when the relaxation ended in a minimum",
            f"{common['label']}: {first} imaginary mode(s) after the relaxation, "
            f"{found['order']} after {pushes} push(es), "
            f"{result.energy_eV - start:+.2e} eV"))
    return replace(result, force_calls=result.force_calls + counted.calls - calls), found


def relax_to_minimum(atoms: Atoms, calculator: Calculator | None = None, *,
                     active: Iterable[int] | None = None, rigid: str = "auto",
                     settings: FollowingSettings = FollowingSettings(),
                     verify: bool = True, delta_A: float = 0.01,
                     floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                     workdir: str | Path | None = None, tag: str = "minimum",
                     seed: int = 0) -> MinimumArtifact:
    """Relax ``atoms`` to a true minimum by eigenmode-following relaxation.

    Returns the artifact, with the relaxed structure under ``"atoms"`` (an
    ASE copy; the input is not moved).  ``verify`` adds the independent
    vibrational analysis, whose imaginary-mode count must be zero; where it is not, the
    structure is moved off the softest mode and goes down again.
    """
    objective, kind, counted = search_setup(atoms, calculator, active, rigid)
    result = relax_with_mode_following(counted, objective.x0(), settings,
                                       rigid=kind, seed=seed)
    report = GuardReport(f"{tag} mode-following relaxation")
    checks, verification = GuardReport(tag), None
    if verify:
        result, verification = _verified_minimum(counted, result, settings, kind, checks,
                                                 delta_A=delta_A, floor_meV=floor_meV,
                                                 label=tag)
    report.add(transition_guards.search_converged(
        "mode-following relaxation", result.converged, result.fmax,
        settings.fmax, result.force_calls, result.reason, tag))
    report.extend(checks.verdicts)
    start_energy = result.cycles[0]["energy_eV"] if result.cycles else None
    structure = objective.structure(result.x, info=dict(energy_eV=result.energy_eV))
    artifact = artifact_record(
        "mode_following_relaxation", tag, objective, kind,
        dict(settings=asdict(settings), verify=verify, delta_A=delta_A,
             floor_meV=floor_meV, seed=seed), report,
        energy_eV=result.energy_eV, fmax=result.fmax,
        first_stationary_energy_eV=start_energy,
        lowest_curvature_eV_A2=result.lowest_curvature_eV_A2,
        escaped_saddles=result.escaped_saddles, cycles=result.cycles,
        converged=result.converged, reason=result.reason,
        force_calls=result.force_calls, settings=asdict(settings),
        verification=verification)
    artifact = write_artifact(artifact, workdir, tag, {"minimum": structure})
    artifact["atoms"] = structure
    return artifact
