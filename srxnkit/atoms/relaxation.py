"""A structure relaxed to a true minimum, with its evidence."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from ..saddles import FollowingSettings, relax_with_mode_following
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import GuardReport
from .artifact_types import MinimumArtifact
from .artifacts import artifact_record, search_setup, verified_order, write_artifact

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["relax_to_minimum"]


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
    vibrational analysis, whose imaginary-mode count must be zero.
    """
    objective, kind, counted = search_setup(atoms, calculator, active, rigid)
    result = relax_with_mode_following(counted, objective.x0(), settings,
                                       rigid=kind, seed=seed)
    report = GuardReport(f"{tag} mode-following relaxation")
    report.add(transition_guards.search_converged(
        "mode-following relaxation", result.converged, result.fmax,
        settings.fmax, result.force_calls, result.reason, tag))
    verification = None
    if verify:
        verification = verified_order(objective, result.x, expected_order=0,
                                     rigid=kind, delta_A=delta_A,
                                     floor_meV=floor_meV, label=tag,
                                     report=report)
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
