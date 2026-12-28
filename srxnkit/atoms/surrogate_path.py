"""The transition state between two ASE structures with few calls of a costly calculator:
a Gaussian process learns its energies and forces, alone or as the difference to a cheap
calculator, and proposes what to compute next (:mod:`srxnkit.surrogate`)."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from ..paths.neb import NEBSettings, interpolate
from ..surrogate.coordinates import CartesianCoordinates, InverseDistances
from ..surrogate.derivative_gp import RegressionSettings
from ..surrogate.two_stage_search import (
    SurrogateSearchSettings,
    surrogate_saddle_search,
)
from ..validation import transition_checks as transition_guards
from ..validation.modes import displacement_plan, modes_from_hessian
from ..validation.verdicts import GuardReport
from .artifact_types import PathArtifact
from .artifacts import artifact_record, search_setup, write_artifact
from .band_start import starting_images
from .endpoints import aligned_endpoints, prepared_final
from .objective import AtomsObjective
from .saddle_search import barriers, saddle_record

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..surrogate.coordinates import CoordinateMap
    from ..surrogate.two_stage_search import SurrogateSearchResult

__all__ = ["COORDINATES", "surrogate_coordinates", "surrogate_transition_state"]

#: what the surrogate may measure structures by
COORDINATES = ("cartesian", "inverse_distances")


def surrogate_coordinates(objective: AtomsObjective, images: Sequence[np.ndarray],
                          kind: str, cutoff_A: float | None = None) -> CoordinateMap:
    """The features ``kind`` (:data:`COORDINATES`) for the active atoms of ``objective``.

    Args:
        objective: the structure; its held atoms are partners of the inverse distances.
        images: flat active coordinates, A, along the path expected.
        kind: ``"cartesian"`` or ``"inverse_distances"``.
        cutoff_A: where a pair stops to count; without one 6 A in a cell, none outside.
    """
    if kind not in COORDINATES:
        raise ValueError(f"coordinates must be one of {COORDINATES}")
    if kind == "cartesian":
        return CartesianCoordinates()
    periodic = bool(np.any(objective.atoms.pbc))
    return InverseDistances(
        np.array([objective.positions(x) for x in images]), objective.active,
        cell=np.asarray(objective.atoms.cell.array, float) if periodic else None,
        pbc=objective.atoms.pbc, cutoff_A=6.0 if periodic and cutoff_A is None else cutoff_A)


def _order_verdicts(report: GuardReport, found: SurrogateSearchResult,
                    objective: AtomsObjective, tag: str) -> dict | None:
    """The oracle's Hessian as vibrations: their verdicts, and the record."""
    if found.hessian_eV_A2 is None:
        return None
    masses = objective.atoms.get_masses()[objective.active]
    energies = np.sort(modes_from_hessian(found.hessian_eV_A2, masses,
                                          displacement_plan(len(masses))).energies("meV"))
    rigid = energies.size - found.curvatures_eV_A2.size
    imaginary = [-float(e) for e in energies if e < 0.0]
    verdict = transition_guards.stationary_order(imaginary, 1, tag)
    report.add(verdict)
    report.add(transition_guards.no_flat_direction(energies, rigid, tag))
    return dict(order=int(verdict.value), expected_order=1, imaginary_meV=imaginary,
                mode_energies_meV=energies.tolist(), expected_zero_modes=rigid,
                force_calls=found.verification_calls)


def surrogate_transition_state(
        initial: Atoms, final: Atoms, calculator: Calculator | None = None, *,
        prior_calculator: Calculator | None = None, coordinates: str = "cartesian",
        cutoff_A: float | None = None, active: Iterable[int] | None = None,
        rigid: str = "auto", settings: SurrogateSearchSettings = SurrogateSearchSettings(),
        band: NEBSettings = NEBSettings(), regression: RegressionSettings = RegressionSettings(),
        interpolation: str = "idpp", images: Sequence[Atoms] | None = None,
        relabel: str | bool | Sequence = "auto", descend: bool = True,
        identity: str = "positions", workdir: str | Path | None = None,
        tag: str = "surrogate_path") -> PathArtifact:
    """The saddle between two minima with few calls of ``calculator``.

    Physics:
        A Gaussian process stands in for the potential near the structures computed so
        far (:func:`~srxnkit.surrogate.surrogate_saddle_search`).  What is reported is
        ``calculator``'s: its energy, its force below ``settings.fmax`` and its Hessian,
        two calls for each coordinate that moves, with one imaginary mode.

    Args:
        initial: one minimum of ``calculator``, eV and A; atoms held by ``FixAtoms`` stay.
        final: the other; unwrapped and renumbered as for a band.
        calculator: the costly one; that of ``initial`` by default.
        prior_calculator: a cheap one; the difference to it is learned.
        coordinates: ``"cartesian"`` or ``"inverse_distances"``.
        cutoff_A: of the inverse distances.
        active: indices of the atoms that move, in place of the constraint.
        rigid: rigid motion that costs nothing, as for a band.
        settings: of the search.
        band: number of images and springs of the band on the surrogate.
        regression: what the surrogate assumes.
        interpolation: ``"idpp"``, ``"fragments"`` or ``"linear"``, the first images.
        images: first images, the ends included, in place of these.
        relabel: whether like atoms of ``final`` are renumbered, as for a band.
        descend: relax from both sides of the saddle and compare with the two minima;
            this takes tens to hundreds of calls, more than the search.
        identity: what makes two minima one, as for a band.
        workdir: where to write the artifact.
        tag: its name.

    Returns:
        The artifact of :func:`~srxnkit.atoms.minimum_energy_path`; its ``band`` holds
        what the search did, and its images carry the energies of the surrogate.
    """
    if interpolation not in ("idpp", "fragments", "linear"):
        raise ValueError("interpolation must be idpp, fragments or linear: a string "
                         "computes the energies this search saves")
    objective, kind, counted = search_setup(initial, calculator, active, rigid)
    final, movable, relabel_record = prepared_final(
        initial, final, objective.active, kind,
        False if images is not None and relabel == "auto" else relabel)
    final, x_initial, x_final = aligned_endpoints(objective, kind, initial, final)
    start, _, start_record = starting_images(
        objective, counted, kind, initial, final, x_initial, x_final, band,
        interpolation=interpolation, images=images, movable=movable, tag=tag)
    start = interpolate(x_initial, x_final, band.n_images) if start is None else start
    prior = None if prior_calculator is None else AtomsObjective(
        initial, prior_calculator, objective.active)
    report = GuardReport(f"{tag} surrogate search")
    if start_record is not None:
        report.add(start_record["verdict"])
    found = surrogate_saddle_search(
        counted, x_initial, x_final, settings, band=band, images=start, prior=prior,
        coordinates=surrogate_coordinates(objective, start, coordinates, cutoff_A),
        regression=regression)
    saddle = found.saddle
    verification = _order_verdicts(report, found, objective, tag)
    record, _, descent, frames = saddle_record(
        objective, saddle, kind, report, verify=False, descend=descend,
        endpoints={"initial": initial, "final": final}, delta_A=settings.delta_A,
        floor_meV=transition_guards.IMAGINARY_FLOOR_MEV, tag=tag,
        settings_fmax=settings.fmax, identity=identity)
    first, last = (float(found.band.energies_eV[k]) for k in (0, -1))
    ends = {"initial": first, "final": last}
    surface = found.surface
    artifact = artifact_record(
        "transition_state", tag, objective, kind,
        dict(settings=asdict(settings), band=asdict(band), regression=asdict(regression),
             coordinates=coordinates, cutoff_A=cutoff_A, interpolation=interpolation,
             descend=descend, identity=identity), report,
        method=saddle.method, settings=asdict(settings), saddle=record,
        endpoint_energies_eV=ends, **barriers(saddle.energy_eV, ends),
        verification=verification, descent=descent,
        band=dict(coordinates=coordinates, search_calls=found.search_calls,
                  verification_calls=found.verification_calls,
                  prior_calls=found.prior_calls, capped=found.capped,
                  relabel=relabel_record, energies_eV=found.band.energies_eV.tolist(),
                  length=surface.length, amplitude_eV=surface.amplitude_eV,
                  structures=len(surface.observations), rounds=found.rounds))
    frames["path"] = [objective.structure(x, info=dict(energy_eV=float(e), image=i))
                      for i, (x, e) in enumerate(zip(found.band.images,
                                                     found.band.energies_eV))]
    frames["start"] = [objective.structure(x, info=dict(image=i))
                       for i, x in enumerate(start)]
    artifact = write_artifact(artifact, workdir, tag, frames)
    artifact.update(atoms=frames["saddle"], images=frames["path"],
                    start_images=frames["start"], resolved_images=None)
    return artifact
