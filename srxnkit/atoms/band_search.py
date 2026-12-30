"""The steps of a band search: the band relaxed, its top resolved where a bond
jumps, and the saddle at a maximum refined."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import molecule_bonds
from ..paths import (
    NEBSettings,
    band_maxima,
    energy_profile,
    nudged_elastic_band,
    spline_maximum,
)
from ..paths.saddle_from_band import resolve_band, restarted_search
from ..saddles.results import SaddleResult
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import GuardReport, Severity, Verdict
from .objective import largest_displacement
from .path_settings import MAX_BANDS, REFINE_STARTS
from .saddle_search import run_saddle_search

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from ase import Atoms
    from numpy.typing import ArrayLike

    from ..saddles.objective import CountedObjective
    from ..saddles.results import NEBResult
    from .objective import AtomsObjective

__all__ = ["refine_band_maximum", "relaxed_band", "resolved_top"]

#: how often a refinement that ran out of steps starts again
MAX_RESTARTS = 2


def relaxed_band(objective: AtomsObjective, counted: CountedObjective, kind: str,
                 x_initial: np.ndarray, x_final: np.ndarray,
                 start: Sequence[ArrayLike] | None, settings: NEBSettings,
                 report: GuardReport, *, tag: str, interpolation: str = "idpp",
                 string_record: dict | None = None,
                 start_record: dict | None = None) -> tuple:
    """The climbing-image band, its three verdicts added to ``report``.

    Returns the :class:`~srxnkit.saddles.results.NEBResult`, the band's
    record for the artifact (with ``maxima``: every interior maximum, highest
    first -- one per elementary step when the band crosses intermediates),
    and one structure per image.
    """
    band = nudged_elastic_band(counted, x_initial, x_final, settings,
                               images=start, rigid=kind)
    profile = energy_profile(band)
    if start_record is not None:
        report.add(start_record["verdict"])
        start_record = {k: v for k, v in start_record.items() if k != "verdict"}
    energies = band.energies_eV.tolist()
    report.add(transition_guards.search_converged(
        "climbing-image NEB" if settings.climb else "NEB", band.converged,
        band.history[-1]["fmax"], settings.fmax, band.force_calls,
        "" if band.converged else "step limit", tag))
    report.add(transition_guards.band_has_interior_maximum(energies, tag))
    report.add(transition_guards.band_intermediate_minima(energies, label=tag))
    if band.climb_stopped is not None:
        report.add(Verdict(
            "transition.climbing_image_stopped", Severity.WARN,
            "the climbing image stays on the band",
            settings.climb_stretch_limit,
            f"band no longer than {settings.climb_stretch_limit} x its length "
            "when climbing began", f"{tag}: {band.climb_stopped}",
            interpretation="A climbing image moves along the band and changes "
                           "its length little. A band that stretched while one "
                           "image climbed was being pulled up a wall: the saddle "
                           "is narrower than the image spacing and the highest "
                           "image was on its flank. The band was put back as it "
                           "was when climbing began and relaxed without a "
                           "climbing image; its maximum is refined from the "
                           "energy spline between the images. More images "
                           "resolve the saddle on the band itself.",
            blind_to="a climb that stays within the limit and still ends on a "
                     "different saddle: the refinement and the descent judge that"))
    peak = band.climbing_index if band.climbing_index is not None else band.peak_index
    frames = [objective.structure(x, info=dict(energy_eV=e, image=i))
              for i, (x, e) in enumerate(zip(band.images, energies))]
    record = dict(n_images=settings.n_images, interpolation=interpolation,
                  climbing_index=band.climbing_index, peak_index=int(peak),
                  maxima=band_maxima(energies),
                  converged=band.converged, steps=band.steps,
                  force_calls=band.force_calls, spring_eV_A2=band.spring_eV_A2,
                  forward_barrier_eV=band.forward_barrier_eV,
                  reverse_barrier_eV=band.reverse_barrier_eV,
                  reaction_energy_eV=band.reaction_energy_eV,
                  climb_stopped=band.climb_stopped,
                  history=band.history, string=string_record,
                  start=start_record, **profile)
    return band, record, frames


def resolved_top(objective: AtomsObjective, counted: CountedObjective, kind: str,
                 initial: Atoms, final: Atoms, band: NEBResult, index: int,
                 settings: NEBSettings, report: GuardReport, *,
                 max_bands: int = MAX_BANDS, tag: str = "path") -> tuple:
    """``(band, index, record, frames)``: the band and image to refine the
    saddle from, once the bonds the step changes are resolved.

    A light atom changes partners within a small part of a long path. When it
    does so between two images beside the top of ``band``, further bands run
    between those images (:func:`~srxnkit.paths.saddle_from_band.resolve_band`),
    ``max_bands`` in all, and the last one's top is returned. Otherwise, or
    when the last has no top, ``band`` and ``index`` come back as given.
    ``initial`` and ``final`` are the band's ends as structures. ``record``
    says what was run; it and ``frames``, the last band's images, are ``None``
    when nothing was.
    """
    pairs = sorted(molecule_bonds(initial) ^ molecule_bonds(final))
    if max_bands < 2 or not pairs:
        return band, index, None, None
    runs = [band]

    def full(result):
        return [objective.positions(x) for x in result.images], result.energies_eV

    def run_band(a, b):
        ends = [np.asarray(p, float)[objective.active].ravel() for p in (a, b)]
        # both are images of the band before, evaluated there
        known = [next(((e, f) for x, e, f in zip(before.images, before.energies_eV,
                                                 before.forces) if np.array_equal(x, end)),
                      None) for before in runs[-1:] for end in ends]
        runs.append(nudged_elastic_band(counted, *ends, settings, rigid=kind,
                                        ends=None if None in known else known))
        return full(runs[-1])

    cell = np.asarray(objective.atoms.cell.array, float)
    pbc = np.asarray(objective.atoms.pbc, bool)
    images, energies = full(band)
    fine = resolve_band(run_band, images[0], images[-1], pairs, first=(images, energies),
                        cell=cell if pbc.any() else None, pbc=pbc, max_bands=max_bands)
    if len(runs) == 1:
        return band, index, None, None
    last = runs[-1]
    found = fine.peak is not None
    top = float(max(r.energies_eV.max() for r in runs))
    report.add(transition_guards.band_resolves_bonds(
        fine.resolved and found, len(runs), fine.jumps,
        top - float(band.energies_eV.max()), tag))
    record = dict(
        bonds=[[int(i), int(j)] for i, j in pairs], resolved=bool(fine.resolved),
        jumps=[int(i) for i in fine.jumps], peak_index=fine.peak, used=found,
        top_eV=top, forward_barrier_eV=top - float(band.energies_eV[0]),
        intervals=[[int(i) for i in pair] for pair in fine.intervals],
        bands=[dict(energies_eV=r.energies_eV.tolist(), converged=r.converged,
                    steps=r.steps, force_calls=r.force_calls) for r in runs[1:]])
    frames = [objective.structure(x, info=dict(energy_eV=float(e), image=i))
              for i, (x, e) in enumerate(zip(last.images, last.energies_eV))]
    return (last, fine.peak, record, frames) if found else (band, index, record, frames)


def restarted_saddle_search(method: str, counted: CountedObjective, x0: np.ndarray,
                            tangent: np.ndarray | None, settings: Any, kind: str, seed: int,
                            initial_hessian: np.ndarray | None = None,
                            known: Sequence[tuple] = ()) -> SaddleResult:
    """:func:`~.saddle_search.run_saddle_search`, started again from where it
    stopped when it ran out of steps: with a fresh Hessian and trust radius, or a
    fresh dimer.  ``initial_hessian`` is for the first start only; ``known`` as there."""
    runs = []

    def search(x, mode):
        runs.append(run_saddle_search(method, counted, x, mode, settings, kind, seed,
                                      None if runs else initial_hessian, known))
        return runs[-1]

    restarted_search(search, x0, tangent, max_restarts=MAX_RESTARTS,
                     worth_restarting=lambda r: r.reason == "step limit")
    if len(runs) == 1:
        return runs[0]
    best = runs[-1] if runs[-1].converged else min(runs, key=lambda r: r.fmax)
    again = f"started again {len(runs) - 1} times"
    return replace(
        best, steps=sum(r.steps for r in runs),
        force_calls=sum(r.force_calls for r in runs),
        history=[h for r in runs for h in r.history],
        start_energy_eV=runs[0].start_energy_eV,
        reason=f"{best.reason}; {again}" if best.reason else again)


def refine_band_maximum(refine: str, counted: CountedObjective, kind: str,
                        band: NEBResult, index: int, refine_settings: Any,
                        report: GuardReport, *, tag: str, seed: int = 0,
                        start: str = "spline") -> SaddleResult:
    """The saddle near image ``index`` of ``band``, by ``"dimer"``,
    ``"eigenvector"`` or ``"surrogate"`` following, the last taught by its images; the verdict on how far it moved from where
    it started is added to ``report``.

    ``start="spline"`` starts at the maximum of the band's energy spline
    beside the image (:func:`~srxnkit.paths.spline_maximum`), along
    the segment it lies on: a saddle narrower than the image spacing is
    between two images, and the highest one is on its flank. A converged
    climbing image is on its saddle, and is started from as it is.
    ``start="image"`` starts at the image, along its tangent.  A search that
    runs out of steps starts again from where it stopped, ``MAX_RESTARTS``
    times at most.
    """
    if start not in REFINE_STARTS:
        raise ValueError(f"start must be one of {REFINE_STARTS}")
    x0, tangent = band.images[index], band.tangents[index]
    energy0 = float(band.energies_eV[index])
    on_saddle = band.converged and band.climbing_index == index
    if start == "spline" and not on_saddle:
        top = spline_maximum(band, index)
        x0, tangent, energy0 = top["x"], top["tangent"], top["energy_eV"]
    saddle = restarted_saddle_search(
        refine, counted, x0, tangent, refine_settings, kind, seed,
        known=list(zip(band.images, band.energies_eV, band.forces)))
    moved = largest_displacement(x0, saddle.x)
    report.add(transition_guards.refinement_stayed_on_band(
        moved, saddle.energy_eV - energy0, label=tag))
    return saddle
