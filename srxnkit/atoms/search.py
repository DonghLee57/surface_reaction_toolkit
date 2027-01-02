"""Minima, saddles and paths of any ASE structure, with their evidence.

Three entry points, one per question:

* :func:`relax_to_minimum` -- relax, and keep relaxing along any negative
  curvature until the structure is a true minimum (eigenmode-following
  relaxation);
* :func:`find_saddle` -- a first-order saddle from a starting point, by the
  dimer method, ARTn, or Hessian eigenvector following;
* :func:`minimum_energy_path` -- a nudged elastic band with a climbing image
  between two minima, optionally refined to a tight saddle.

Every saddle is then checked twice by evidence the search did not produce: a
finite-difference vibrational analysis counts its imaginary modes, and a
descent along its unstable mode names the minima it joins.  The result is an
artifact like every other in the library: JSON with the guard report, plus the
structures as extended XYZ.  Nothing is dropped when a check fails; the
artifact says ``trusted: false`` and why.

The three meet here; the band search is assembled from :mod:`.endpoints`
(numbered alike and unwrapped), :mod:`.band_start` (the first images),
:mod:`.band_search` (the band, its top and the refinement) and
:mod:`.saddle_search`, its settings are in :mod:`.path_settings`.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from ..paths.neb import NEBSettings
from ..paths.strings import StringSettings
from ..saddles.results import SaddleResult
from ..validation.transition_checks import IMAGINARY_FLOOR_MEV, saddle_above_ends
from ..validation.verdicts import GuardReport
from .artifact_types import PathArtifact
from .artifacts import SADDLE_SETTINGS, artifact_record, search_setup, write_artifact
from .band_search import (
    MAX_RESTARTS,
    refine_band_maximum,
    relaxed_band,
    resolved_top,
)
from .band_start import band_start_images, idpp_images, starting_images
from .endpoints import aligned_endpoints, prepared_final
from .path_settings import (
    INTERPOLATIONS,
    MAX_BANDS,
    REFINE_STARTS,
    MinimumPathSettings,
    settings_from,
)
from .relaxation import relax_to_minimum
from .saddle_search import (
    SADDLE_METHODS,
    SOFT_FMAX,
    SOFT_PUSH_A,
    barriers,
    find_saddle,
    first_order_saddle,
    saddle_record,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path
    from typing import Any

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles import FollowingSettings

__all__ = [
    "INTERPOLATIONS",
    "MAX_BANDS",
    "MAX_RESTARTS",
    "REFINE_STARTS",
    "SADDLE_METHODS",
    "SOFT_FMAX",
    "SOFT_PUSH_A",
    "aligned_endpoints",
    "band_start_images",
    "find_saddle",
    "first_order_saddle",
    "idpp_images",
    "minimum_energy_path",
    "prepared_final",
    "refine_band_maximum",
    "relax_to_minimum",
    "relaxed_band",
    "resolved_top",
    "starting_images",
]


def _saddle_at_top(counted, kind: str, top, peak: int, options: MinimumPathSettings,
                   refine_settings, report: GuardReport, tag: str) -> SaddleResult:
    """The saddle at image ``peak`` of the band ``top``: refined from there, or
    the climbing image as it is.  Where an end is the highest there is none to look for,
    and the end is returned as a search that did not converge."""
    inside = 0 < peak < len(top.images) - 1
    if options.refine is not None and inside:
        return refine_band_maximum(options.refine, counted, kind, top, peak,
                                   refine_settings, report, tag=tag,
                                   start=options.refine_start)
    return SaddleResult(
        method="climbing_image", x=top.images[peak],
        energy_eV=float(top.energies_eV[peak]), forces=top.forces[peak],
        curvature_eV_A2=float("nan"), mode=top.tangents[peak],
        converged=inside and top.converged and top.climbing_index is not None,
        steps=top.steps, force_calls=0,
        reason="the band is highest at an end" if not inside else
        "" if top.converged else "band not converged")


def _path_arguments(options: MinimumPathSettings, string_record, refine_settings) -> dict:
    """What the artifact records of the settings."""
    return dict(
        settings=asdict(options.settings), interpolation=options.interpolation,
        string_settings=None if string_record is None else string_record["settings"],
        refine=options.refine, refine_start=options.refine_start,
        max_bands=options.max_bands, true_saddle=options.true_saddle,
        refine_settings=None if options.refine is None else asdict(refine_settings),
        verify=options.verify, descend=options.descend, identity=options.identity,
        delta_A=options.delta_A, floor_meV=options.floor_meV,
        descent_settings=None if options.descent_settings is None else
        asdict(options.descent_settings))


def minimum_energy_path(initial: Atoms, final: Atoms,
                        calculator: Calculator | None = None, *,
                        active: Iterable[int] | None = None, rigid: str = "auto",
                        settings: NEBSettings = NEBSettings(),
                        interpolation: str = "idpp",
                        images: Sequence[Atoms] | None = None,
                        relabel: str | bool | Sequence = "auto",
                        string_settings: StringSettings | None = None,
                        refine: str | None = "dimer", refine_settings: Any = None,
                        refine_start: str = "spline", max_bands: int = MAX_BANDS,
                        verify: bool = True, descend: bool = True,
                        identity: str = "positions", true_saddle: bool = True,
                        delta_A: float = 0.01, floor_meV: float = IMAGINARY_FLOOR_MEV,
                        descent_settings: FollowingSettings | None = None,
                        workdir: str | Path | None = None, tag: str = "path",
                        options: MinimumPathSettings | None = None) -> PathArtifact:
    """A climbing-image band between two minima, and the saddle at its top.

    This is the transition-state search to call: it works the same for an
    atom hopping on a surface, a molecule reacting in the gas phase and a
    precursor turning on its site.
    :func:`srxnkit.paths.nudged_elastic_band` underneath it is only
    the band relaxation.

    ``final`` is unwrapped across periodic boundaries onto ``initial`` (and,
    for a free molecule, rotated onto it) before anything is interpolated.
    ``images`` replaces the interpolation.  The settings, from ``settings`` to
    ``descent_settings``, are those of :class:`~.path_settings.MinimumPathSettings`,
    which says what each does; ``options`` gives them as one such record.

    A band with several maxima crosses intermediates: only the highest is
    refined here, and :func:`~srxnkit.atoms.connect.connected_path`
    joins the endpoints through all of them.

    The artifact carries the saddle under ``"atoms"``, the converged band
    under ``"images"`` (``energy_eV`` in each image's info) and the band it
    started from under ``"start_images"`` -- the relabeled ``final`` is its
    last image -- or ``None`` when the band interpolated linearly itself.
    When a bond jumped and finer bands ran, the band record says so under
    ``resolution`` (``None`` otherwise), and the last of them is under
    ``"resolved_images"``.  With ``workdir`` each is also written as extended XYZ.
    """
    opt = settings_from(MinimumPathSettings, options, dict(
        settings=settings, interpolation=interpolation, relabel=relabel,
        string_settings=string_settings, refine=refine, refine_settings=refine_settings,
        refine_start=refine_start, max_bands=max_bands, verify=verify, descend=descend,
        identity=identity, true_saddle=true_saddle, delta_A=delta_A, floor_meV=floor_meV,
        descent_settings=descent_settings))
    objective, kind, counted = search_setup(initial, calculator, active, rigid)
    auto = isinstance(opt.relabel, str) and opt.relabel == "auto"
    final, movable, relabel_record = prepared_final(
        initial, final, objective.active, kind,
        False if images is not None and auto else opt.relabel)
    final_aligned, x_initial, x_final = aligned_endpoints(objective, kind, initial, final)
    start, string_record, start_record = starting_images(
        objective, counted, kind, initial, final_aligned, x_initial, x_final,
        opt.settings, interpolation=opt.interpolation, images=images,
        string_settings=opt.string_settings, movable=movable, tag=tag)
    start_frames = None if start is None else [
        objective.structure(x, info=dict(image=i)) for i, x in enumerate(start)]
    for frame in start_frames or []:       # not evaluated: no inherited energy
        frame.info.pop("energy_eV", None)
    report = GuardReport(f"{tag} minimum energy path")
    band, band_record, path_frames = relaxed_band(
        objective, counted, kind, x_initial, x_final, start, opt.settings, report,
        tag=tag, interpolation="given" if images is not None else opt.interpolation,
        string_record=string_record, start_record=start_record)
    band_record["relabel"] = relabel_record
    top, peak, band_record["resolution"], resolved_frames = resolved_top(
        objective, counted, kind, initial, final_aligned, band,
        band_record["peak_index"], opt.settings, report, max_bands=opt.max_bands, tag=tag)
    fine = opt.settings if opt.refine is None else (
        opt.refine_settings or SADDLE_SETTINGS[opt.refine]())
    saddle = _saddle_at_top(counted, kind, top, peak, opt, fine, report, tag)
    energies = band.energies_eV.tolist()
    endpoint_energies = {"initial": energies[0], "final": energies[-1]}
    record, verification, descent, frames = saddle_record(
        objective, saddle, kind, report, verify=opt.verify, descend=opt.descend,
        endpoints={"initial": initial, "final": final_aligned}, delta_A=opt.delta_A,
        floor_meV=opt.floor_meV, tag=tag, settings_fmax=fine.fmax,
        identity=opt.identity, true_saddle=opt.true_saddle,
        endpoint_energies=endpoint_energies, descent_settings=opt.descent_settings)
    report.add(saddle_above_ends(
        {k: saddle.energy_eV - e for k, e in endpoint_energies.items()}, tag))
    artifact = artifact_record(
        "transition_state", tag, objective, kind,
        _path_arguments(opt, string_record, fine), report,
        method=f"neb+{opt.refine}" if opt.refine else "climbing_image_neb",
        settings=asdict(opt.settings), saddle=record,
        endpoint_energies_eV=endpoint_energies,
        **barriers(saddle.energy_eV, endpoint_energies),
        verification=verification, descent=descent, band=band_record)
    frames["path"] = path_frames
    if start_frames is not None:
        frames["start"] = start_frames
    if resolved_frames is not None:
        frames["resolved"] = resolved_frames
    artifact = write_artifact(artifact, workdir, tag, frames)
    artifact.update(atoms=frames["saddle"], images=path_frames, start_images=start_frames,
                    resolved_images=resolved_frames)
    return artifact
