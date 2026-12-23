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
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..evidence import provenance
from ..evidence import transitions as transition_guards
from ..evidence.files import file_stem, write_json_preserving
from ..evidence.provenance import calculator_record, runtime_metadata
from ..evidence.verdicts import GuardReport, Severity, Verdict
from ..graphs.bonds import molecule_bonds
from ..numerics import kabsch_align
from ..paths import (
    NEBSettings,
    band_maxima,
    energy_profile,
    nudged_elastic_band,
    spline_maximum,
)
from ..paths.saddle_from_band import resolve_band, restarted_search
from ..paths.strings import StringSettings, string_path
from ..saddles import (
    ARTnSettings,
    DimerSettings,
    EigenvectorFollowingSettings,
    FollowingSettings,
    artn_search,
    dimer_search,
    eigenvector_following,
    leave_extra_negative_modes,
    relax_with_mode_following,
)
from ..saddles.objective import CountedObjective, RigidProjector
from ..saddles.results import SaddleResult
from .band_start import fragment_images, start_geometry
from .endpoints import match_endpoint, molecule_atoms
from .objective import AtomsObjective, largest_displacement, rigid_kind, unwrap_to
from .verify import classify_stationary_point, descend_and_match

__all__ = [
    "SADDLE_METHODS",
    "SCHEMA_VERSION",
    "band_start_images",
    "find_saddle",
    "idpp_images",
    "minimum_energy_path",
    "relax_to_minimum",
]

SCHEMA_VERSION = 1
SADDLE_METHODS = ("dimer", "artn", "eigenvector")
#: how a band's first images are made (see :func:`minimum_energy_path`)
INTERPOLATIONS = ("idpp", "linear", "fsm", "gsm", "fragments")
#: where the refinement of a band maximum starts: the image, or the maximum
#: of the band's energy spline beside it
REFINE_STARTS = ("spline", "image")
#: bands run for one step at most, the first included, when a bond jumps
#: between two images beside the top
MAX_BANDS = 5
#: how often a refinement that ran out of steps starts again
MAX_RESTARTS = 2
_SETTINGS = {"dimer": DimerSettings, "artn": ARTnSettings,
             "eigenvector": EigenvectorFollowingSettings}


def _setup(atoms, calculator, active, rigid):
    objective = AtomsObjective(atoms, calculator, active)
    kind = rigid_kind(objective.atoms, objective.active, rigid)
    return objective, kind, CountedObjective(objective, RigidProjector(kind))


def _artifact(kind: str, tag: str, objective, rigid: str, args: dict,
              report: GuardReport, **fields) -> dict:
    return dict(kind=kind, schema_version=SCHEMA_VERSION, tag=tag,
                natoms=objective.natoms, active=objective.active.tolist(),
                n_active=int(objective.active.size), rigid=rigid,
                species=objective.atoms.get_chemical_symbols(),
                pbc=[bool(p) for p in objective.atoms.pbc], **fields,
                provenance=provenance.record(
                    args, runtime=runtime_metadata(),
                    extra=calculator_record(objective.atoms.calc)),
                guards=report.to_dict(), trusted=report.trusted)


def _write(artifact: dict, workdir, tag: str, frames: dict) -> dict:
    """JSON beside one extended-XYZ file per named structure (or list of them)."""
    if workdir is None:
        return artifact
    from ase.io import write as ase_write
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, structure in frames.items():
        path = root / f"{file_stem(f'{tag}_{name}')}.extxyz"
        ase_write(path, structure, format="extxyz")
        files[name] = path.name
    artifact["structures"] = files
    out = root / f"{tag}_{artifact['kind']}.json"
    artifact["path"] = str(out)
    write_json_preserving(out, artifact)
    return artifact


def _verification(objective, x, *, expected_order, rigid, delta_A, floor_meV,
                  label, report):
    found = classify_stationary_point(objective, x, expected_order=expected_order,
                                      rigid=rigid, delta_A=delta_A,
                                      floor_meV=floor_meV, label=label)
    report.extend(found.pop("report").verdicts)
    found.pop("modes")
    return found


# ---------------------------------------------------------------------------
# minima


def relax_to_minimum(atoms, calculator=None, *, active=None, rigid: str = "auto",
                     settings: FollowingSettings = FollowingSettings(),
                     verify: bool = True, delta_A: float = 0.01,
                     floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                     workdir=None, tag: str = "minimum", seed: int = 0) -> dict:
    """Relax ``atoms`` to a true minimum by eigenmode-following relaxation.

    Returns the artifact, with the relaxed structure under ``"atoms"`` (an
    ASE copy; the input is not moved).  ``verify`` adds the independent
    vibrational analysis, whose imaginary-mode count must be zero.
    """
    objective, kind, counted = _setup(atoms, calculator, active, rigid)
    result = relax_with_mode_following(counted, objective.x0(), settings,
                                       rigid=kind, seed=seed)
    report = GuardReport(f"{tag} mode-following relaxation")
    report.add(transition_guards.search_converged(
        "mode-following relaxation", result.converged, result.fmax,
        settings.fmax, result.force_calls, result.reason, tag))
    verification = None
    if verify:
        verification = _verification(objective, result.x, expected_order=0,
                                     rigid=kind, delta_A=delta_A,
                                     floor_meV=floor_meV, label=tag,
                                     report=report)
    start_energy = result.cycles[0]["energy_eV"] if result.cycles else None
    structure = objective.structure(result.x, info=dict(energy_eV=result.energy_eV))
    artifact = _artifact(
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
    artifact = _write(artifact, workdir, tag, {"minimum": structure})
    artifact["atoms"] = structure
    return artifact


# ---------------------------------------------------------------------------
# saddles


def _run_saddle(method, counted, x0, direction, settings, kind, seed):
    if method == "dimer":
        return dimer_search(counted, x0, direction, settings, rigid=kind, seed=seed)
    if method == "artn":
        return artn_search(counted, x0, direction, settings, rigid=kind, seed=seed)
    return eigenvector_following(counted, x0, order=1, mode_hint=direction,
                                 rigid=kind, **asdict(settings))


def _direction_vector(objective, direction):
    """A per-atom ``(natoms, 3)`` direction cut down to the active atoms."""
    if direction is None:
        return None
    d = np.asarray(direction, float)
    if d.ndim == 2 and d.shape[0] == objective.natoms:
        d = d[objective.active]
    return d.ravel()


def _local_push(objective, atoms_to_push, seed):
    """A seeded random ``(natoms, 3)`` push on ``atoms_to_push`` only."""
    chosen = np.asarray(atoms_to_push, int)
    if chosen.size == 0 or not np.isin(chosen, objective.active).all():
        raise ValueError("push_atoms must be active (not frozen) atoms")
    push = np.zeros((objective.natoms, 3))
    push[chosen] = np.random.default_rng(seed).normal(size=(chosen.size, 3))
    return push


#: the push along a soft extra mode, and the force the search from it meets
SOFT_PUSH_A = 0.1
SOFT_FMAX = 0.002


def _classified(objective, x, *, kind, delta_A, floor_meV, label):
    report = GuardReport(f"{label} stationary point")
    found = classify_stationary_point(objective, x, expected_order=1, rigid=kind,
                                      delta_A=delta_A, floor_meV=floor_meV, label=label)
    report.extend(found.pop("report").verdicts)
    return found, report


def first_order_saddle(objective, saddle, kind, *, delta_A, floor_meV, label,
                       settings_fmax):
    """``saddle`` verified, and moved off a soft extra imaginary mode.

    Returns ``(saddle, verification, report)``. When the vibrational
    analysis counts more than one imaginary mode, the softest extra one --
    in Cartesian displacements, as the analysis found it -- is pushed along
    by ``SOFT_PUSH_A`` both ways, and eigenvector following
    (:func:`~srxnkit.saddles.leave_extra_negative_modes`) converges
    each to ``SOFT_FMAX``. The analysis is repeated at each; the one with the
    fewest imaginary modes, then the lowest energy, replaces ``saddle`` if it
    has fewer than it and is no higher. Either way the report says what was
    tried.
    """
    found, report = _classified(objective, saddle.x, kind=kind, delta_A=delta_A,
                                floor_meV=floor_meV, label=label)
    modes = found.pop("modes")
    if found["order"] <= 1:
        return saddle, found, report
    energies = modes.energies("meV")
    ranked = np.argsort(energies)
    reaction, soft = (modes.cartesian()[i].ravel() for i in ranked[:2])
    counted = CountedObjective(objective, RigidProjector(kind))
    trials = []
    for sign in (1.0, -1.0):
        moved = leave_extra_negative_modes(
            counted, saddle.x, reaction, soft_direction=sign * soft,
            displacement_A=SOFT_PUSH_A, fmax=min(settings_fmax, SOFT_FMAX), rigid=kind)
        if not moved.converged or moved.energy_eV > saddle.energy_eV + 1.0e-4:
            continue
        again, second = _classified(objective, moved.x, kind=kind, delta_A=delta_A,
                                    floor_meV=floor_meV, label=label)
        again.pop("modes")
        trials.append((again["order"], moved.energy_eV, moved, again, second))
    best = min(trials, key=lambda t: t[:2]) if trials else None
    kept = best is not None and best[0] < found["order"]
    detail = (f"{label}: {found['order']} imaginary modes "
              f"({', '.join(f'{v:.2f}' for v in found['imaginary_meV'])} meV); ")
    if kept:
        detail += (f"pushed {SOFT_PUSH_A} A along the softest extra one: "
                   f"{best[0]} at {best[1] - saddle.energy_eV:+.2e} eV")
    else:
        detail += "the pushes along the softest extra one gave no saddle of lower order"
    note = Verdict(
        "transition.extra_modes_left", Severity.INFO,
        "a saddle with a soft extra imaginary mode is moved off it",
        float(kept), "1 when the search stopped on a soft extra mode", detail,
        interpretation="A methyl or ether torsion at the top of its rotation is a "
                       "second imaginary mode of a few meV beside the reaction mode: "
                       "the same transition state in an eclipsed rotamer, a fraction "
                       "of a meV higher. A search started symmetrically, or stopped "
                       "at a force the torsion never exceeds, does not leave it.",
        blind_to="an extra imaginary mode that is a second reaction: the saddle "
                 "the push finds is kept only if it is no higher and has fewer "
                 "imaginary modes")
    if not kept:
        report.add(note)
        return saddle, found, report
    _, _, moved, again, second = best
    second.add(note)
    saddle = replace(moved, method=saddle.method, steps=saddle.steps + moved.steps,
                     force_calls=saddle.force_calls + counted.calls,
                     history=saddle.history, start_energy_eV=saddle.start_energy_eV)
    return saddle, again, second


def _saddle_record(objective, saddle, kind, report, *, verify, descend,
                   endpoints, delta_A, floor_meV, tag, settings_fmax,
                   identity="positions", true_saddle=True):
    report.add(transition_guards.search_converged(
        saddle.method, saddle.converged, saddle.fmax, settings_fmax,
        saddle.force_calls, saddle.reason, tag))
    verification = descent = None
    if verify and saddle.converged:
        if true_saddle:
            saddle, verification, checked = first_order_saddle(
                objective, saddle, kind, delta_A=delta_A, floor_meV=floor_meV,
                label=tag, settings_fmax=settings_fmax)
            report.extend(checked.verdicts)
        else:
            verification = _verification(objective, saddle.x, expected_order=1,
                                         rigid=kind, delta_A=delta_A,
                                         floor_meV=floor_meV, label=tag,
                                         report=report)
    frames = {"saddle": objective.structure(
        saddle.x, info=dict(energy_eV=saddle.energy_eV,
                            curvature_eV_A2=saddle.curvature_eV_A2))}
    if descend and saddle.converged:
        got = descend_and_match(objective, saddle, rigid=kind,
                                endpoints=endpoints, identity=identity)
        report.add(got["verdict"])
        descent = got["sides"]
        for side, result in got["results"].items():
            frames[f"descent_{side}"] = objective.structure(
                result.x, info=dict(energy_eV=result.energy_eV))
    record = dict(
        method=saddle.method, energy_eV=saddle.energy_eV, fmax=saddle.fmax,
        curvature_eV_A2=saddle.curvature_eV_A2, converged=saddle.converged,
        reason=saddle.reason, steps=saddle.steps, force_calls=saddle.force_calls,
        start_energy_eV=saddle.start_energy_eV, escaped_modes=saddle.escaped_modes,
        mode=saddle.mode.reshape(-1, 3).tolist(), history=saddle.history)
    return record, verification, descent, frames


def _barriers(saddle_energy, endpoint_energies: dict) -> dict:
    return {f"{name}_barrier_eV": saddle_energy - energy
            for name, energy in endpoint_energies.items()}


def find_saddle(atoms, calculator=None, *, method: str = "dimer", direction=None,
                active=None, rigid: str = "auto", settings=None,
                initial=None, final=None, push_atoms=None,
                verify: bool = True, descend: bool = True,
                identity: str = "positions", true_saddle: bool = True,
                delta_A: float = 0.01,
                floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                workdir=None, tag: str = "saddle", seed: int = 0) -> dict:
    """A first-order saddle from ``atoms``.

    ``method``: ``"dimer"`` (any start; ``direction`` is the initial dimer
    orientation), ``"artn"`` (``atoms`` should be a minimum; ``direction`` is
    the push, random if omitted), or ``"eigenvector"`` (P-RFO with a
    finite-difference Hessian; ``direction`` picks the mode to climb).
    ``direction`` is per atom, ``(natoms, 3)``, or already cut to the active
    atoms.  Without one, ``push_atoms`` (indices into ``atoms``) restricts the
    random start to those atoms -- ARTn's local push, the usual way to choose
    *where* an event starts.  ``initial``/``final`` are minima to check the
    connection against; ``identity`` (``"positions"`` or ``"bond_graph"``) is
    how the minima the descent reaches are compared with them
    (:func:`~.verify.same_minimum`).  Each descent ends on a true minimum: a
    stationary point with a negative curvature is left along it.
    ``true_saddle``: a saddle whose vibrational analysis counts more than one
    imaginary mode is pushed off the extra ones (:func:`first_order_saddle`)
    -- a methyl torsion at the top of its rotation, beside the reaction.
    """
    if method not in SADDLE_METHODS:
        raise ValueError(f"method must be one of {list(SADDLE_METHODS)}")
    settings = settings or _SETTINGS[method]()
    objective, kind, counted = _setup(atoms, calculator, active, rigid)
    if direction is None and push_atoms is not None:
        direction = _local_push(objective, push_atoms, seed)
    saddle = _run_saddle(method, counted, objective.x0(),
                         _direction_vector(objective, direction), settings,
                         kind, seed)
    report = GuardReport(f"{tag} saddle search")
    endpoints = {name: a for name, a in (("initial", initial), ("final", final))
                 if a is not None}
    record, verification, descent, frames = _saddle_record(
        objective, saddle, kind, report, verify=verify, descend=descend,
        endpoints=endpoints or None, delta_A=delta_A, floor_meV=floor_meV,
        tag=tag, settings_fmax=settings.fmax, identity=identity,
        true_saddle=true_saddle)
    endpoint_energies = {}
    for name, structure in endpoints.items():
        endpoint_energies[name] = objective(objective.x_of(structure))[0]
    artifact = _artifact(
        "transition_state", tag, objective, kind,
        dict(method=method, settings=asdict(settings), verify=verify, identity=identity,
             true_saddle=true_saddle,
             descend=descend, delta_A=delta_A, floor_meV=floor_meV, seed=seed,
             push_atoms=None if push_atoms is None else
             [int(i) for i in push_atoms],
             endpoints=sorted(endpoints)), report,
        method=method, settings=asdict(settings), saddle=record,
        endpoint_energies_eV=endpoint_energies,
        **_barriers(saddle.energy_eV, endpoint_energies),
        verification=verification, descent=descent, band=None)
    artifact = _write(artifact, workdir, tag, frames)
    artifact["atoms"] = frames["saddle"]
    return artifact


# ---------------------------------------------------------------------------
# paths


def idpp_images(initial, final, n_images):
    """``n_images`` interior images between ``initial`` and ``final`` by the
    image-dependent pair potential (ASE), with both ends: ``n_images + 2``."""
    try:
        from ase.mep import NEB
    except ImportError:                                  # ASE < 3.23
        from ase.neb import NEB
    images = [initial.copy() for _ in range(n_images + 1)] + [final.copy()]
    NEB(images, method="improvedtangent").interpolate(method="idpp", mic=False)
    return images


def _start_check(images, start: str, report_label: str) -> dict:
    geometry = start_geometry(images)
    verdict = transition_guards.band_start_sound(geometry, start, report_label)
    return dict(method=start, geometry=geometry, verdict=verdict)


def _polished(images):
    """``images`` relaxed on the image-dependent pair potential, ends fixed."""
    try:
        from ase.mep.neb import idpp_interpolate
    except ImportError:                                  # ASE < 3.23
        from ase.neb import idpp_interpolate
    out = [image.copy() for image in images]
    idpp_interpolate(out, traj=None, log=None, mic=False)
    return out


def band_start_images(initial, final, n_images: int, movable, *,
                      prefer: str = "idpp", tag: str = "path"):
    """``(images, record)``: the band's first images, both ends included.

    ``prefer="idpp"`` keeps the IDPP images when they pass
    :func:`~srxnkit.evidence.transitions.band_start_sound`, and otherwise
    takes the images from the bond graph (:mod:`.band_start`), polished by IDPP
    when that keeps them sound.  ``prefer="fragments"`` starts from the
    images from the bond graph.  The record names what was used and why, with the
    verdict of the images used under ``verdict``.
    """
    tried = []
    if prefer == "idpp":
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # NaN is checked below
            idpp = idpp_images(initial, final, n_images)
        check = _start_check(idpp, "idpp", tag)
        if check["verdict"].severity is Severity.PASS:
            return idpp, check
        tried.append(dict(method="idpp", geometry=check["geometry"],
                          detail=check["verdict"].detail))
    rigid = fragment_images(initial, final, n_images, movable)
    check = _start_check(rigid, "fragments", tag)
    try:
        polished = _polished(rigid)
        polished_check = _start_check(polished, "fragments+idpp", tag)
    except Exception:                                     # noqa: BLE001 - kept unpolished
        polished_check = None
    if polished_check is not None and \
            polished_check["verdict"].severity is Severity.PASS:
        rigid, check = polished, polished_check
    check["replaced"] = tried
    return rigid, check


def prepared_final(initial, final, active, kind: str, relabel):
    """``(final, movable, relabel_record)``: ``final`` unwrapped onto
    ``initial`` (and, for a free molecule, rotated onto it), with -- as
    ``relabel`` asks -- its equivalent atoms renumbered onto ``initial``'s;
    ``movable`` the active atoms that are not substrate."""
    movable = molecule_atoms(initial, final, active)

    def aligned(atoms):
        out = atoms.copy()
        out.set_positions(unwrap_to(initial, atoms, movable))
        if kind == "all":
            out.set_positions(kabsch_align(initial.get_positions(), out.get_positions()))
        return out

    final_aligned = aligned(final)
    if relabel is False or relabel is None:
        return final_aligned, movable, None
    if isinstance(relabel, str):
        if relabel != "auto":
            raise ValueError("relabel must be 'auto', True, False or atom indices")
        allowed, keep = movable, True
    else:
        allowed = movable if relabel is True else sorted(
            {int(i) for i in relabel} & {int(i) for i in active})
        keep = False
    relabeled, record = match_endpoint(initial, final_aligned, allowed,
                                       keep_numbering=keep)
    record["mode"] = "auto" if keep else "least_motion"
    return aligned(relabeled), movable, record


def aligned_endpoints(objective, kind: str, initial, final):
    """``final`` unwrapped across periodic boundaries onto ``initial`` (and, for
    a free molecule, rotated onto it), and both as coordinate vectors over
    the active atoms.  Frozen atoms must be identical at the two ends."""
    final_aligned = final.copy()
    final_aligned.set_positions(unwrap_to(
        initial, final, molecule_atoms(initial, final, objective.active)))
    if kind == "all":
        final_aligned.set_positions(kabsch_align(initial.get_positions(),
                                                 final_aligned.get_positions()))
    frozen_moved = largest_displacement(
        np.delete(initial.get_positions(), objective.active, axis=0),
        np.delete(final_aligned.get_positions(), objective.active, axis=0),
    ) if objective.active.size < objective.natoms else 0.0
    if frozen_moved > 1.0e-6:
        raise ValueError(f"a frozen atom differs by {frozen_moved:.3g} A between "
                         "the endpoints; frozen atoms must be identical")
    return final_aligned, objective.x_of(initial), objective.x_of(final_aligned)


def starting_images(objective, counted, kind: str, initial, final_aligned,
                    x_initial, x_final, settings: NEBSettings, *,
                    interpolation: str = "idpp", images=None,
                    string_settings: StringSettings | None = None,
                    movable=None, tag: str = "path") -> tuple:
    """``(images, string_record, start_record)``: the band's first images,
    endpoints included; the record of the string that grew them (``None``
    unless ``interpolation`` is fsm/gsm); and the check of the images built
    from the endpoints or given (:func:`band_start_images`; ``None`` for the
    others).  ``None`` images mean the band's own straight line.  ``movable``
    are the active atoms that are not substrate (default: found from the
    endpoints)."""
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    if images is not None:
        return ([objective.x_of(image) for image in images], None,
                _start_check(list(images), "given", tag))
    if interpolation in ("idpp", "fragments"):
        if movable is None:
            movable = molecule_atoms(initial, final_aligned, objective.active)
        chosen, start_record = band_start_images(
            initial, final_aligned, settings.n_images, movable,
            prefer=interpolation, tag=tag)
        return [objective.x_of(image) for image in chosen], None, start_record
    if interpolation == "linear":
        return None, None, None
    string_settings = StringSettings(**{
        **(asdict(string_settings) if string_settings is not None else {}),
        "method": "freezing" if interpolation == "fsm" else "growing",
        "n_images": settings.n_images})
    grown = string_path(counted, x_initial, x_final, string_settings, rigid=kind)
    return grown.images, dict(method=string_settings.method,
                              settings=asdict(string_settings),
                              converged=grown.converged, force_calls=grown.force_calls,
                              highest_node_eV=float(grown.energies_eV[1:-1].max()),
                              forward_barrier_eV=grown.forward_barrier_eV), None


def relaxed_band(objective, counted, kind: str, x_initial, x_final, start,
                 settings: NEBSettings, report: GuardReport, *, tag: str,
                 interpolation: str = "idpp", string_record=None,
                 start_record=None) -> tuple:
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


def resolved_top(objective, counted, kind: str, initial, final, band, index: int,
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
        ends = (np.asarray(p, float)[objective.active].ravel() for p in (a, b))
        runs.append(nudged_elastic_band(counted, *ends, settings, rigid=kind))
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


def _restarted(method, counted, x0, tangent, settings, kind, seed) -> SaddleResult:
    """The search, started again from where it stopped when it ran out of
    steps: with a fresh Hessian and trust radius, or a fresh dimer."""
    runs = []

    def search(x, mode):
        runs.append(_run_saddle(method, counted, x, mode, settings, kind, seed))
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


def refine_band_maximum(refine: str, counted, kind: str, band, index: int,
                        refine_settings, report: GuardReport, *, tag: str,
                        seed: int = 0, start: str = "spline") -> SaddleResult:
    """The saddle near image ``index`` of ``band``, by ``"dimer"`` or
    ``"eigenvector"`` following; the verdict on how far it moved from where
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
    saddle = _restarted(refine, counted, x0, tangent, refine_settings, kind, seed)
    moved = largest_displacement(x0, saddle.x)
    report.add(transition_guards.refinement_stayed_on_band(
        moved, saddle.energy_eV - energy0, label=tag))
    return saddle


def minimum_energy_path(initial, final, calculator=None, *, active=None,
                        rigid: str = "auto",
                        settings: NEBSettings = NEBSettings(),
                        interpolation: str = "idpp", images=None,
                        relabel="auto",
                        string_settings: StringSettings | None = None,
                        refine: str | None = "dimer", refine_settings=None,
                        refine_start: str = "spline", max_bands: int = MAX_BANDS,
                        verify: bool = True, descend: bool = True,
                        identity: str = "positions", true_saddle: bool = True,
                        delta_A: float = 0.01,
                        floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                        workdir=None, tag: str = "path") -> dict:
    """A climbing-image band between two minima, and the saddle at its top.

    ``final`` is unwrapped across periodic boundaries onto ``initial`` (and,
    for a free molecule, rotated onto it) before anything is interpolated.
    ``interpolation`` is ``"idpp"`` (ASE's image-dependent pair potential,
    which keeps interatomic distances sensible), ``"linear"``, or a string
    grown from both endpoints on the potential itself -- ``"fsm"`` (freezing)
    or ``"gsm"`` (growing, :mod:`srxnkit.paths.strings`), whose force
    calls are recorded beside the band's; ``images`` replaces all of them.
    ``"fragments"`` turns each ligand or molecule about the metal holding it
    and past the others (:mod:`.band_start`); an IDPP start that has NaN coordinates,
    overlapping atoms or a torn bond is replaced by it, and the band record
    says so under ``start``.

    ``relabel`` renumbers ``final``'s equivalent atoms onto ``initial``'s
    before anything is interpolated, keeping every bond, to the shortest path
    its ligands need (:func:`~.endpoints.match_endpoint`) -- what endpoints built
    separately, or with their ligands listed in another order, need.
    ``"auto"`` (the default) leaves the numbering where it carries a choice:
    every atom whose bonds a reaction changes keeps its number, and nothing
    is relabeled when relabeling would make the endpoints the same state (a
    methyl turned by 120 degrees with its numbers is a rotation asked for;
    of two ligands exchanged, only the atoms inside each are matched).
    Bare atoms have no bonds to match and keep theirs.  ``True`` (or the atom
    indices allowed to move; ``True`` means every movable atom that is not
    substrate) matches the reacting atoms by least motion too and undoes
    symmetric rotations; ``False`` keeps the numbering as given.  Given
    ``images`` carry their own numbering, so with them ``"auto"`` does
    nothing.

    This is the transition-state search to call: it works the same for an
    atom hopping on a surface, a molecule reacting in the gas phase and a
    precursor turning on its site.
    :func:`srxnkit.paths.nudged_elastic_band` underneath it is only
    the band relaxation.
    ``refine`` tightens the climbing image with ``"dimer"`` or
    ``"eigenvector"`` following, starting along the band tangent, or leaves it
    (``None``) -- then the climbing image itself is verified.
    ``refine_start`` is where that refinement starts (:func:`refine_band_maximum`):
    the band's spline maximum (default) or the highest image.  When a bond the
    step changes jumps between two images beside the top, up to ``max_bands``
    bands run (the first included), each between those images of the one
    before, and the last one's top is refined (:func:`resolved_top`; ``1``
    keeps the first band's).  The band record says so under ``resolution``,
    ``None`` when the first band was enough.  A band with
    several maxima crosses intermediates: only the highest is refined here,
    and :func:`~srxnkit.atoms.connect.connected_path`
    joins the endpoints through all of them.  ``identity`` is how the descents
    from the saddle are compared with the endpoints, and ``true_saddle`` is
    applied, as in :func:`find_saddle`.

    The artifact carries the saddle under ``"atoms"``, the converged band
    under ``"images"`` (``energy_eV`` in each image's info) and the band it
    started from under ``"start_images"`` -- the relabeled ``final`` is its
    last image -- or ``None`` when the band interpolated linearly itself.
    The last band of a resolved step is under ``"resolved_images"``.
    With ``workdir`` each is also written as extended XYZ.
    """
    if max_bands < 1:
        raise ValueError("max_bands must be at least 1")
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    if refine_start not in REFINE_STARTS:
        raise ValueError(f"refine_start must be one of {REFINE_STARTS}")
    if refine not in (None, "dimer", "eigenvector"):
        raise ValueError("refine must be None, dimer or eigenvector")
    objective, kind, counted = _setup(initial, calculator, active, rigid)
    auto = isinstance(relabel, str) and relabel == "auto"
    final, movable, relabel_record = prepared_final(
        initial, final, objective.active, kind,
        False if images is not None and auto else relabel)
    final_aligned, x_initial, x_final = aligned_endpoints(objective, kind, initial, final)
    start, string_record, start_record = starting_images(
        objective, counted, kind, initial, final_aligned, x_initial, x_final,
        settings, interpolation=interpolation, images=images,
        string_settings=string_settings, movable=movable, tag=tag)
    start_frames = None if start is None else [
        objective.structure(x, info=dict(image=i)) for i, x in enumerate(start)]
    for frame in start_frames or []:       # not evaluated: no inherited energy
        frame.info.pop("energy_eV", None)
    report = GuardReport(f"{tag} minimum energy path")
    band, band_record, path_frames = relaxed_band(
        objective, counted, kind, x_initial, x_final, start, settings, report,
        tag=tag, interpolation="given" if images is not None else interpolation,
        string_record=string_record, start_record=start_record)
    band_record["relabel"] = relabel_record
    top, peak, band_record["resolution"], resolved_frames = resolved_top(
        objective, counted, kind, initial, final_aligned, band,
        band_record["peak_index"], settings, report, max_bands=max_bands, tag=tag)

    if refine is not None:
        refine_settings = refine_settings or _SETTINGS[refine]()
        saddle = refine_band_maximum(refine, counted, kind, top, peak,
                                     refine_settings, report, tag=tag,
                                     start=refine_start)
        target_fmax = refine_settings.fmax
    else:
        saddle = SaddleResult(
            method="climbing_image", x=top.images[peak],
            energy_eV=float(top.energies_eV[peak]), forces=top.forces[peak],
            curvature_eV_A2=float("nan"), mode=top.tangents[peak],
            converged=top.converged and top.climbing_index is not None,
            steps=top.steps, force_calls=0,
            reason="" if top.converged else "band not converged")
        target_fmax = settings.fmax
    endpoints = {"initial": initial, "final": final_aligned}
    record, verification, descent, frames = _saddle_record(
        objective, saddle, kind, report, verify=verify, descend=descend,
        endpoints=endpoints, delta_A=delta_A, floor_meV=floor_meV, tag=tag,
        settings_fmax=target_fmax, identity=identity, true_saddle=true_saddle)
    energies = band.energies_eV.tolist()
    endpoint_energies = {"initial": energies[0], "final": energies[-1]}
    artifact = _artifact(
        "transition_state", tag, objective, kind,
        dict(settings=asdict(settings), interpolation=interpolation,
             string_settings=None if string_record is None
             else string_record["settings"],
             refine=refine, refine_start=refine_start, max_bands=max_bands,
             true_saddle=true_saddle,
             refine_settings=None if refine is None else asdict(refine_settings),
             verify=verify, descend=descend, identity=identity, delta_A=delta_A,
             floor_meV=floor_meV), report,
        method=f"neb+{refine}" if refine else "climbing_image_neb",
        settings=asdict(settings), saddle=record,
        endpoint_energies_eV=endpoint_energies,
        **_barriers(saddle.energy_eV, endpoint_energies),
        verification=verification, descent=descent, band=band_record)
    frames["path"] = path_frames
    if start_frames is not None:
        frames["start"] = start_frames
    if resolved_frames is not None:
        frames["resolved"] = resolved_frames
    artifact = _write(artifact, workdir, tag, frames)
    artifact["atoms"] = frames["saddle"]
    artifact["images"] = path_frames
    artifact["start_images"] = start_frames
    artifact["resolved_images"] = resolved_frames
    return artifact
