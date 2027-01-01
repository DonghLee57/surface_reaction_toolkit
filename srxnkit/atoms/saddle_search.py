"""A first-order saddle from a starting point, with its evidence: the count of
its imaginary modes and the minima it joins."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image
from ..saddles import (
    DimerSettings,
    SaddleResult,
    artn_search,
    dimer_search,
    eigenvector_following,
    leave_extra_negative_modes,
)
from ..saddles.objective import CountedObjective, RigidProjector
from ..surrogate.saddle_following import surrogate_following
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import SaddleArtifact
from .artifacts import (
    SADDLE_SETTINGS,
    artifact_record,
    local_push,
    over_active_atoms,
    search_setup,
    verified_order,
    write_artifact,
)
from .path_settings import SADDLE_METHODS, SaddleSearchSettings, settings_from
from .surrogate_features import surrogate_coordinates
from .verify import classify_stationary_point, descend_and_match

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path
    from typing import Any

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles import FollowingSettings
    from .objective import AtomsObjective

__all__ = [
    "SADDLE_METHODS",
    "barriers",
    "find_saddle",
    "first_order_saddle",
    "run_saddle_search",
    "saddle_record",
]

#: the push along a soft extra mode, and the force the search from it meets
SOFT_PUSH_A = 0.1
SOFT_FMAX = 0.002
#: steps of the search from a push, and of the dimer that ends it where it stalls
SOFT_STEPS = 100
#: pushes one after the other, each from the best point so far
MAX_PUSHES = 3
#: a point of the same order counts as nearer when it is lower by this
LOWER_EV = 1.0e-3


def run_saddle_search(method: str, counted: CountedObjective, x0: np.ndarray,
                      direction: np.ndarray | None, settings: Any, kind: str,
                      seed: int, initial_hessian: np.ndarray | None = None,
                      known: Sequence[tuple] = ()) -> SaddleResult:
    """The search ``method`` (:data:`SADDLE_METHODS`) from ``x0`` along
    ``direction``, as a :class:`~srxnkit.saddles.results.SaddleResult`.
    ``initial_hessian`` is for ``"eigenvector"`` only, the others keep none;
    ``known``, structures computed before as ``(x, energy, forces)``, for
    ``"surrogate"``, the only one that learns from them."""
    if method == "dimer":
        return dimer_search(counted, x0, direction, settings, rigid=kind, seed=seed)
    if method == "artn":
        return artn_search(counted, x0, direction, settings, rigid=kind, seed=seed)
    if method == "surrogate":
        return surrogate_following(
            counted, x0, direction, settings, known=known, rigid=kind, seed=seed,
            coordinates=lambda near: surrogate_coordinates(counted.function, near,
                                                           "inverse_distances"))
    return eigenvector_following(counted, x0, order=1, mode_hint=direction,
                                 initial_hessian=initial_hessian, rigid=kind,
                                 **asdict(settings))


def _classified(objective, x, *, kind, delta_A, floor_meV, label):
    report = GuardReport(f"{label} stationary point")
    found = classify_stationary_point(objective, x, expected_order=1, rigid=kind,
                                      delta_A=delta_A, floor_meV=floor_meV, label=label)
    report.extend(found.pop("report").verdicts)
    return found, report


def _pushed(counted: CountedObjective, saddle: SaddleResult, modes, sign: float,
            kind: str, fmax: float) -> SaddleResult:
    """The search from ``saddle`` pushed along its softest extra imaginary mode.

    Eigenvector following starts on the Hessian of the analysis. Where a flat
    surface keeps it from ``SOFT_FMAX`` but it has come down with its mode still
    unstable, the dimer goes on from there to ``fmax``."""
    reaction, soft = (modes.cartesian()[i].ravel()
                      for i in np.argsort(modes.energies("meV"))[:2])
    moved = leave_extra_negative_modes(
        counted, saddle.x, reaction, soft_direction=sign * soft,
        displacement_A=SOFT_PUSH_A, fmax=min(fmax, SOFT_FMAX), max_steps=SOFT_STEPS,
        initial_hessian=modes.hessian["hessian_eV_per_A2"], rigid=kind)
    if moved.converged or moved.curvature_eV_A2 >= 0.0 or \
            moved.energy_eV > saddle.energy_eV:
        return moved
    ended = dimer_search(counted, moved.x, moved.mode,
                         DimerSettings(fmax=fmax, max_steps=SOFT_STEPS), rigid=kind)
    return replace(ended, steps=moved.steps + ended.steps,
                   escaped_modes=int(ended.converged))


def first_order_saddle(objective: AtomsObjective, saddle: SaddleResult, kind: str, *,
                       delta_A: float, floor_meV: float, label: str,
                       settings_fmax: float) -> tuple:
    """``saddle`` verified, and moved off its soft extra imaginary modes.

    Returns ``(saddle, verification, report)``. When the vibrational
    analysis counts more than one imaginary mode, the softest extra one --
    in Cartesian displacements, as the analysis found it -- is pushed along
    by ``SOFT_PUSH_A`` both ways, and eigenvector following
    (:func:`~srxnkit.saddles.leave_extra_negative_modes`) converges
    each to ``SOFT_FMAX``, or on a flat surface the dimer to
    ``settings_fmax``. The analysis is repeated at each. The one with the
    fewest imaginary modes, then the lowest energy, is the next to be pushed
    if it still has an extra one, ``MAX_PUSHES`` times at most and as long as
    the order or the energy falls; it replaces ``saddle`` if it has fewer
    than it and is no higher. Either way the report says what was tried.
    """
    common = dict(kind=kind, delta_A=delta_A, floor_meV=floor_meV, label=label)
    first, report = _classified(objective, saddle.x, **common)
    modes = first.pop("modes")
    if first["order"] <= 1:
        return saddle, first, report
    counted = CountedObjective(objective, RigidProjector(kind))
    here, found, checked, steps, pushes = saddle, first, report, 0, 0
    while found["order"] > 1 and pushes < MAX_PUSHES:
        pushes += 1
        trials = []
        for sign in (1.0, -1.0):
            moved = _pushed(counted, here, modes, sign, kind, settings_fmax)
            steps += moved.steps
            if moved.converged and moved.energy_eV <= here.energy_eV + 1.0e-4:
                trials.append((moved, *_classified(objective, moved.x, **common)))
        best = min(trials, key=lambda t: (t[1]["order"], t[0].energy_eV), default=None)
        if best is None or not (
                best[1]["order"] < found["order"] or
                best[1]["order"] == found["order"]
                and best[0].energy_eV < here.energy_eV - LOWER_EV):
            break
        here, found, checked = best
        modes = found.pop("modes")
    kept = found["order"] < first["order"]
    detail = (f"{label}: {first['order']} imaginary modes "
              f"({', '.join(f'{v:.2f}' for v in first['imaginary_meV'])} meV); ")
    if kept:
        detail += (f"pushed {SOFT_PUSH_A} A along the softest extra one, {pushes} in turn: "
                   f"{found['order']} at {here.energy_eV - saddle.energy_eV:+.2e} eV")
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
                       "at a force the torsion never exceeds, does not leave it. "
                       "Neither does one on a ridge that falls slowly along the "
                       "motion of a loose fragment, where the saddle can be lower "
                       "by 0.1 eV.",
        blind_to="an extra imaginary mode that is a second reaction: the saddle "
                 "the push finds is kept only if it is no higher and has fewer "
                 "imaginary modes")
    if not kept:
        report.add(note)
        return saddle, first, report
    checked.add(note)
    saddle = replace(here, method=saddle.method, steps=saddle.steps + steps,
                     force_calls=saddle.force_calls + counted.calls,
                     history=saddle.history, start_energy_eV=saddle.start_energy_eV)
    return saddle, found, checked


def saddle_record(objective: AtomsObjective, saddle: SaddleResult, kind: str,
                  report: GuardReport, *, verify: bool, descend: bool,
                  endpoints: Mapping[str, Atoms] | None, delta_A: float,
                  floor_meV: float, tag: str, settings_fmax: float,
                  identity: str = "positions", true_saddle: bool = True,
                  endpoint_energies: Mapping[str, float] | None = None,
                  descent_settings: FollowingSettings | None = None) -> tuple:
    """``(record, verification, descent, frames)`` of a saddle found: verified,
    moved off extra modes (``true_saddle``) and descended, as asked; its
    verdicts go into ``report``."""
    report.add(transition_guards.search_converged(
        saddle.method, saddle.converged, saddle.fmax, settings_fmax,
        saddle.force_calls, saddle.reason, tag))
    verification = descent = step = None
    if verify and saddle.converged:
        if true_saddle:
            saddle, verification, checked = first_order_saddle(
                objective, saddle, kind, delta_A=delta_A, floor_meV=floor_meV,
                label=tag, settings_fmax=settings_fmax)
            report.extend(checked.verdicts)
        else:
            verification = verified_order(objective, saddle.x, expected_order=1,
                                         rigid=kind, delta_A=delta_A,
                                         floor_meV=floor_meV, label=tag,
                                         report=report)
    frames = {"saddle": objective.structure(
        saddle.x, info=dict(energy_eV=saddle.energy_eV,
                            curvature_eV_A2=saddle.curvature_eV_A2))}
    if descend and saddle.converged:
        got = descend_and_match(objective, saddle, rigid=kind,
                                endpoints=endpoints, identity=identity,
                                endpoint_energies=endpoint_energies,
                                settings=descent_settings)
        report.add(got["verdict"])
        descent, step = got["sides"], got["step"]
        for side, result in got["results"].items():
            frames[f"descent_{side}"] = objective.structure(
                result.x, info=dict(energy_eV=result.energy_eV))
    record = dict(
        method=saddle.method, energy_eV=saddle.energy_eV, fmax=saddle.fmax,
        curvature_eV_A2=saddle.curvature_eV_A2, converged=saddle.converged,
        reason=saddle.reason, steps=saddle.steps, force_calls=saddle.force_calls,
        start_energy_eV=saddle.start_energy_eV, escaped_modes=saddle.escaped_modes,
        mode=saddle.mode.reshape(-1, 3).tolist(), history=saddle.history,
        step_of_ends=step)
    return record, verification, descent, frames


def barriers(saddle_energy: float, endpoint_energies: dict) -> dict:
    """``{"initial_barrier_eV": ...}``, the saddle above each endpoint."""
    return {f"{name}_barrier_eV": saddle_energy - energy
            for name, energy in endpoint_energies.items()}


def _computed(objective: AtomsObjective, atoms: Atoms) -> tuple:
    """``(x, energy, forces)`` of ``atoms``, ``x`` in the periodic image nearest to the start."""
    x0 = objective.x0()
    off = minimum_image((objective.x_of(atoms) - x0).reshape(-1, 3), objective.atoms.cell[:],
                        objective.atoms.pbc)
    x = x0 + off.ravel()
    return (x, *objective(x))


def find_saddle(atoms: Atoms, calculator: Calculator | None = None, *,
                method: str = "dimer", direction: np.ndarray | None = None,
                active: Iterable[int] | None = None, rigid: str = "auto",
                settings: Any = None, initial: Atoms | None = None,
                final: Atoms | None = None, push_atoms: Iterable[int] | None = None,
                verify: bool = True, descend: bool = True, identity: str = "positions",
                true_saddle: bool = True, delta_A: float = 0.01,
                floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                descent_settings: FollowingSettings | None = None,
                stop_below_ends: bool = False,
                workdir: str | Path | None = None, tag: str = "saddle", seed: int = 0,
                options: SaddleSearchSettings | None = None) -> SaddleArtifact:
    """A first-order saddle from ``atoms``.

    ``method``: ``"dimer"`` (any start; ``direction`` is the initial dimer
    orientation), ``"artn"`` (``atoms`` should be a minimum; ``direction`` is
    the push, random if omitted), ``"eigenvector"`` (P-RFO with a
    finite-difference Hessian; ``direction`` picks the mode to climb), or
    ``"surrogate"`` (the same on a Gaussian process of the forces computed on the
    way; ``direction`` as there).
    ``direction`` is per atom, ``(natoms, 3)``, or already cut to the active
    atoms.  Without one, ``push_atoms`` (indices into ``atoms``) restricts the
    random start to those atoms -- ARTn's local push, the usual way to choose
    *where* an event starts.  ``initial``/``final`` are minima to check the
    connection against; ``"surrogate"`` learns from them as well.  The other keywords are those of
    :class:`~.path_settings.SaddleSearchSettings`, which says what each does;
    given as ``options``, they are not given here.
    """
    opt = settings_from(SaddleSearchSettings, options, dict(
        method=method, settings=settings, verify=verify, descend=descend,
        identity=identity, true_saddle=true_saddle, delta_A=delta_A,
        floor_meV=floor_meV, seed=seed, descent_settings=descent_settings,
        stop_below_ends=stop_below_ends))
    method, settings = opt.method, opt.settings or SADDLE_SETTINGS[opt.method]()
    objective, kind, counted = search_setup(atoms, calculator, active, rigid)
    if direction is None and push_atoms is not None:
        direction = local_push(objective, push_atoms, opt.seed)
    endpoints = {name: a for name, a in (("initial", initial), ("final", final))
                 if a is not None}
    known = [_computed(objective, structure) for structure in endpoints.values()]
    endpoint_energies = {name: float(one[1]) for name, one in zip(endpoints, known)}
    saddle = run_saddle_search(method, counted, objective.x0(),
                               over_active_atoms(objective, direction), settings,
                               kind, opt.seed, known=known)
    report = GuardReport(f"{tag} saddle search")
    above = transition_guards.saddle_above_ends(
        {k: saddle.energy_eV - e for k, e in endpoint_energies.items()}, tag) if known else None
    worth = not opt.stop_below_ends or above is None or above.severity is Severity.PASS
    record, verification, descent, frames = saddle_record(
        objective, saddle, kind, report, verify=opt.verify and worth,
        descend=opt.descend and worth, endpoints=endpoints or None,
        endpoint_energies=endpoint_energies, delta_A=opt.delta_A, floor_meV=opt.floor_meV,
        tag=tag, settings_fmax=settings.fmax, identity=opt.identity,
        true_saddle=opt.true_saddle, descent_settings=opt.descent_settings)
    if above is not None:
        report.add(above)
    artifact = artifact_record(
        "transition_state", tag, objective, kind,
        dict(method=method, settings=asdict(settings), verify=opt.verify,
             identity=opt.identity, true_saddle=opt.true_saddle,
             descend=opt.descend, delta_A=opt.delta_A, floor_meV=opt.floor_meV,
             seed=opt.seed, descent_settings=None if opt.descent_settings is None else
             asdict(opt.descent_settings), stop_below_ends=opt.stop_below_ends,
             push_atoms=None if push_atoms is None else
             [int(i) for i in push_atoms],
             endpoints=sorted(endpoints)), report,
        method=method, settings=asdict(settings), saddle=record,
        endpoint_energies_eV=endpoint_energies,
        **barriers(saddle.energy_eV, endpoint_energies),
        verification=verification, descent=descent, band=None)
    artifact = write_artifact(artifact, workdir, tag, frames)
    artifact["atoms"] = frames["saddle"]
    return artifact
