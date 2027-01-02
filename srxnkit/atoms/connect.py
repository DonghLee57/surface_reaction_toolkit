"""Two minima joined through every saddle and intermediate between them.

:func:`minimum_energy_path` runs one band and refines its highest image. That
is one elementary step. When the process passes an intermediate minimum, the
band shows several maxima, or its saddle descends somewhere other than the
endpoints. :func:`connected_path` then keeps going with the connection
algorithm (Carr, Trygubenko and Wales, J. Chem. Phys. 122, 234903 (2005)).
:class:`~srxnkit.paths.connection.ConnectionGraph` picks the next
pair of known minima to join. Each cycle then does three things:

* a climbing-image band runs between the pair, and further ones between two of
  its images when a bond jumps across them beside the top;
* a maximum with bonds that neither end has is relaxed. If it keeps them, it is a
  shallow intermediate between two saddles closer than the images: it joins the
  database, and the next bands run to it instead;
* **every** other interior maximum of the band is refined to a saddle (dimer or
  P-RFO). A candidate is kept only if it converged with a negative
  curvature;
* each new saddle is descended both ways, and the minima it reaches join the
  database.

The cycles repeat until a chain of saddles joins the endpoints. A pair that
fails is tried again with a string grown on the potential (GSM) instead of
the first interpolation, and is given up after ``max_attempts``. The chain
returned has the lowest highest saddle. Only its saddles get the full
finite-difference vibrational analysis, which is the expensive check.

The artifact is rewritten after every cycle, minima and saddles included.
With ``resume=True`` a stopped run continues from it.

:func:`barrier_between` is the step for callers that need one barrier between
two minima (half-reactions, reaction networks). It runs one band. When that
band is not one elementary step and ``connect=True``, it hands over to
:func:`connected_path` and reports the chain's highest saddle.

What it does not do: a minimum reached by descent is not tested for negative
curvature (the endpoints are the caller's). A band with no interior maximum
-- a barrierless step -- joins nothing. And the chain is the best one
*among the minima found*: a lower route through minima never visited is not
excluded, which the guards state.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from ..paths.connection import ConnectionGraph
from ..paths.neb import NEBSettings
from ..saddles import ARTnSettings
from ..saddles.results import SaddleResult
from ..validation.transition_checks import IMAGINARY_FLOOR_MEV
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import ConnectedPathArtifact, PathArtifact, StepRecord
from .artifacts import (
    SADDLE_SETTINGS,
    artifact_record,
    search_setup,
    verified_order,
    write_artifact,
)
from .band_search import refine_band_maximum, relaxed_band, resolved_top
from .band_start import starting_images
from .connection_database import (
    admitted,
    database_frames,
    explored_from,
    metrics,
    restored_cycles,
    restored_exploration,
    same_by_bonds,
    sorted_maxima,
    written_band,
)
from .endpoints import aligned_endpoints, prepared_final
from .path_record import calls_by_part, counted_calls, judged
from .path_settings import MAX_BANDS, ConnectedPathSettings, settings_from
from .saddle_search import first_order_saddle
from .search import minimum_energy_path
from .verify import MATCH_TOLERANCE_A

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path
    from typing import Any

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles import FollowingSettings

__all__ = ["barrier_between", "connected_path"]

KIND = "connected_path"

logger = logging.getLogger(__name__)


class _Search:
    """One call of :func:`connected_path`: what stays the same from cycle to
    cycle, and the ``graph``, the ``cycles`` and the ``exploration`` it fills."""

    def __init__(self, initial, final, calculator, active, rigid, minima,
                 options: ConnectedPathSettings, workdir, tag: str, resume: bool):
        self.options, self.workdir, self.tag = options, workdir, tag
        self.refine_settings = options.refine_settings or SADDLE_SETTINGS[options.refine]()
        self.explore_settings = options.explore_settings or ARTnSettings()
        self.objective, self.kind, self.counted = search_setup(
            initial, calculator, active, rigid)
        final, _, relabel_record = prepared_final(
            initial, final, self.objective.active, self.kind, options.relabel)
        _, x_initial, x_final = aligned_endpoints(self.objective, self.kind, initial, final)
        self._fill_database(initial, minima, x_initial, x_final, resume)
        self.args = self._arguments(relabel_record, resume, len(minima))
        self.written = False             # the first write of this call preserves

    def _fill_database(self, initial, minima, x_initial, x_final, resume: bool) -> None:
        """The graph with what is known before the first band."""
        opt, objective = self.options, self.objective
        distance, separation, self.onto = metrics(objective, self.kind,
                                                  opt.permutation_invariant)
        self.graph = graph = ConnectionGraph(
            distance=distance, separation=separation,
            same_minimum=same_by_bonds(objective) if opt.identity == "bond_graph" else None,
            tolerance_A=opt.tolerance_A, max_attempts=opt.max_attempts)
        self.cycles = (restored_cycles(self.workdir, self._file, objective, graph)
                       if resume else [])
        if not graph.minima:
            graph.add_minimum(x_initial, objective(x_initial)[0], "initial")
            graph.add_minimum(x_final, objective(x_final)[0], "final")
        self.start, self.end = graph.find_minimum(x_initial), graph.find_minimum(x_final)
        if len(graph.minima) < 2 or self.end == self.start:
            raise ValueError("initial and final are the same minimum "
                             f"(within {opt.tolerance_A:g} A)")
        for k, structure in enumerate(minima):
            _, _, x = aligned_endpoints(objective, self.kind, initial, structure)
            graph.add_minimum(x, objective(x)[0], f"given {k}")
        self.exploration = (restored_exploration(self.workdir, self._file)
                            if opt.explore and resume else [])
        if opt.explore and not self.exploration:
            self.exploration = explored_from(
                graph, objective, self.kind, self.counted, (self.start, self.end),
                opt.explore, opt.explore_atoms, self.explore_settings, opt.seed,
                opt.explore_design, opt.descent_settings)

    @property
    def _file(self) -> str:
        return f"{self.tag}_{KIND}.json"

    def _arguments(self, relabel_record, resume: bool, given_minima: int) -> dict:
        """What the artifact records of the settings."""
        opt = self.options
        some = opt.explore_atoms
        return dict(
            settings=asdict(opt.settings), interpolation=opt.interpolation,
            relabel=relabel_record, refine=opt.refine,
            refine_settings=asdict(self.refine_settings), max_cycles=opt.max_cycles,
            max_attempts=opt.max_attempts, max_candidates=opt.max_candidates,
            max_bands=opt.max_bands, tolerance_A=opt.tolerance_A, verify=opt.verify,
            true_saddle=opt.true_saddle, delta_A=opt.delta_A, floor_meV=opt.floor_meV,
            resume=resume, given_minima=given_minima, explore=opt.explore,
            explore_atoms=None if some is None else [int(i) for i in some],
            explore_settings=asdict(self.explore_settings),
            explore_design=opt.explore_design, lower_routes=opt.lower_routes,
            lower_tolerance_eV=opt.lower_tolerance_eV,
            permutation_invariant=opt.permutation_invariant, identity=opt.identity,
            seed=opt.seed, descent_settings=None if opt.descent_settings is None else
            asdict(opt.descent_settings))

    def next_cycle(self) -> dict | None:
        """The record of the next band to run, its attempt counted; ``None``
        when the endpoints are joined, or nothing is left to try."""
        opt, chain, below = self.options, self.graph.path(self.start, self.end), None
        if chain is not None:
            if not opt.lower_routes:
                return None
            below = chain.highest_saddle_eV - opt.lower_tolerance_eV
        pair = self.graph.next_pair(self.start, self.end, below)
        if pair is None:
            return None
        attempt = self.graph.record_attempt(*pair)
        how = opt.interpolation if attempt == 1 else (
            "gsm" if opt.interpolation != "gsm" else "idpp")
        cycle = dict(cycle=len(self.cycles), pair=list(pair), attempt=attempt,
                     interpolation=how, purpose="join" if below is None else "lower",
                     below_eV=below, candidates=[])
        self.cycles.append(cycle)
        logger.info("cycle %d: band between minima %d and %d (%s, attempt %d, %s)",
                    cycle["cycle"], *pair, cycle["purpose"], attempt, how)
        return cycle

    def run(self, cycle: dict) -> None:
        """The band of ``cycle``, and every maximum of it refined and descended;
        what came of each is written into ``cycle``."""
        opt, (a, b) = self.options, cycle["pair"]
        label = f"{self.tag} {a}-{b}"
        report = GuardReport(label)
        calls = self.counted.calls
        try:
            tops = self._band_maxima(cycle, label, report)
        except ValueError as err:
            cycle["error"] = str(err)
            return
        for source, index, resolved in tops:
            saddle = refine_band_maximum(opt.refine, self.counted, self.kind, source, index,
                                         self.refine_settings, report, tag=label)
            row = dict(image=int(index), method=saddle.method, energy_eV=saddle.energy_eV,
                       fmax=saddle.fmax, curvature_eV_A2=saddle.curvature_eV_A2,
                       converged=saddle.converged, resolved=resolved, saddle=None,
                       reason="")
            cycle["candidates"].append(row)
            if not saddle.converged or not saddle.curvature_eV_A2 < 0.0:
                row["reason"] = saddle.reason or "no negative curvature"
                continue
            row.update(admitted(self.graph, self.objective, self.kind, saddle, dict(
                cycle=cycle["cycle"], pair=[a, b], image=int(index)),
                opt.descent_settings))
        cycle["force_calls"] = self.counted.calls - calls
        cycle["verdicts"] = [(v.id, v.severity.name) for v in report.verdicts
                             if v.severity >= Severity.WARN]

    def _band_maxima(self, cycle: dict, label: str, report: GuardReport) -> list:
        """The band of ``cycle`` run: ``(band, image, whether a finer band)`` of
        each maximum to refine; none when one of them is an intermediate."""
        opt, objective, counted, kind = self.options, self.objective, self.counted, self.kind
        a, b = cycle["pair"]
        xa_stored = self.graph.minima[a].x
        ends = (objective.structure(xa_stored),
                objective.structure(self.onto(xa_stored, self.graph.minima[b].x)))
        b_aligned, xa, xb = aligned_endpoints(objective, kind, *ends)
        images, string_record, start_record = starting_images(
            objective, counted, kind, ends[0], b_aligned, xa, xb, opt.settings,
            interpolation=cycle["interpolation"], tag=label)
        band, record, frames = relaxed_band(
            objective, counted, kind, xa, xb, images, opt.settings, report,
            tag=label, interpolation=cycle["interpolation"], string_record=string_record,
            start_record=start_record)
        cycle["band"] = {k: record[k] for k in (
            "converged", "steps", "force_calls", "climbing_index", "climb_stopped", "maxima",
            "energies_eV", "forward_barrier_eV")}
        if self.workdir is not None:
            cycle["band"]["images"] = written_band(self.workdir, self.tag, cycle["cycle"],
                                                   frames)
        maxima, cycle["rests"] = sorted_maxima(
            self.graph, objective, counted, kind, band.images,
            record["maxima"][:opt.max_candidates])
        if cycle["rests"]:
            # every way from a to b along this band leads through them: the bands to
            # them show the other maxima better, and a second one from a to b nothing
            while self.graph.attempts(a, b) < opt.max_attempts:
                self.graph.record_attempt(a, b)
            return []
        tops = [(band, index, False) for index in maxima]
        top, peak, cycle["band"]["resolution"], _ = resolved_top(
            objective, counted, kind, ends[0], b_aligned, band, record["peak_index"],
            opt.settings, report, max_bands=opt.max_bands, tag=label)
        if top is not band:              # the highest one, or one the band did not show
            tops[:1] = [(top, peak, True)]
        return tops

    def artifact(self, *, final: bool = False) -> dict:
        """The artifact as it stands, written; with ``final``, the chain
        verified and judged."""
        graph, opt = self.graph, self.options
        report = GuardReport(f"{self.tag} connected path")
        path = graph.path(self.start, self.end)
        exhausted = None                    # no pair left that may give a lower route
        if path is not None and opt.lower_routes:
            exhausted = graph.next_pair(
                self.start, self.end,
                path.highest_saddle_eV - opt.lower_tolerance_eV) is None
        chain, stopped = path.to_dict() if path else None, None
        if final:
            report.add(_joined_verdict(self, path is not None))
            if path is not None:
                chain["saddle_checks"] = _checked_saddles(self, path, chain, report)
                _judge_chain(self, path, chain, report)
            else:
                stopped = ("max_cycles" if graph.next_pair(self.start, self.end) is not None
                           else "no pair left to try")
            report.add(_lowest_verdict(self, exhausted))
        artifact = artifact_record(
            KIND, self.tag, self.objective, self.kind, self.args, report,
            complete=bool(final), stopped=stopped,
            endpoints=dict(initial=self.start, final=self.end),
            chain=chain, lower_routes_exhausted=exhausted,
            database=graph.to_dict(), cycles=self.cycles, exploration=self.exploration,
            force_calls=int(sum(c.get("force_calls", 0)
                                for c in [*self.cycles, *self.exploration])))
        frames = database_frames(self.objective, graph)
        if path is not None:
            frames["path"] = self._chain_frames(path)
        if not frames["saddles"]:
            frames.pop("saddles")
        artifact = write_artifact(artifact, self.workdir, self.tag, frames,
                                  preserve=not self.written)
        self.written = True
        artifact["atoms"] = frames.get("path")
        artifact["graph"] = graph
        return artifact

    def _chain_frames(self, path) -> list:
        """The chain's structures, each relabeled onto the one before it, so
        that the chain reads as one trajectory even where like atoms traded
        places."""
        graph = self.graph
        xs = [graph.minima[path.minima[0]].x]
        for s, m in zip(path.saddles, path.minima[1:]):
            for x in (graph.saddles[s].x, graph.minima[m].x):
                xs.append(self.onto(xs[-1], x))
        return [self.objective.structure(x, info=dict(energy_eV=e))
                for x, e in zip(xs, path.energies_eV)]


def connected_path(initial: Atoms, final: Atoms, calculator: Calculator | None = None,
                   *, active: Iterable[int] | None = None, rigid: str = "auto",
                   settings: NEBSettings = NEBSettings(), interpolation: str = "idpp",
                   relabel: str | bool | Sequence = "auto", refine: str = "dimer",
                   refine_settings: Any = None, max_cycles: int = 10,
                   max_attempts: int = 2, max_candidates: int = 4,
                   max_bands: int = MAX_BANDS, tolerance_A: float = MATCH_TOLERANCE_A,
                   minima: Sequence[Atoms] = (), explore: int = 0,
                   explore_atoms: Iterable[int] | None = None,
                   explore_settings: ARTnSettings | None = None,
                   explore_design: str = "random", lower_routes: bool = False,
                   lower_tolerance_eV: float = 1.0e-3,
                   permutation_invariant: bool = False, identity: str = "positions",
                   seed: int = 0, verify: bool = True, true_saddle: bool = True,
                   delta_A: float = 0.01, floor_meV: float = IMAGINARY_FLOOR_MEV,
                   descent_settings: FollowingSettings | None = None,
                   workdir: str | Path | None = None, tag: str = "connected",
                   resume: bool = False,
                   options: ConnectedPathSettings | None = None) -> ConnectedPathArtifact:
    """The chain of saddles and minima joining ``initial`` to ``final``.

    ``initial`` and ``final`` are minima of the same atoms, as for
    :func:`minimum_energy_path`.  ``minima`` are more structures of these atoms
    to start the database with, taken to be minima (relax them first).
    The settings, from ``settings`` to ``descent_settings``, are those of
    :class:`~.path_settings.ConnectedPathSettings`, which says what each does;
    ``options`` gives them as one such record.

    ``resume`` continues from the artifact
    under ``workdir``. Each cycle's relaxed band is written there too, all its
    images in one ``<tag>_cycle<n>_band.extxyz``, named in the cycle record
    (``band["images"]``). Every descent from a saddle ends on a true minimum: a
    stationary point with a negative curvature, such as the eclipsed
    conformer a descent that kept the saddle's mirror plane stops on, is left
    along it.

    Returns the artifact. ``chain`` holds the chain (minimum and saddle indices,
    energies, per-step barriers, the rate-limiting step); ``database`` holds
    every minimum and saddle found; ``cycles`` holds what each band and
    candidate gave. The structures are ``"atoms"`` (the chain: minimum,
    saddle, minimum, ...), and ``minima`` and ``saddles`` in the files.
    """
    if resume and workdir is None:
        raise ValueError("resume needs the workdir of the run to continue")
    opt = settings_from(ConnectedPathSettings, options, dict(
        settings=settings, interpolation=interpolation, relabel=relabel, refine=refine,
        refine_settings=refine_settings, max_cycles=max_cycles, max_attempts=max_attempts,
        max_candidates=max_candidates, max_bands=max_bands, tolerance_A=tolerance_A,
        explore=explore, explore_atoms=explore_atoms, explore_settings=explore_settings,
        explore_design=explore_design, lower_routes=lower_routes,
        lower_tolerance_eV=lower_tolerance_eV, permutation_invariant=permutation_invariant,
        identity=identity, seed=seed, verify=verify, true_saddle=true_saddle,
        delta_A=delta_A, floor_meV=floor_meV, descent_settings=descent_settings))
    search = _Search(initial, final, calculator, active, rigid, minima, opt,
                     workdir, tag, resume)
    for _ in range(opt.max_cycles):
        cycle = search.next_cycle()
        if cycle is None:
            break
        search.run(cycle)
        search.artifact()
    return search.artifact(final=True)


def _joined_verdict(search: _Search, joined: bool) -> Verdict:
    graph = search.graph
    return Verdict(
        "connected_path.endpoints_connected",
        Severity.PASS if joined else Severity.FAIL,
        "a chain of saddles joins the endpoints", float(joined), "1",
        f"{search.tag}: {len(graph.minima)} minima, {len(graph.saddles)} saddles, "
        f"{len(search.cycles)} bands",
        interpretation="" if joined else
        "Every pair the next-pair choice reached was tried and none closed "
        "the gap, or max_cycles ran out. Resume with more cycles or "
        "attempts, more images per band, or a different interpolation.")


def _checked_saddles(search: _Search, path, chain: dict, report: GuardReport) -> list:
    """The record of each saddle of the chain, its imaginary modes counted if
    asked.  One moved off an extra mode replaces the saddle in the database and
    in ``chain``; what else is wrong with one goes into ``report``."""
    opt, graph, checks = search.options, search.graph, []
    common = dict(delta_A=opt.delta_A, floor_meV=opt.floor_meV)
    for k, s in enumerate(path.saddles):
        node, label = graph.saddles[s], f"{search.tag} saddle {s}"
        check = dict(saddle=s, energy_eV=node.energy_eV)
        checks.append(check)
        if not opt.verify:
            continue
        if opt.true_saddle:
            moved, found, sub = first_order_saddle(
                search.objective, SaddleResult(
                    method=node.record.get("method", "saddle"), x=node.x,
                    energy_eV=node.energy_eV, forces=np.zeros_like(node.x),
                    curvature_eV_A2=float("nan"), mode=np.zeros_like(node.x),
                    converged=True, steps=0, force_calls=0),
                search.kind, label=label, settings_fmax=0.005, **common)
            if moved.escaped_modes:
                # the same step's saddle in another rotamer, no higher
                node.x, node.energy_eV = moved.x, moved.energy_eV
                chain["energies_eV"][2 * k + 1] = float(moved.energy_eV)
                check.update(energy_eV=moved.energy_eV, escaped_modes=moved.escaped_modes)
        else:
            sub = GuardReport(label)
            found = verified_order(search.objective, node.x, expected_order=1,
                                   rigid=search.kind, label=label, report=sub, **common)
        check.update(order=found["order"], imaginary_meV=found["imaginary_meV"],
                     imaginary_wavenumber_cm1=found["imaginary_wavenumber_cm1"],
                     trusted=sub.trusted)
        # what else is wrong with a saddle is wrong with the chain
        for v in sub.verdicts:
            if v.severity >= Severity.FAIL and v.id != "transition.stationary_order":
                report.add(v)
    return checks


def _judge_chain(search: _Search, path, chain: dict, report: GuardReport) -> None:
    """The verdicts on the order of the chain's saddles and on its wells."""
    if search.options.verify:
        wrong = [c["saddle"] for c in chain["saddle_checks"] if c["order"] != 1]
        report.add(Verdict(
            "connected_path.saddles_first_order",
            Severity.PASS if not wrong else Severity.FAIL,
            "every saddle on the chain has exactly one imaginary mode",
            float(len(wrong)), "0", f"{search.tag}: saddles with another order {wrong}",
            interpretation="" if not wrong else
            "The Lanczos curvature that admitted it was not the whole "
            "Hessian's answer. That step's barrier is not a first-order "
            "saddle's; refine it with eigenvector following."))
    else:
        report.add(Verdict(
            "connected_path.saddles_first_order", Severity.INFO,
            "the saddles' order was judged only by the search's curvature",
            float(len(path.saddles)), "verify=True for the vibrational count",
            search.tag, blind_to="a second negative curvature"))
    sinks = path.intermediates_below_endpoints
    report.add(Verdict(
        "connected_path.intermediate_below_endpoints", Severity.INFO,
        "intermediates lower than both endpoints are named", float(len(sinks)),
        "none for a single uphill or downhill sequence",
        f"{search.tag}: minima {sinks}",
        interpretation="" if not sinks else
        "The chain falls into a well on the way. A rate out of that well "
        "is measured from it, not from the initial state."))


def _lowest_verdict(search: _Search, exhausted: bool | None) -> Verdict:
    searched, known = [], len(search.graph.minima)
    if search.exploration:
        searched.append(f"{len(search.exploration)} ARTn searches from the endpoints")
    if search.options.lower_routes:
        lower = sum(1 for c in search.cycles if c.get("purpose") == "lower")
        searched.append(f"{lower} bands looking for a lower route"
                        + (", stopped with pairs untried" if exhausted is False else ""))
    return Verdict(
        "connected_path.lowest_not_guaranteed", Severity.INFO,
        "the chain is the lowest among the minima found",
        float(known), "a lower route may pass minima never visited",
        f"{search.tag}: {known} minima known"
        + (f"; {'; '.join(searched)}" if searched else ""),
        blind_to="mechanisms whose minima neither the bands nor the "
                 "exploration came near; barrierless steps, which a band "
                 "without an interior maximum cannot join")


def barrier_between(initial: Atoms, final: Atoms, calculator: Calculator, *,
                    active: Iterable[int] | None = None, rigid: str = "auto",
                    settings: NEBSettings | None = None, refine: str | None = "dimer",
                    connect: bool = False, max_cycles: int = 10,
                    max_bands: int = MAX_BANDS, identity: str = "positions",
                    delta_A: float = 0.01, floor_meV: float = IMAGINARY_FLOOR_MEV,
                    descent_settings: FollowingSettings | None = None,
                    tag: str = "step") -> StepRecord:
    """The barrier of the step from ``initial`` to ``final``, from one band or,
    with ``connect``, from the chain of steps through its intermediates.

    One climbing-image band runs first (:func:`minimum_energy_path`). It is
    *elementary* when ``refine`` refined its top to a saddle that descends to
    both endpoints. Then the barrier is that saddle's height above
    ``initial``. Otherwise the band has passed an intermediate, or its top is
    another event's saddle. Without ``connect`` the barrier is the band's
    highest image, the bands between two of its images included. With a climbing image that is the highest saddle the band
    crosses, though the step it belongs to and the intermediates are unknown.
    Without a climbing image it lies below that saddle (by 0.18 eV for three
    images on Muller-Brown; ``examples/transitions/band_top_vs_chain.py``).
    With ``connect``, :func:`connected_path`
    joins the endpoints, and the barrier is the chain's highest saddle above
    ``initial``. ``ts_atoms`` is then the saddle of the rate-limiting step.
    ``active``, ``rigid``, ``max_bands`` and ``descent_settings`` are as for
    :func:`minimum_energy_path`; ``identity`` is how minima are compared, in the band's descent check and
    in the chain (:func:`connected_path`).

    With an end reached by symmetry the barrier is the saddle's too, though the step is not
    called elementary.

    Returns ``trusted``, ``failure``, ``failed_checks`` and the force calls
    (:mod:`~.path_record`) of what the barrier is that of, ``path`` (the band's artifact), ``chain`` (the connected path's
    artifact, or ``None``), ``barrier_eV``, ``ts_atoms``, ``elementary``,
    ``connected`` (a chain joined the endpoints), ``converged`` (the band
    converged), ``steps`` (the chain's per-step records, ``[]`` otherwise) and
    ``intermediates_below_endpoints`` (the chain's minima lower than both
    endpoints, from which the climb is larger than ``barrier_eV``).
    """
    settings = settings or NEBSettings()
    path = minimum_energy_path(initial, final, calculator, active=active, rigid=rigid,
                               settings=settings, refine=refine, identity=identity,
                               max_bands=max_bands, delta_A=delta_A,
                               floor_meV=floor_meV, descent_settings=descent_settings, tag=tag)
    band = path["band"]
    reached = {side.get("reached") for side in (path.get("descent") or {}).values()}
    elementary = refine is not None and reached == {"initial", "final"}
    out = dict(path=path, chain=None, elementary=elementary, connected=False,
               converged=bool(band["converged"]), steps=[],
               intermediates_below_endpoints=[], **judged(path), **counted_calls(**calls_by_part(path)))
    if refine is None:                            # nothing says that the top is a saddle
        out.update(trusted=False, failure=out["failure"] or "needs_saddle")
    if elementary or out["trusted"]:
        out.update(ts_atoms=path["atoms"].copy(),
                   barrier_eV=float(path["initial_barrier_eV"]))
    else:
        out.update(_highest_image(path))
    if elementary or not connect:
        return out
    chain = connected_path(initial, final, calculator, active=active, rigid=rigid,
                           settings=settings,
                           refine=refine or "dimer", max_cycles=max_cycles,
                           max_bands=max_bands, identity=identity, delta_A=delta_A,
                           floor_meV=floor_meV, descent_settings=descent_settings,
                           tag=f"{tag} connected")
    parts = calls_by_part(path)
    out.update(chain=chain, **counted_calls(
        search=parts["search"] + chain["force_calls"], verification=parts["verification"]))
    record = chain.get("chain")
    if record is None:
        return out
    frames = chain["atoms"]
    out.update(connected=True, barrier_eV=float(record["overall_barrier_eV"]),
               ts_atoms=frames[2 * record["rate_limiting_step"] + 1].copy(),
               steps=record["steps"],
               intermediates_below_endpoints=record["intermediates_below_endpoints"],
               **judged(chain))
    return out


def _highest_image(path: PathArtifact) -> dict:
    """``ts_atoms`` and ``barrier_eV`` of a band without a saddle between its ends, the bands
    between two of its images included."""
    band = path["band"]
    out = dict(ts_atoms=path["images"][band["peak_index"]].copy(),
               barrier_eV=float(band["forward_barrier_eV"]))
    finer = band.get("resolution")
    if finer and finer["used"] and finer["forward_barrier_eV"] > out["barrier_eV"]:
        images = path["resolved_images"]
        highest = max(images[1:-1], key=lambda a: a.info["energy_eV"])
        if highest.info["energy_eV"] >= finer["top_eV"]:
            out.update(ts_atoms=highest.copy(), barrier_eV=finer["forward_barrier_eV"])
    return out
