"""What computing a network on a surface and in the gas have in common.

:func:`edge_bands` runs a band on each edge that wants one, :func:`explored`
puts the stages one after the other, and :func:`artn_saddles` with
:func:`artn_coverage` asks what the families did not generate.  How a state
is relaxed and how the two ends of a step are built is what differs: that is
in :mod:`.compute_surface` and :mod:`.compute_gas`, passed in here as functions.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..atoms import relax_to_minimum, spin_coverage
from ..atoms.path_record import (
    counted_calls,
    ends_alike,
    failed_checks,
    judged,
    sides_of,
)
from ..numerics import calculator_parallel_safe, calculator_workers, parallel_map
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import BandsArtifact, NetworkArtifact
from .checkpoints import Checkpoints, failure_verdict, resume_verdict
from .enumeration import prune

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..paths.neb import NEBSettings
    from ..reactions import NetworkState
    from ..saddles.artn import ARTnSettings
    from ..saddles.following import FollowingSettings
    from .enumeration import ReactionNetwork

__all__ = [
    "BandEnds",
    "artn_coverage",
    "artn_saddles",
    "atom_subset",
    "edge_bands",
    "explored",
    "piece_state",
    "relaxed_copy",
    "spin_verdicts",
]


def piece_state(state: NetworkState, piece: Iterable[int]) -> NetworkState:
    """Subgraph of ``state`` keeping only the atom ids in ``piece``."""
    keep = set(piece)
    return state.edit(remove=[i for i, _ in state.atoms if i not in keep])


def atom_subset(atoms: Atoms, ids: Iterable[int], keep: Iterable[int]) -> tuple:
    """Isolated, unconstrained copy of ``atoms`` restricted to ``keep`` ids."""
    id_list = list(ids)
    kept = set(keep)
    rows = [k for k, i in enumerate(id_list) if i in kept]
    sub = atoms[rows]
    sub.set_constraint()
    sub.set_pbc(False)
    sub.set_cell(None)
    return sub, [id_list[k] for k in rows]


@dataclass
class BandEnds:
    """The relaxed ends of one step's band.

    ``separated_eV`` -- the energy of the reactants apart, when ``initial`` is
    a complex of them; ``record`` -- what else the band's record says of the
    step; ``force_calls`` -- of the relaxation of both; ``failed_checks`` -- of an end that was
    relaxed before; ``no_rate`` -- the verdict to give instead of a rate, for a step
    whose rate needs the entropy of molecules it joins or separates."""

    initial: object
    final: object
    initial_energy_eV: float
    final_energy_eV: float
    separated_eV: float | None = None
    record: dict = field(default_factory=dict)
    no_rate: Verdict | None = None
    force_calls: int = 0
    failed_checks: list = field(default_factory=list)


def relaxed_copy(atoms: Atoms, calculator: Calculator, settings: FollowingSettings,
                 tag: str) -> tuple:
    """``(atoms, energy, run)`` of a copy relaxed to a minimum."""
    run = relax_to_minimum(atoms.copy(), calculator, settings=settings, verify=False,
                           tag=tag)
    out = run["atoms"]
    out.calc = calculator
    return out, float(run["energy_eV"]), run


def own_calculator(calculator: Calculator, n_workers: int) -> object:
    """What this process calculates with before it hands ``calculator`` to
    others: a copy of it, since many (ASE's EMT) no longer pickle once used;
    ``calculator`` itself when it stays in this process."""
    shared = n_workers > 1 and calculator_parallel_safe(calculator)
    return deepcopy(calculator) if shared else calculator


def spin_verdicts(network: ReactionNetwork, calculator: Calculator,
                  edges: Iterable | None = None) -> list:
    """``mlip.spin_coverage`` (:func:`~srxnkit.atoms.spin_coverage`) of ``edges`` (default:
    all) that make radicals or change the O2 in the gas, a triplet; none without such."""
    def oxygen(key):
        return network.states[key].gas_dict.get("O2", 0)

    steps = [f"{network.names[e.source]}->{network.names[e.target]} ({e.family})"
             for e in (network.edges if edges is None else edges)
             if e.open_shell or oxygen(e.source) != oxygen(e.target)]
    return [spin_coverage(calculator, steps)] if steps else []


def edge_bands(network: ReactionNetwork, states: dict, ends: Callable,
               calculator: Calculator, *, edges: Iterable | None = None,
               families: Iterable[str] | None = None,
               neb_settings: NEBSettings | None = None, refine: str | None = "dimer",
               connect_intermediates: bool = False, identity: str = "positions",
               descent_settings: FollowingSettings | None = None,
               rate: Callable | None = None, inputs: object = None,
               saved: Checkpoints = Checkpoints(),
               tag: str = "network", n_workers: int = 1) -> BandsArtifact:
    """A band on each of ``edges`` (default: all of ``network``) of
    ``families`` (default: all) whose two states survived relaxation; an edge
    and its reverse are one band.

    ``ends(edge, source, move, name, report)`` builds and relaxes the two
    ends -- ``source`` the :class:`RealizedState`, ``move`` one of
    ``network.moves`` -- as :class:`BandEnds`, or returns a dict saying why
    there are none, with the ``force_calls`` of looking.  ``connect_intermediates``, ``identity``, ``descent_settings`` and
    ``rate`` are as in :func:`.compute_surface.network_bands`.  ``saved`` keeps each band when it is done
    (:mod:`.checkpoints`), ``inputs`` being what the ends depend on beside the source's
    structure.  An edge that raises has no band but its ``error``, and the others go on.
    ``n_workers`` processes share out the edges (:mod:`srxnkit.numerics.parallel`), each with a copy of the
    calculator, or one if it cannot be copied to them
    (:func:`~srxnkit.numerics.calculator_workers`).  Returns ``bands`` by ``(source, target)`` and the guards.
    """
    from ..paths import NEBSettings
    wanted: dict = {}
    for e in edges if edges is not None else network.edges:
        pair = (e.source, e.target)
        if (families is not None and e.family not in families) or pair in wanted \
                or pair[::-1] in wanted:
            continue
        wanted[pair] = e
    wanted = {pair: e for pair, e in wanted.items()
              if all(k in states and states[k].survived for k in pair)}
    band = dict(settings=neb_settings or NEBSettings(), refine=refine,
                connect=connect_intermediates, identity=identity,
                descent_settings=descent_settings)
    found = parallel_map(_edge_band, list(wanted.values()), network, states, ends, calculator,
                         band, rate, inputs, saved, tag,
                         n_workers=calculator_workers(calculator, n_workers))
    report = GuardReport(f"{tag} bands")
    report.extend(spin_verdicts(network, calculator, wanted.values()))
    for one in found:
        report.verdicts += one["verdicts"]
    records = [one["record"] for one in found]
    report.add(failure_verdict({r["edge"]: r["error"] for r in records if "error" in r},
                               len(records), "bands"))
    if saved.resume:
        report.add(resume_verdict([(r["edge"], one) for r, one in zip(records, found)],
                                  "bands"))
    return dict(bands=dict(zip(wanted, records)), guards=report)


#: of a step that an exception stopped
ERROR = dict(trusted=False, failure="calculator_error", failed_checks=[])


def _no_band(name, e, failure, calls, more, report) -> dict:
    """What is said of a step whose ends leave nothing to run a band between."""
    return dict(verdicts=report.verdicts, record=dict(
        edge=name, family=e.family, computed=False, trusted=False, failure=failure,
        failed_checks=failed_checks(report.verdicts), **counted_calls(calls), **more))


def _edge_band(network, states, ends, calculator, band, rate, inputs, saved, tag, e) -> dict:
    """The ``record`` of one edge in :func:`edge_bands` and its ``verdicts``."""
    name = f"{network.names[e.source]}->{network.names[e.target]}"
    move = network.moves(e.source, e.target)[0]
    got = saved.computed(
        "bands", (e.source, e.target), name, calculator,
        [states[e.source].atoms, e.family, *(sorted(s.bonds) for s in move[2:4]), band, rate,
         inputs],
        lambda: _computed_band(states, ends, calculator, band, rate, tag, name, e, move),
        structures=lambda result: {k: result["record"][k] for k in ("images", "saddle")
                                   if k in result["record"]})
    if "error" in got:
        return dict(got, verdicts=[], record=dict(edge=name, family=e.family, computed=False,
                                                  error=got["error"], **ERROR))
    return got


def _computed_band(states, ends, calculator, band, rate, tag, name, e, move) -> dict:
    from ..atoms import barrier_between
    report = GuardReport(f"{tag} bands")
    two = ends(e, states[e.source], move, name, report)
    if not isinstance(two, BandEnds):
        more = dict(two)
        return _no_band(name, e, "other_step", more.pop("force_calls", 0), more, report)
    if ends_alike(two.initial, two.final):
        return _no_band(name, e, "same_minimum", two.force_calls, {}, report)
    before = [*two.failed_checks, *failed_checks(report.verdicts)]
    step = barrier_between(two.initial, two.final, calculator, tag=f"{tag} {name}", **band)
    report.absorb(step["path"], name)
    if step["connected"]:
        # the barrier is the chain's, whose own verdicts say that it joins the ends
        for v in report.verdicts:
            if v.id == "transition.connects_endpoints" and not v.ok:
                v.severity, v.interpretation = Severity.INFO, (
                    "The band alone did not join the ends; the barrier is that of the chain "
                    "of steps that does.")
        report.absorb(step["chain"], f"{name} connected")
    barrier, parts = step["barrier_eV"], {**step["force_calls_by_part"],
                                          "relaxation": two.force_calls}
    said = {k: step[k] for k in ("trusted", "failure", "failed_checks")} if not before else \
        judged(step["chain"] if step["connected"] else step["path"], before)
    record = dict(edge=name, family=e.family, label=move[1], computed=True,
                  barrier_eV=barrier,
                  reaction_energy_eV=two.final_energy_eV - two.initial_energy_eV,
                  elementary=step["elementary"], converged=step["converged"],
                  **said, **counted_calls(**parts), **sides_of(step["path"]),
                  paths=e.paths, initial=two.initial.copy(), saddle=step["ts_atoms"].copy(),
                  final=two.final.copy(),
                  images=[a.copy() for a in (step["chain"]["atoms"] if step["connected"]
                                             else step["path"]["images"])], **two.record)
    if two.separated_eV is not None:
        binding = two.initial_energy_eV - two.separated_eV
        record.update(barrier_from_separated_eV=barrier + binding,
                      complex_binding_eV=binding)
    if rate is not None and two.no_rate is not None:
        report.add(two.no_rate)
    elif rate is not None and step["elementary"]:
        got = rate(two.initial, step["ts_atoms"], two.final, calculator,
                   tag=f"{tag} {name} rate")
        report.absorb(got, f"{name} rate")
        record["rate"] = got["model"]
    elif rate is not None:
        report.add(Verdict(
            "network.rate_of_elementary_step", Severity.INFO,
            "a rate is computed for elementary steps", None,
            "a saddle that descends to both ends",
            f"{name}: the band is not one elementary step between these ends; barrier only"))
    if step["chain"] is not None:
        record.update(connected=step["connected"], steps=step["steps"],
                      intermediates_below_endpoints=step["intermediates_below_endpoints"])
    return dict(record=record, verdicts=report.verdicts)


def explored(network: ReactionNetwork, realize: Callable, bands: Callable | None,
             artn: Callable, *, max_step_eV: float, max_level_eV: float | None,
             artn_states: Iterable[str] = (), tag: str = "network") -> NetworkArtifact:
    """The stages in order: ``realize()``, pruning on its levels,
    ``bands(kept, realized)`` on the kept edges (``None``: none), and
    ``artn(realized, key)`` from each of ``artn_states``; one that raises leaves its
    ``error``.  Every intermediate result and one guard report."""
    report = GuardReport(f"{tag} reaction network")
    report.extend(network.verdicts)
    real = realize()
    report.extend(real["guards"].verdicts)
    kept = prune(network, real["levels_eV"], max_step_eV=max_step_eV,
                 max_level_eV=max_level_eV)
    report.add(kept.verdicts[-1])
    out = dict(network=network, realized=real, pruned=kept, bands=None, artn=[],
               guards=report)
    if bands is not None:
        got = bands(kept, real)
        report.extend(got["guards"].verdicts)
        out["bands"] = got["bands"]
    errors, looked = {}, list(artn_states)
    for key in looked:
        try:
            got = artn(real, key)
        except Exception as err:  # noqa: BLE001 -- whatever a calculator raises; the bands are done
            errors[network.names.get(key, key)] = said = f"{type(err).__name__}: {err}"
            got = dict(minima=[], converged=0, error=said, guards=GuardReport(f"{tag} ARTn"))
        report.extend(got["guards"].verdicts)
        out["artn"].append(got)
    if looked:
        report.add(failure_verdict(errors, len(looked), "ARTn audits"))
    return out


def artn_saddles(atoms: Atoms, calculator: Calculator, *, push: Iterable[int],
                 searches: int, settings: ARTnSettings, displacement_A: float,
                 relax_settings: FollowingSettings, tag: str,
                 seed_offset: int = 0) -> list:
    """ARTn ``searches`` times from ``atoms`` with pushes on ``push``; every
    converged saddle displaced along its mode both ways and relaxed.  One
    record per converged saddle: its ``seed``, ``energy_eV`` and ``ends``
    (``(relaxed atoms, energy)`` for the two descents)."""
    from ..atoms import find_saddle
    out = []
    for n in range(searches):
        seed = seed_offset + n
        art = find_saddle(atoms, calculator, method="artn", push_atoms=push,
                          settings=settings, verify=False, descend=False,
                          seed=seed, tag=f"{tag} artn {seed}")
        if not art["saddle"]["converged"]:
            continue
        saddle = art["atoms"]
        mode = np.asarray(art["saddle"]["mode"], float).reshape(-1, 3)
        active = np.asarray(art["active"], int)
        mode = mode / max(np.linalg.norm(mode, axis=1).max(), 1e-12)
        ends = []
        for sign in (1.0, -1.0):
            start = saddle.copy()
            x = start.get_positions()
            x[active] += sign * displacement_A * mode
            start.set_positions(x)
            relaxed, e, _ = relaxed_copy(start, calculator, relax_settings,
                                         f"{tag} artn {seed} {'+' if sign > 0 else '-'}")
            ends.append((relaxed, e))
        out.append(dict(seed=seed, energy_eV=art["saddle"].get("energy_eV"),
                        ends=ends))
    return out


def artn_coverage(name: str, found: dict, converged: int, searches: int) -> Verdict:
    """``network.artn_coverage`` of the minima ARTn reached from ``name``:
    WARN when one is not a state of the network."""
    if not converged:
        return Verdict(
            "network.artn_coverage", Severity.INFO,
            f"no ARTn search from {name} reached a saddle", 0.0,
            "at least one converged saddle", f"{searches} searches",
            blind_to="everything: the families' coverage was not tested here")
    outside = [m["description"] for m in found.values() if not m["in_network"]]
    return Verdict(
        "network.artn_coverage", Severity.WARN if outside else Severity.PASS,
        f"minima found by ARTn from {name} that the families generate",
        float(len(outside)), "every ARTn minimum is a network state",
        f"not generated: {outside}" if outside
        else f"{len(found)} minima, all in the network",
        interpretation="A reaction the families do not encode connects this "
                       "state to another minimum: add a family, or accept the "
                       "event as outside the mechanism and say so.",
        blind_to="events ARTn did not find from these pushes")
