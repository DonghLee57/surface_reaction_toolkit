"""The bands of a network converged again with an accurate calculator.

A network is explored with a fast potential; the barriers to report come from a better one.
:func:`refine_network_bands` takes the bands that :func:`~.compute_surface.explore_network`
returned, or that :func:`~.checkpoints.read_bands` finds in its ``workdir``, and hands each
elementary one to :func:`srxnkit.atoms.refine_barrier_with_calculator`: both ends relaxed and
the saddle followed from where it was, without a band.  The states and levels of the network
stay those of the fast potential.

Needs ASE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..atoms.path_record import calls_by_part, counted_calls, judged, sides_of
from ..graphs.bonds import molecule_bonds
from ..graphs.elements import is_metal
from ..numerics import calculator_workers, parallel_map
from ..saddles import FollowingSettings
from ..validation.provenance import calculator_record
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import BandsArtifact
from .checkpoints import Checkpoints, failure_verdict, resume_verdict
from .compute_shared import ERROR

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from ase.calculators.calculator import Calculator

    from ..atoms import MLIPHandle
    from ..saddles import EigenvectorFollowingSettings
    from .artifact_types import BandRecord

__all__ = ["refine_network_bands"]


def refine_network_bands(bands: Mapping[tuple[str, str], BandRecord],
                         calculator: Calculator | MLIPHandle, *,
                         fast_calculator: Calculator | MLIPHandle | None = None,
                         edges: Iterable[tuple[str, str]] | None = None,
                         identity: str = "bond_graph",
                         settings: EigenvectorFollowingSettings | None = None,
                         relax_settings: FollowingSettings = FollowingSettings(),
                         descent_settings: FollowingSettings | None = None,
                         tag: str = "network refined", n_workers: int = 1,
                         workdir: str | Path | None = None,
                         resume: bool = False) -> BandsArtifact:
    """Each elementary band of ``bands``, ``{(source, target): record}``, with ``calculator``.

    ``edges`` -- only these pairs.  ``fast_calculator`` gives the Hessian the saddle search
    begins with; without it the accurate one computes it.  ``identity``, ``settings``,
    ``relax_settings`` and ``descent_settings`` are those of :func:`~srxnkit.atoms.refine_barrier_with_calculator`.
    ``n_workers``, ``workdir`` and ``resume`` are as in
    :func:`~.compute_surface.network_bands`; the folder may be the same one.

    Returns ``bands`` with the same keys and the guards.  A record has the refined barrier,
    the ``fast_barrier_eV`` before, ``saddle_moved_A``, and ``ends_kept``: whether both ends
    kept the bonds of the adsorbate, without which the barrier is of another step.  A band that is not one
    elementary step is not refined, and ``network.refined_steps`` names it."""
    calculator = getattr(calculator, "calculator", calculator)
    fast = getattr(fast_calculator, "calculator", fast_calculator)
    chosen = dict(bands) if edges is None else {pair: bands[pair] for pair in map(tuple, edges)}
    wanted = {pair: b for pair, b in chosen.items() if b["computed"] and b["elementary"]}
    n = calculator_workers(calculator, n_workers)
    if n > 1 and fast is not None:
        n = calculator_workers(fast, n)
    saved = Checkpoints(workdir, resume)
    found = parallel_map(_refined, list(wanted.items()), calculator, fast,
                         dict(identity=identity, settings=settings,
                              relax_settings=relax_settings,
                              descent_settings=descent_settings), saved, tag, n_workers=n)
    report = GuardReport(tag)
    for one in found:
        report.verdicts += one["verdicts"]
    records = [one["record"] for one in found]
    left = [b["edge"] for pair, b in chosen.items() if pair not in wanted]
    report.add(Verdict(
        "network.refined_steps", Severity.WARN if left else Severity.PASS,
        f"{len(wanted)} of {len(chosen)} bands are elementary steps to refine", float(len(left)),
        "0 left as they were", f"not refined: {left}" if left else "",
        interpretation="" if not left else
        "Their band found no saddle that descends to both ends, so there is none to follow; "
        "connect_intermediates=True finds the steps they are made of."))
    report.add(failure_verdict({r["edge"]: r["error"] for r in records if "error" in r},
                               len(records), "refined steps"))
    if resume:
        report.add(resume_verdict([(r["edge"], one) for r, one in zip(records, found)],
                                  "refined steps"))
    return dict(bands=dict(zip(wanted, records)), guards=report)


def _refined(calculator, fast, options, saved, tag, item) -> dict:
    """The ``record`` of one band and its ``verdicts``."""
    pair, band = item
    got = saved.computed(
        "refined", pair, band["edge"], calculator,
        [band["initial"], band["saddle"], band["final"], options, calculator_record(fast)],
        lambda: _computed(calculator, fast, options, tag, band),
        structures=lambda r: {k: r["record"][k] for k in ("images", "saddle")})
    if "error" in got:
        return dict(got, verdicts=[], record=dict(
            edge=band["edge"], family=band["family"], computed=False, error=got["error"], **ERROR))
    return got


def _bonds_that_react(atoms, band) -> set:
    """The bonds of ``atoms`` but those within the slab, or between two metals, which a
    small shift of the lattice makes and breaks."""
    outside = set(band.get("adsorbate_atoms", range(len(atoms))))
    metal = [is_metal(s) for s in atoms.get_chemical_symbols()]
    return {(i, j) for i, j in molecule_bonds(atoms)
            if (i in outside or j in outside) and not (metal[i] and metal[j])}


def _computed(calculator, fast, options, tag, band) -> dict:
    from ..atoms import refine_barrier_with_calculator
    name = band["edge"]
    step = dict(atoms=band["saddle"], images=[band["initial"], band["saddle"], band["final"]],
                initial_barrier_eV=band["barrier_eV"],
                final_barrier_eV=band["barrier_eV"] - band["reaction_energy_eV"])
    got = refine_barrier_with_calculator(step, calculator, fast_calculator=fast,
                                         tag=f"{tag} {name}", **options)
    report = GuardReport(name).absorb(got, name)
    images = [a.copy() for a in got["images"]]
    changed = [side for side, before, after in (("initial", band["initial"], images[0]),
                                                ("final", band["final"], images[-1]))
               if _bonds_that_react(before, band) != _bonds_that_react(after, band)]
    report.add(Verdict(
        "network.refined_ends", Severity.FAIL if changed else Severity.PASS,
        "both ends keep their bonds with the accurate calculator", float(len(changed)),
        "0 ends with other bonds", f"{name}: {', '.join(changed)}" if changed else name,
        interpretation="" if not changed else
        "The state of the fast potential is no minimum of the accurate one: this is the "
        "barrier of another step."))
    energies = got["endpoint_energies_eV"]
    reached = {side.get("reached") for side in (got["descent"] or {}).values()}
    record = {k: band[k] for k in ("edge", "family", "label", "paths", "gas_exchanged",
                                   "molecules_in", "molecules_out", "adsorbate_atoms") if k in band}
    spent, parts = got["comparison"]["force_calls"], calls_by_part(got)
    record.update(judged(got), **sides_of(got),
                  **counted_calls(spent["initial"] + spent["final"], **parts))
    if changed:
        record.update(trusted=False, failure="other_step", failed_checks=sorted(
            {*record["failed_checks"], "network.refined_ends"}))
    record.update(computed=True, barrier_eV=float(got["initial_barrier_eV"]),
                  reaction_energy_eV=float(energies["final"] - energies["initial"]),
                  elementary=reached == {"initial", "final"},
                  converged=bool(got["saddle"]["converged"]),
                  fast_barrier_eV=band["barrier_eV"],
                  saddle_moved_A=got["comparison"]["saddle_moved_A"], ends_kept=not changed,
                  initial=images[0], saddle=images[1], final=images[2], images=images)
    return dict(record=record, verdicts=report.verdicts)
