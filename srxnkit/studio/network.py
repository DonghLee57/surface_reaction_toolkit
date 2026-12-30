"""The steps of a workflow about reaction networks: :func:`reaction_network` generates one
from bonds alone, and :func:`network_barriers` relaxes its states and runs a band on each of
its steps.  They only call :mod:`srxnkit.networks`, as the other tasks
(:mod:`srxnkit.studio.tasks`) call the rest of the library.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ase import Atoms

from ..validation.verdicts import GuardReport, Severity, Verdict
from .files import StepFiles, loaded_calculator

__all__ = ["GeneratedNetwork", "network_barriers", "network_steps", "reaction_network"]


#: steps on a surface that only bring a molecule near: a well, and no barrier to look for
WITHOUT_BARRIER = ("molecular_adsorption", "hydrogen_bond_adsorption")


@dataclass
class GeneratedNetwork:
    """What :func:`network_barriers` goes on with: the ``network``, the structure of its
    ``start``, the ``molecules`` it was made of, the ``structures`` of its states when they
    were built, whether it is of the gas, and the ``normal`` towards the gas."""

    network: Any
    start: Atoms
    molecules: dict
    structures: Mapping | None
    gas: bool
    normal: float


def _generated_network(files: StepFiles, given: Mapping) -> tuple:
    """``(network, structure of its start, molecules by formula)``."""
    from .. import networks
    from ..graphs.roles import attach_roles
    molecules = [files.structure(given[n]) for n in ("molecule", "second_molecule") if n in given]
    families = None if given["families"] == "default" else given["families"]
    shared = dict(families=families, max_depth=given["max_depth"], max_states=given["max_states"])
    if given["mode"] == "gas_phase":
        from ..networks.compute_gas import reactant_structure
        return (networks.gas_phase_network(
            *molecules, allow_radicals=given["include_radicals"],
            divalent=tuple(given.get("divalent", ())), **shared),
            reactant_structure(molecules), dict(enumerate(molecules)))
    slab = files.structure(given["slab"])
    if not given["use_roles"]:
        slab = attach_roles(slab, None)
    center = given.get("center")
    if given["mode"] == "decomposition":
        if center is not None and center.isdecimal():
            center = int(center)
        return networks.decomposition_network(
            slab, center=center, include_radicals=given["include_radicals"], **shared), slab, {}
    molecule = molecules[0]
    shared.update(side=given["side"], reach_A=given.get("reach_A"))
    if given["mode"] == "half_reaction":
        network = networks.half_reaction_network(slab, molecule, group=given["group"], **shared)
    else:
        network = networks.coreactant_network(slab, molecule, center=center or "Al", **shared)
    return network, slab, {molecule.get_chemical_formula(): molecule}


def _normal(given: Mapping) -> float:
    """Which way the gas is."""
    return -1.0 if given["side"] == "bottom" else 1.0


def _state_structures(files: StepFiles, given: Mapping, network: Any, start: Atoms,
                      molecules: dict) -> tuple:
    """Write a structure of each state; ``{key: whether it has the bonds of its state}``,
    and the structures."""
    from ..geometry import network_structures
    built = network_structures(network, start, molecules, normal=_normal(given),
                               n_workers=given["n_workers"])
    frames = []
    for key, made in built.items():
        frame = made["atoms"].copy()
        frame.info.update(state=network.describe(key), depth=network.depth[key])
        frames.append(frame)
    files.output("structures", frames)
    wrong = [f"{network.names[k]}: {m['placement'].detail}" for k, m in built.items()
             if not m["placement"].ok]
    missing = [network.names[k] for k in network.states if k not in built]
    files.report.add(Verdict(
        "network.placements", Severity.WARN if wrong or missing else Severity.PASS,
        "every state has a structure with the bonds of the state",
        float(len(wrong) + len(missing)), "0 without",
        "; ".join([*wrong[:5], *(f"{n}: none built" for n in missing[:5])]),
        blind_to="energies: nothing is relaxed"))
    files.say(f"{len(built)} structures, {len(wrong)} with other bonds")
    return {k: bool(m["placement"].ok) for k, m in built.items()}, built


def reaction_network(files: StepFiles, given: Mapping) -> dict:
    """A network from bonds alone; ``motif`` of a state is what is on the surface then, and
    what the gas gained or lost (:meth:`srxnkit.networks.ReactionNetwork.describe`)."""
    network, start, molecules = _generated_network(files, given)
    files.report.extend(network.verdicts)
    files.say(f"{len(network.states)} states, {len(network.edges)} steps"
              + (", cut off at max_states" if network.truncated else ""))
    files.report.add(Verdict(
        "network.steps", Severity.PASS if network.edges else Severity.WARN,
        "the families of steps apply to these reactants", float(len(network.edges)),
        "1 or more"))
    sound, built = _state_structures(files, given, network, start, molecules) \
        if given["embed_structures"] else ({}, None)
    if not sound:
        files.output("structures", [start])
    reached = {k: next((e.family for e in network.edges if e.target == k
                        and e.source == network.parents.get(k)), None) for k in network.states}
    states = [dict(state=network.names[k], depth=network.depth[k], motif=network.describe(k),
                   reached_by=reached[k], gas=dict(s.gas_dict), sound_structure=sound.get(k))
              for k, s in network.states.items()]
    steps = [dict(source=network.names[e.source], target=network.names[e.target],
                  family=e.family, label=e.label, ways=e.paths, open_shell=e.open_shell)
             for e in network.edges]
    files.rows([{k: r[k] for k in ("state", "depth", "motif", "reached_by")} for r in states])
    files.kept[files.step] = ("reaction_network", dict(
        states=states, steps=steps, made=GeneratedNetwork(
            network, start, molecules, built, given["mode"] == "gas_phase", _normal(given))))
    return dict(mode=given["mode"], states=states, steps=steps, truncated=network.truncated,
                families=dict(Counter(e.family for e in network.edges)))


def _relaxed_states(files: StepFiles, given: Mapping, made: GeneratedNetwork, handle: Any,
                    settings: Any) -> tuple:
    """What :func:`~srxnkit.networks.realize_network` or its counterpart of the gas returns,
    and the molecules with those the steps release."""
    from .. import networks
    network = made.network
    files.say(f"relaxing {len(network.states)} states")
    if made.gas:
        return networks.realize_gas_network(
            network, list(made.molecules.values()), handle.calculator, settings=settings), {}
    molecules = networks.released_molecules(network, made.start, made.molecules,
                                            normal=made.normal, structures=made.structures)
    return networks.realize_network(
        network, made.start, molecules, handle.calculator, settings=settings,
        normal=made.normal, n_workers=given["n_workers"]), molecules


def _bands(files: StepFiles, given: Mapping, made: GeneratedNetwork, kept: Any, realized: Mapping,
           molecules: dict, handle: Any, settings: Any, edges: list) -> tuple:
    """The bands of ``edges``, ``{(source, target): record}``, and their verdicts.  Some at a
    time, so that the log says how far it is and what is done is there to look at."""
    from .. import networks
    from ..numerics import calculator_workers
    from ..paths import NEBSettings
    options = dict(
        neb_settings=NEBSettings(n_images=given["n_images"], fmax=given["fmax"],
                                 max_steps=given["max_steps"]),
        connect_intermediates=given["connect_intermediates"], identity=given["identity"],
        settings=settings, n_workers=given["n_workers"])
    workers = calculator_workers(handle.calculator, given["n_workers"])
    batch = 1 if workers == 1 else 4 * workers
    bands: dict = {}
    report = GuardReport("bands")
    for at in range(0, len(edges), batch):
        some = edges[at:at + batch]
        if made.gas:
            got = networks.gas_network_bands(kept, realized, handle.calculator, edges=some, **options)
        else:
            got = networks.network_bands(
                kept, realized["states"], molecules, handle.calculator, edges=some,
                families={e.family for e in some}, normal=made.normal, **options)
        bands.update(got["bands"])
        # that nothing failed is said of each batch: once for all of them is enough
        report.verdicts += [v for v in got["guards"].verdicts
                            if not (v.ok and v.id == "network.computed")]
        _write_bands(files, bands)
        last = list(got["bands"].values())[-1]
        files.say(f"{len(bands)} of {len(edges)} steps, the last {last['edge']}: " + (
            f"{last['barrier_eV']:.3f} eV" if last["computed"] else "no band"))
    return bands, report


def _write_bands(files: StepFiles, bands: Mapping) -> None:
    """Every image, and every saddle that was found, with the step it is of."""
    images, saddles = [], []
    for band in bands.values():
        if not band["computed"]:
            continue
        for k, atoms in enumerate(band["images"]):
            images.append(atoms.copy())
            images[-1].info.update(step=band["edge"], image=k)
        if _joined(band):
            saddles.append(band["saddle"].copy())
            saddles[-1].info.update(step=band["edge"], barrier_eV=band["barrier_eV"])
    if images:
        files.output("bands", images)
    if saddles:
        files.output("saddles", saddles)


def _joined(band: Mapping) -> bool:
    """Whether the barrier is that of a saddle, or a chain of them, between the two ends."""
    return bool(band["computed"] and (band["elementary"] or band.get("connected")))


def _left_out(network: Any, realized: Mapping, kept: Any, given: Mapping,
              edge: Any) -> str:
    """Why no band is run on ``edge``; empty when one is."""
    levels = realized["levels_eV"]
    for key in (edge.source, edge.target):
        if not math.isfinite(levels[key]):
            return f"{network.names[key]} is no minimum of this calculator"
    if edge.family in WITHOUT_BARRIER:
        return "a step without a barrier to look for"
    if not any((e.source, e.target) == (edge.source, edge.target) for e in kept.edges):
        uphill = levels[edge.target] - levels[edge.source]
        if uphill > given["max_step_eV"]:
            return f"uphill by {uphill:.2f} eV, more than max_step_eV"
        return "only reached over steps or states left out"
    return "" if given["bands"] else "bands is off"


def _outcome(band: Mapping, problems: list) -> str:
    """What the number of a band is, in words."""
    if not band["computed"]:
        into = ", ".join(f"the {side} became {where}"
                         for side, where in band.get("relaxed_into", {}).items())
        return f"failed: {band['error']}" if "error" in band else \
            f"no band: {into or 'an end did not keep its bonds'}"
    if not _joined(band):
        return "not one step: the top of its band, no saddle between these ends"
    said = "one step" if band["elementary"] else "several steps, the highest saddle"
    if band.get("ends_kept") is False:
        said += ", of ends with other bonds"
    return said + (f"; {', '.join(problems)}" if problems else "")


def _step_row(network: Any, realized: Mapping, edge: Any, band: Mapping | None, reason: str,
              report: GuardReport, spec: str) -> dict:
    """A row of the table.  ``sound`` is whether the barrier can be taken as that of the
    step: it joins the two ends, and no check of this band or of its two states failed or
    warns."""
    levels = realized["levels_eV"]
    row = dict(source=network.names[edge.source], target=network.names[edge.target],
               family=edge.family, barrier_eV=None, reverse_barrier_eV=None,
               level_change_eV=levels[edge.target] - levels[edge.source], sound=False,
               outcome=reason, ways=edge.paths, calculator=spec)
    if not math.isfinite(row["level_change_eV"]):
        row["level_change_eV"] = None
    if band is None:
        return row
    name = band["edge"]
    said, about = list(report.verdicts), (f"[{name}]", f"[{name} ", f"{name}:")
    if "fast_barrier_eV" not in band:            # it begins at a state relaxed before
        said += realized["guards"].verdicts
        about += (f"[{row['source']}]", f"[{row['target']}]")
    problems = sorted({v.id for v in said if not v.ok and v.detail.startswith(about)
                       # minima inside the band are what a chain of steps goes through
                       and not (band.get("connected")
                                and v.id == "transition.band_intermediate_minima")})
    row["outcome"] = _outcome(band, problems)
    if band["computed"]:
        row.update(barrier_eV=band["barrier_eV"],
                   reverse_barrier_eV=band["barrier_eV"] - band["reaction_energy_eV"],
                   sound=_joined(band) and band["converged"] and not problems)
    return row


def _computed_step(band: Mapping, calculator: Any, spec: str) -> dict:
    """What a hand-off file takes of a band: the energies of its three structures."""
    energies = {}
    for name, side in (("is", "initial"), ("ts", "saddle"), ("fs", "final")):
        atoms = band[side].copy()
        atoms.calc = calculator
        energies[f"E_elec_{name}_eV"] = float(atoms.get_potential_energy())
        if name == "ts":
            force = float((atoms.get_forces() ** 2).sum(axis=1).max() ** 0.5)
    return dict(energies, saddle_fmax_eV_A=force, connectivity_ok=bool(band["elementary"]),
                endpoint_relaxed=None, level_of_theory=spec,
                not_computed_reason="the wavenumbers of the three states were not computed")


def _refined(files: StepFiles, given: Mapping, bands: dict, handle: Any, settings: Any,
             report: GuardReport) -> dict:
    """The accurate calculator, and in ``bands`` the records it converged again."""
    from ..networks import refine_network_bands
    accurate = loaded_calculator(files, given["refine_calculator"], given["device"])
    files.say("converging the saddles again")
    got = refine_network_bands(bands, accurate, fast_calculator=handle, identity=given["identity"],
                               relax_settings=settings, n_workers=given["n_workers"])
    # what the fast potential said of a step is no longer about the number given for it
    again = {pair: b for pair, b in got["bands"].items() if b["computed"]}
    names = tuple(f"[{b['edge']}{end}" for b in again.values() for end in ("]", " "))
    report.verdicts = [v for v in report.verdicts if not v.detail.startswith(names)] \
        + got["guards"].verdicts
    for pair, band in got["bands"].items():
        bands[pair] = band if band["computed"] else dict(bands[pair], error=band["error"])
    _write_bands(files, bands)
    return dict.fromkeys(again, accurate)


def network_barriers(files: StepFiles, given: Mapping) -> dict:
    """The states of a network made by a step before relaxed, and a band on each of its steps
    that is not too far uphill (:func:`~srxnkit.networks.realize_network`,
    :func:`~srxnkit.networks.prune`, :func:`~srxnkit.networks.network_bands` and their
    counterparts of the gas), its saddles converged again with ``refine_calculator`` when one
    is given.  A step without a barrier is listed with the reason."""
    from ..networks import prune
    from ..saddles import FollowingSettings
    before = [k for k, (kind, _) in files.kept.items() if kind == "reaction_network"]
    at = given.get("step", before[-1])
    made = files.kept[at][1]["made"]
    network = made.network
    handle = loaded_calculator(files, given["calculator"], given["device"])
    settings = FollowingSettings(fmax=given["relax_fmax"])
    realized, molecules = _relaxed_states(files, given, made, handle, settings)
    files.report.extend(realized["guards"].verdicts)
    levels = realized["levels_eV"]
    relaxed = []
    for key, state in realized["states"].items():
        if state.survived:
            relaxed.append(state.atoms.copy())
            relaxed[-1].info.update(state=network.describe(key), level_eV=levels[key])
    if relaxed:
        files.output("states", relaxed)
    files.say(f"{len(relaxed)} of {len(network.states)} states are minima")
    kept = prune(network, levels, max_step_eV=given["max_step_eV"],
                 max_level_eV=given.get("max_level_eV"))
    files.report.add(kept.verdicts[-1])

    steps: dict = {}                             # a step and its reverse are one
    for edge in network.edges:
        reason = _left_out(network, realized, kept, given, edge)
        pair = frozenset((edge.source, edge.target))
        if pair not in steps or (steps[pair][1] and not reason):
            steps[pair] = (edge, reason)
    wanted = [edge for edge, reason in steps.values() if not reason]
    bands, report = _bands(files, given, made, kept, realized, molecules, handle, settings, wanted)
    by = _refined(files, given, bands, handle, settings, report) \
        if "refine_calculator" in given and bands else {}
    files.report.extend(report.verdicts)

    rows, exported = [], []
    for edge, reason in steps.values():
        pair = (edge.source, edge.target)
        band = bands.get(pair)
        spec = given["refine_calculator" if pair in by else "calculator"]
        rows.append(_step_row(network, realized, edge, band, reason, report, spec))
        exported.append(dict(source=rows[-1]["source"], target=rows[-1]["target"],
                             family=edge.family))
        if band is not None and _joined(band):
            exported[-1]["computed"] = _computed_step(
                band, by.get(pair, handle).calculator, spec)
        else:
            exported[-1]["reason"] = rows[-1]["outcome"]
    unsound = [f"{r['source']}->{r['target']}" for r, (_, why) in zip(rows, steps.values())
               if not why and not r["sound"]]
    if given["bands"]:
        files.report.add(Verdict(
            "network.barriers", Severity.WARN if unsound or not wanted else Severity.PASS,
            f"{len(wanted) - len(unsound)} of {len(wanted)} steps computed have a sound barrier"
            if wanted else "no step was left to run a band on",
            float(len(unsound)), "0 without, of 1 or more",
            f"without: {unsound[:10]}" if unsound else "",
            interpretation="The column outcome says why.  The number of such a step is no "
                           "barrier to use." if unsound else "",
            blind_to="steps left out before a band: they are in the table with the reason"))
    files.rows(rows)
    states = [dict(s, level_eV=levels[k]) for s, k in
              zip(files.kept[at][1]["states"], network.states)]
    files.kept[files.step] = ("network_barriers", dict(states=states, steps=exported, network=at))
    return dict(network=at, calculators=files.potentials[-2 if by else -1:], states=states,
                steps=rows, bands=len(wanted), sound=len(wanted) - len(unsound))


def network_steps(kept: Mapping, common: Mapping, prefix: str) -> list:
    """The steps of a network for a hand-off file: named, with what was computed of them."""
    from ..export.msdep_handoff import mechanism_fields
    motif = {s["state"]: s for s in kept["states"]}
    out = []
    for n, step in enumerate(kept["steps"]):
        before, after = motif[step["source"]], motif[step["target"]]
        gained = {f: after["gas"].get(f, 0) - before["gas"].get(f, 0)
                  for f in {**before["gas"], **after["gas"]}}
        out.append(dict(
            common, step_id=f"{prefix}_{n}", **mechanism_fields(step["family"]),
            reactant_species=[before["motif"]], product_species=[after["motif"]],
            gas_byproducts=sorted(f for f, m in gained.items() if m > 0),
            not_computed_reason=step.get("reason", "a network of bonds: no energies")))
        out[-1].update(step.get("computed", {}))
    return out
