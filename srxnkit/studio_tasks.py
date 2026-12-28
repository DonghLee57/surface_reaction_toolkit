"""What each step of a workflow does (:data:`srxnkit.studio_workflow.TASKS`).

:data:`RUNS` maps the name of a task to a function ``(files, given)``.  ``files``, a
:class:`StepFiles`, reads and writes structures, takes the verdicts and says how far it is;
``given`` are the checked parameters.  A function returns what goes into ``results.json``.
The functions only call the library: what is computed, and what is trusted, is decided
there.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import numpy as np
from ase import Atoms

from .validation.verdicts import GuardReport, Severity, Verdict

__all__ = ["RUNS", "StepFiles", "export_handoff", "generate_slabs", "minimum_energy_path",
           "place_adsorbates", "reaction_network", "relax_structures",
           "surface_sites_and_sterics"]

#: two minima of one composition are one when they fit on each other and differ by less, eV
SAME_ENERGY_EV = 0.01


class StepFiles(Protocol):
    """What a task is given beside its parameters."""

    report: GuardReport
    #: what :func:`srxnkit.atoms.load_umlip` says of each calculator used
    potentials: list
    #: what each step before kept for a later one, ``{number of the step: (task, record)}``
    kept: dict
    #: the number of this step, and the folder of the results
    step: int
    out: Path

    def say(self, text: str) -> None:
        """A line of the log."""

    def structure(self, value: str) -> Atoms:
        """The one structure ``value`` names."""

    def structures(self, value: str) -> list:
        """Every frame of what ``value`` names."""

    def output(self, name: str, atoms: Atoms | list) -> str:
        """Write a structure, or the frames of a list, for the steps after; its path below
        :attr:`out`."""

    def rows(self, rows: Sequence[Mapping]) -> None:
        """Rows of the main table."""

    def data(self, name: str) -> Path:
        """Where the data file ``name`` goes."""


def _bulk(files: StepFiles, given: Mapping) -> Atoms:
    if "bulk" in given:
        return files.structure(given["bulk"])
    from ase.build import bulk
    cubic = given["crystal"] not in ("hcp", "wurtzite")
    return bulk(given["element"], given["crystal"], a=given["a_A"], c=given.get("c_A"),
                **(dict(cubic=True) if cubic else {}))


def generate_slabs(files: StepFiles, given: Mapping) -> dict:
    """:func:`srxnkit.surfaces.generate_slabs`, each slab repeated in its plane."""
    from .surfaces import generate_slabs as cut
    found = cut(_bulk(files, given), given["miller"], min_thickness_A=given["min_thickness_A"],
                vacuum_A=given["vacuum_A"], fixed_layers=given["fixed_layers"] or None,
                oxidation_states=given.get("oxidation_states") or None,
                max_terminations=given["max_terminations"])
    chosen = given["termination"]
    if chosen >= len(found):
        raise ValueError(f"there is no termination {chosen}: the plane has {len(found)}")
    slabs, records = [], []
    for k, one in enumerate(found):
        slabs.append(one.atoms.repeat((*given["repeat"], 1)))
        record = one.record()
        guards = record.pop("guards")
        records.append(dict(record, termination=k, polar=one.polar))
        if k == chosen:
            files.report.absorb(guards, f"termination {k}")
    files.output("slab", slabs[chosen])
    files.output("slabs", slabs)
    files.rows([dict(termination=r["termination"], atoms=len(s), thickness_A=r["thickness_A"],
                     area_A2=r["area_A2"], symmetric=r["symmetric"], polar=r["polar"],
                     tasker_type=r["tasker_type"]) for r, s in zip(records, slabs)])
    files.say(f"{len(found)} terminations; {chosen} has {len(slabs[chosen])} atoms")
    return dict(terminations=records, passed_on=chosen)


def _sites(atoms: Atoms, given: Mapping) -> list:
    """The sites asked for, each a record with ``orbit``, ``multiplicity`` and ``label``."""
    from .surfaces import find_adsorption_sites, find_dangling_bonds, find_groups
    from .symmetry import surface_operations
    operations = surface_operations(atoms)
    if given["sites"] == "groups":
        return find_groups(atoms, given["group"], operations=operations)
    if given["sites"] == "dangling_bonds":
        return find_dangling_bonds(atoms, valences=given.get("valences"), operations=operations)
    return find_adsorption_sites(atoms.positions, atoms.cell[:], atoms.numbers,
                                 operations=operations)


def surface_sites_and_sterics(files: StepFiles, given: Mapping) -> dict:
    """Sites by symmetry, plain and generalized coordination numbers, and when asked for the
    buried volume of each distinct site and which sites a molecule reaches."""
    from .geometry.exchange import molecule_center
    from .surfaces import (
        buried_volume,
        coordination_numbers,
        evaluate_precursor_blocking,
    )
    from .surfaces.sites import as_site
    atoms = files.structure(given["structure"])
    numbers = coordination_numbers(atoms)
    shown = atoms.copy()
    shown.set_array("coordination_number", numbers.cn)
    shown.set_array("generalized_coordination_number", numbers.gcn)
    files.output("structure", shown)
    sites = _sites(atoms, given)
    first: dict = {}
    for site in sites:
        first.setdefault(site.orbit, site)
    rows = []
    for orbit, site in sorted(first.items()):
        place = as_site(site, atoms)
        row = dict(site=place.label, kind=place.kind, multiplicity=site.multiplicity,
                   x_A=float(place.position[0]), y_A=float(place.position[1]),
                   z_A=float(place.position[2]))
        try:
            row["generalized_coordination_number"] = float(numbers.of_site(site))
        except (AttributeError, TypeError, ValueError):       # of a site without a table for it
            row["generalized_coordination_number"] = None
        if given["buried_volume"]:
            center = place.position if place.atom is None else place.atom
            row["percent_buried"] = float(buried_volume(
                atoms, center, radius_A=given["sphere_radius_A"]).percent_buried)
        rows.append(row)
    files.rows(rows)
    files.say(f"{len(sites)} sites, {len(rows)} distinct")
    files.report.add(Verdict("sites.found", Severity.PASS if sites else Severity.WARN,
                             "the surface has sites of the kind asked for", float(len(sites)),
                             "1 or more"))
    cn = numbers.cn[np.isfinite(numbers.cn)]
    result = dict(sites=len(sites), distinct_sites=rows, coordination_numbers=dict(
        lowest=float(cn.min()), mean=float(cn.mean()), highest=float(cn.max())) if len(cn) else None)
    if "probe" in given and sites:
        probe, binding = files.structure(given["probe"]), given.get("probe_atom")
        if binding is None:                      # the metal, or what a molecule is built on
            binding = 0 if len(probe) < 3 else molecule_center(probe)
        report = evaluate_precursor_blocking(
            atoms, sites, probe, binding_atom=binding, orientation_tries=given["orientation_tries"], occupied=given.get("occupied"))
        files.report.absorb(report.verdicts.to_dict(), "blocking")
        result["blocking"] = {name: getattr(report, name) for name in (
            "total_sites", "occupied_by_inhibitor", "unreacted_sites", "accessible_sites",
            "sterically_blocked_sites", "blocking_efficiency", "accessible_density_nm2")}
        files.say(f"the probe reaches {report.accessible_sites} of {report.unreacted_sites}")
    return result


def place_adsorbates(files: StepFiles, given: Mapping) -> dict:
    """Every symmetry-distinct start of an adsorbate, by the generator of its ``mode``."""
    from . import surfaces
    slab, mode = files.structure(given["slab"]), given["mode"]
    molecule = files.structure(given["molecule"]) if "molecule" in given else None
    height = dict(height_A=given["height_A"]) if "height_A" in given else {}
    shared = dict(kinds=tuple(given["site_kinds"]), **height)
    if mode == "monodentate":
        found = surfaces.adsorption_candidates(
            slab, molecule, given["binding"], tilts_deg=given["tilts_deg"],
            groups=given["group"], n_workers=given["n_workers"], **shared)
    elif mode == "bidentate":
        found = surfaces.bidentate_candidates(
            slab, molecule, given.get("donors"), distance_tol_A=given["distance_tol_A"],
            tilts_deg=given["tilts_deg"], n_workers=given["n_workers"], **shared)
    elif mode == "dissociated":
        found = surfaces.dissociated_candidates(
            slab, given.get("fragments") or molecule.get_chemical_symbols(),
            min_distance_A=given.get("min_distance_A"), **shared)
    else:
        found = surfaces.coverage_candidates(
            slab, [(molecule, given["count"], given["binding"])],
            min_distance_A=given.get("min_distance_A"), n_workers=given["n_workers"], **shared)
    if not found.candidates:
        raise ValueError("no candidate fits: other sites, a larger cell or a wider tolerance")
    frames, records = [], []
    for k, candidate in enumerate(found.candidates):
        record = dict(candidate.record(), index=k)
        frame = candidate.structure.copy()
        frame.info.update(index=k, candidate=candidate.name, multiplicity=record["multiplicity"])
        frames.append(frame)
        records.append(record)
    files.output("candidates", frames)
    files.output("first", frames[0])
    files.rows([dict(index=r["index"], candidate=r["name"], site=r["site_name"],
                     multiplicity=r["multiplicity"]) for r in records])
    arrangements = sum(r["multiplicity"] for r in records)
    files.report.add(Verdict("candidates.found", Severity.PASS,
                             "distinct candidates, and the arrangements they stand for",
                             float(len(frames)), f"{arrangements} arrangements"))
    files.say(f"{len(frames)} candidates for {arrangements} arrangements")
    return dict(mode=mode, slab_atoms=len(slab), arrangements=arrangements, candidates=records)


def _generated_network(files: StepFiles, given: Mapping) -> tuple:
    """``(network, structure of its start, molecules by formula)``."""
    from . import networks
    from .graphs.roles import attach_roles
    molecules = [files.structure(given[n]) for n in ("molecule", "second_molecule") if n in given]
    families = None if given["families"] == "default" else given["families"]
    shared = dict(families=families, max_depth=given["max_depth"], max_states=given["max_states"])
    if given["mode"] == "gas_phase":
        from .networks.compute_gas import reactant_structure
        return (networks.gas_phase_network(
            *molecules, allow_radicals=given["include_radicals"],
            divalent=tuple(given.get("divalent", ())), **shared),
            reactant_structure(molecules), {})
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


def _state_structures(files: StepFiles, given: Mapping, network: Any, start: Atoms,
                      molecules: dict) -> dict:
    """Write a structure of each state; ``{key: whether it has the bonds of its state}``."""
    from .geometry import network_structures
    built = network_structures(network, start, molecules, n_workers=given["n_workers"])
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
    return {k: bool(m["placement"].ok) for k, m in built.items()}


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
    sound = _state_structures(files, given, network, start, molecules) \
        if given["embed_structures"] else {}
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
    files.kept[files.step] = ("reaction_network", dict(states=states, steps=steps))
    return dict(mode=given["mode"], states=states, steps=steps, truncated=network.truncated,
                families=dict(Counter(e.family for e in network.edges)))


def _loaded(files: StepFiles, spec: str, device: str) -> Any:
    """The calculator ``spec`` names, once more held to the ones allowed."""
    from .atoms import load_umlip
    from .studio_workflow import check_calculator
    check_calculator(spec)
    files.say(f"loading {spec}")
    handle = load_umlip(spec, device="auto" if spec == "emt" else device)
    files.potentials.append(handle.provenance)
    return handle


def _relaxed_alone(calculator: Any, settings: Any, verify: bool, item: tuple) -> dict:
    from .atoms import relax_to_minimum
    k, atoms = item
    return dict(relax_to_minimum(atoms, calculator, settings=settings, verify=verify,
                                 tag=f"structure {k}"))


@dataclass
class _OnSlab:
    """One frame that stands on a slab, as :func:`srxnkit.surfaces.relax_candidates` reads it."""

    label: str
    structure: Atoms
    name: str = "frame"

    def record(self, site_names: Mapping | None = None) -> dict:
        return dict(site_name=self.label)


@dataclass
class _OnSlabs:
    slab: Atoms
    candidates: list
    every_site: list = field(default_factory=list)


def _relaxed_on_slab(files: StepFiles, given: Mapping, frames: list, handle: Any,
                     settings: Any) -> list:
    """Rows and structures of ``frames``, each the atoms of the slab and an adsorbate."""
    from .surfaces import relax_candidates, slab_sites
    slab = files.structure(given["slab"])
    n = len(slab)
    if any(len(a) <= n or (a.numbers[:n] != slab.numbers).any() for a in frames):
        raise ValueError("each structure begins with the atoms of the clean slab, and has more")
    found = _OnSlabs(slab, [_OnSlab(str(a.info.get("candidate", f"frame {k}")), a)
                            for k, a in enumerate(frames)], slab_sites(slab)[1])
    with TemporaryDirectory(prefix="srxnkit_", ignore_cleanup_errors=True) as folder:
        records = relax_candidates(found, handle.calculator, folder, settings=settings,
                                   n_workers=given["n_workers"])
    return [dict(index=r.index, start=r.start, energy_eV=float(r.energy_eV), end_state=r.end_state,
                 converged=bool(r.converged), minimum=bool(r.is_minimum), same_as=r.same_as,
                 atoms=r.structure) for r in records]


def _relaxed_each(files: StepFiles, given: Mapping, frames: list, handle: Any,
                  settings: Any) -> list:
    """Rows and structures of ``frames`` on their own; equal minima are found by laying one
    on the other."""
    from .atoms import match_structures
    from .numerics import calculator_workers, parallel_map
    shared = (handle.calculator, settings, given["check_modes"])
    items = list(enumerate(frames))
    workers = calculator_workers(handle.calculator, given["n_workers"])
    # some at a time, so that the log says how far it is
    runs: list = []
    batch = 1 if workers == 1 else 4 * workers
    for at in range(0, len(items), batch):
        runs += parallel_map(_relaxed_alone, items[at:at + batch], *shared, n_workers=workers)
        files.say(f"{len(runs)} of {len(items)} relaxed, the last to "
                  f"{runs[-1]['energy_eV']:.4f} eV")
    rows: list = []
    for k, run in enumerate(runs):
        files.report.absorb(run, f"structure {k}")
        atoms, energy = run["atoms"], float(run["energy_eV"])
        same = next((q["index"] for q in rows if q["same_as"] is None
                     and abs(q["energy_eV"] - energy) < SAME_ENERGY_EV
                     and q["atoms"].get_chemical_formula() == atoms.get_chemical_formula()
                     and match_structures(q["atoms"], atoms).matched), None)
        modes = run["verification"]
        rows.append(dict(index=k, start=f"frame {k}", energy_eV=energy, end_state=None,
                         converged=bool(run["converged"]),
                         minimum=bool(run["converged"]) and (modes["order"] == 0) if modes else None,
                         same_as=same, atoms=atoms))
    return rows


def relax_structures(files: StepFiles, given: Mapping) -> dict:
    """Every structure to a minimum: read back on its slab when that is given
    (:func:`srxnkit.surfaces.relax_candidates`), else each by itself
    (:func:`srxnkit.atoms.relax_to_minimum`)."""
    from .saddles import FollowingSettings
    frames = files.structures(given["structures"])
    handle = _loaded(files, given["calculator"], given["device"])
    settings = FollowingSettings(fmax=given["fmax"], max_relax_steps=given["max_steps"],
                                 curvature_method="lanczos")
    relax = _relaxed_on_slab if "slab" in given else _relaxed_each
    files.say(f"relaxing {len(frames)} structures")
    rows = relax(files, given, frames, handle, settings)
    for row in rows:
        row["atoms"].info["energy_eV"] = row["energy_eV"]
    distinct = [r for r in rows if r["same_as"] is None]
    files.output("relaxed", [r["atoms"] for r in distinct])
    # energies of other atoms do not compare
    formula = frames[0].get_chemical_formula()
    alike = [r for r in distinct if r["atoms"].get_chemical_formula() == formula]
    lowest = min(alike, key=lambda r: r["energy_eV"])
    files.output("lowest", lowest["atoms"])
    left = [r["index"] for r in rows if not r["converged"] or r["minimum"] is False]
    files.report.add(Verdict(
        "relaxation.minima", Severity.WARN if left else Severity.PASS,
        "every structure reached a minimum", float(len(left)), "0 that did not",
        f"structures {left[:10]}" if left else "",
        blind_to="" if "slab" in given or given["check_modes"]
        else "imaginary modes beyond the lowest: check_modes counts them"))
    shown = [{k: v for k, v in r.items() if k != "atoms"} for r in rows]
    files.rows(shown)
    files.say(f"{len(distinct)} distinct minima, the lowest {lowest['energy_eV']:.4f} eV")
    return dict(calculator=handle.provenance, minima=shown, distinct=len(distinct),
                lowest=lowest["index"])


def _wavenumbers(verification: Mapping | None) -> list | None:
    """The modes in cm^-1, imaginary ones negative; rigid motions left out."""
    from .atoms.verify import CM1_PER_MEV
    if verification is None:
        return None
    modes = sorted((float(v) for v in verification["mode_energies_meV"]), key=abs)
    return sorted(v * CM1_PER_MEV for v in modes[verification["expected_zero_modes"]:])


def _zero_point_eV(wavenumbers: list) -> float:
    from .atoms.verify import CM1_PER_MEV
    return sum(v for v in wavenumbers if v > 0) / CM1_PER_MEV / 2000.0


def _path_record(run: Mapping, ends: Mapping, paths: Mapping, spec: str) -> dict:
    """What a hand-off file takes from a path, every number there or ``None``."""
    from .graphs.bonds import molecule_bonds
    start, end = (ends[n]["atoms"] for n in ("initial", "final"))
    waves = {n: _wavenumbers(v) for n, v in (
        ("is", ends["initial"]["verification"]), ("ts", run["verification"]),
        ("fs", ends["final"]["verification"]))}
    zero = {n: None if v is None else _zero_point_eV(v) for n, v in waves.items()}
    known = zero["is"] is not None and zero["ts"] is not None
    sides = [side["reached"] for side in (run["descent"] or {}).values()]
    changed = sorted(molecule_bonds(start) ^ molecule_bonds(end))
    e = run["endpoint_energies_eV"]
    return dict(
        level_of_theory=spec, reactant_species=[start.get_chemical_formula()],
        product_species=[end.get_chemical_formula()], gas_byproducts=[],
        E_elec_is_eV=e["initial"], E_elec_ts_eV=run["saddle"]["energy_eV"],
        E_elec_fs_eV=e["final"], dZPE_eV=zero["ts"] - zero["is"] if known else None,
        vib_is_cm_inv=waves["is"], vib_ts_cm_inv=waves["ts"], vib_fs_cm_inv=waves["fs"],
        saddle_fmax_eV_A=run["saddle"]["fmax"],
        connectivity_ok=sorted(map(str, sides)) == ["final", "initial"],
        endpoint_relaxed=all(r["converged"] for r in ends.values()),
        changed_bonds=[list(map(int, b)) for b in changed] or None,
        reactant_xyz=paths["initial"], ts_xyz=paths["saddle"])


def minimum_energy_path(files: StepFiles, given: Mapping) -> dict:
    """:func:`srxnkit.atoms.minimum_energy_path` between two ends, relaxed first when asked,
    and its saddle converged again with ``refine_calculator`` when one is given."""
    from . import atoms as search
    from .paths import NEBSettings
    from .saddles import FollowingSettings
    handle = _loaded(files, given["calculator"], given["device"])
    settings = FollowingSettings(fmax=given["relax_fmax"])
    modes = given["compute_modes"]
    ends: dict = {}
    for name in ("initial", "final"):
        ends[name] = dict(atoms=files.structure(given[name]), verification=None, converged=False)
        if given["relax_ends"]:
            files.say(f"relaxing {name}")
            ends[name] = search.relax_to_minimum(ends[name]["atoms"], handle.calculator,
                                                 settings=settings, verify=modes, tag=name)
            files.report.absorb(ends[name], name)
    files.say(f"a band of {given['n_images']} images")
    run = search.minimum_energy_path(
        ends["initial"]["atoms"], ends["final"]["atoms"], handle.calculator,
        settings=NEBSettings(n_images=given["n_images"], fmax=given["fmax"],
                             max_steps=given["max_steps"]),
        interpolation=given["interpolation"], identity=given["identity"], verify=modes)
    spec, comparison, band = given["calculator"], None, run["images"]
    if "refine_calculator" in given:
        spec = given["refine_calculator"]
        accurate = _loaded(files, spec, given["device"])
        files.say("converging the saddle again")
        run = search.refine_barrier_with_calculator(
            run, accurate, fast_calculator=handle, relax_settings=settings,
            identity=given["identity"])
        comparison = run["comparison"]
        if modes:                                # the modes of the ends are of this potential too
            ends = {n: search.relax_to_minimum(a, accurate.calculator, settings=settings, tag=n)
                    for n, a in (("initial", run["images"][0]), ("final", run["images"][-1]))}
    files.report.absorb(run, "path")
    if not modes:
        files.report.add(Verdict(
            "path.modes_not_counted", Severity.WARN, "the imaginary modes were not counted",
            None, "1 imaginary mode at the saddle", "compute_modes is off"))
    paths = dict(band=files.output("band", band), saddle=files.output("saddle", run["atoms"]))
    for name, end in ends.items():
        paths[name] = files.output(name, end["atoms"])
    record = _path_record(run, ends, paths, spec)
    files.kept[files.step] = ("minimum_energy_path", record)
    forward, backward = run["initial_barrier_eV"], run["final_barrier_eV"]
    checked = run["verification"]
    row = dict(barrier_eV=forward, reverse_barrier_eV=backward,
               reaction_energy_eV=forward - backward, saddle_fmax_eV_A=run["saddle"]["fmax"],
               imaginary_modes=None if checked is None else checked["order"],
               joins_both_ends=record["connectivity_ok"], calculator=spec)
    files.rows([row])
    files.say(f"barrier {forward:.4f} eV, back {backward:.4f} eV")
    return dict(row, calculators=files.potentials[-2 if comparison else -1:],
                comparison=comparison, wavenumbers_saddle_cm1=record["vib_ts_cm_inv"],
                zero_point_change_eV=record["dZPE_eV"])


def _network_steps(kept: Mapping, common: Mapping, prefix: str) -> list:
    """The steps of a network for a hand-off file: named, and not computed."""
    motif = {s["state"]: s for s in kept["states"]}
    out = []
    for n, step in enumerate(kept["steps"]):
        before, after = motif[step["source"]], motif[step["target"]]
        gained = {f: after["gas"].get(f, 0) - before["gas"].get(f, 0)
                  for f in {**before["gas"], **after["gas"]}}
        out.append(dict(
            common, step_id=f"{prefix}_{n}", mechanism_tag=step["family"],
            reactant_species=[before["motif"]], product_species=[after["motif"]],
            gas_byproducts=sorted(f for f, m in gained.items() if m > 0),
            not_computed_reason="a network of bonds: no energies"))
    return out


def export_handoff(files: StepFiles, given: Mapping) -> dict:
    """The paths and networks of the steps before in ``data/handoff.json``, the format of
    :mod:`srxnkit.networks.msdep_handoff`."""
    from .networks.msdep_handoff import build_handoff, validate_handoff
    from .studio_ops import replace_text
    chosen = [(k, *kept) for k, kept in files.kept.items() if given.get("step", k) == k]
    level = given.get("level_of_theory") or ", ".join(dict.fromkeys(
        r["level_of_theory"] for _, kind, r in chosen if kind == "minimum_energy_path")) \
        or "none: bond graphs"
    common = dict(channel=given["channel"], provenance="srxnkit workflow")
    steps: list = []
    for k, kind, record in chosen:
        if kind == "reaction_network":
            steps += _network_steps(record, common, f"step{k}")
        else:
            steps.append(dict(record, **common, step_id=f"step{k}",
                              mechanism_tag=given["mechanism_tag"], changed_bonds=(
                                  record["changed_bonds"] if given["count_ways"] else None)))
    made = build_handoff(dict(system=given["system"], level_of_theory=level,
                              provenance="srxnkit workflow", steps=steps), files.out)
    problems = validate_handoff(made)
    replace_text(files.data("handoff.json"),
                 json.dumps(made, indent=1, allow_nan=False, default=float) + "\n")
    done = sum(s["verdict"]["converged"] for s in made["steps"])
    files.report.add(Verdict("handoff.valid", Severity.FAIL if problems else Severity.PASS,
                             "the file is sound", float(len(problems)), "0 problems",
                             "; ".join(problems[:5])))
    files.say(f"{len(steps)} steps, {done} converged")
    files.rows([dict(step_id=s["step_id"], mechanism=s["mechanism_tag"],
                     barrier_eV=s["Ea_fwd_eV"], converged=s["verdict"]["converged"])
                for s in made["steps"]])
    return dict(schema_version=made["schema_version"], steps=len(steps), converged=done)


#: the function of each task
RUNS: dict[str, Callable] = {
    "generate_slabs": generate_slabs, "surface_sites_and_sterics": surface_sites_and_sterics,
    "place_adsorbates": place_adsorbates, "reaction_network": reaction_network,
    "relax_structures": relax_structures, "minimum_energy_path": minimum_energy_path,
    "export_handoff": export_handoff}
