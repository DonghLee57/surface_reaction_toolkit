"""Published mechanisms of deposition with ozone and of amide decomposition, found again.

    python examples/lit_03_ald_and_decomposition_mechanisms/run.py [--out DIR] [--quick]

Bonds only: no energy is computed.  The barriers in the first table are the published ones.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.clusters import ETHYL, METHYL, on_silica
from _common.literature import KCAL, cited
from _common.plotting import INK, MUTED, SERIES, bar_values, formula, panels

from srxnkit.export.msdep_handoff import (
    mechanism_fields,
    validate_handoff,
    write_handoff,
)
from srxnkit.graphs.bonds import molecule_bonds, reached_atoms
from srxnkit.networks import (
    decomposition_network,
    enumerate_gas_network,
    enumerate_network,
)
from srxnkit.networks.from_structures import coreactant_families
from srxnkit.reactions import BondChange, Molecule, NetworkState, gas_species

NAME = Path(__file__).resolve().parent.name
#: a group as its atoms, each hung on an earlier one (0: the metal); two with a plus
GROUPS = {
    "CH3": "C0 H1 H1 H1", "OCH3": "O0 C1 H2 H2 H2", "OH": "O0 H1", "OH2": "O0 H1 H1",
    "O2": "O0 O1", "O2H": "O0 O1 H2", "O3H": "O0 O1 O2 H3", "O3CH3": "O0 O1 O2 C3 H4 H4 H4",
    "OCH2": "O0 C1 H2 H2", "OCH2OOH": "O0 C1 H2 H2 O2 O5 H6",
    "OCH2OOH*": "O0 C1 H2 H2 O2 O5+0 H6", "OCHOH": "O0 C1 H2 O2 H4", "OCHO": "O0 C1 H2 O2",
    "OCHO*": "O0 C1 H2 O2+0", "OCO2H": "O0 C1 O2 O2 H4", "OCO4H": "O0 C1 O2 O2 O4 O5 H6"}
#: a molecule as its atoms, each hung on an earlier one, and which atom reacts
GASES = {"O3": ("O O1 O1", 0), "O2": ("O O1", 0), "CO2": ("C O1 O1", 0), "CO": ("C O1", 0),
         "CH4": ("C H1 H1 H1 H1", 0)}
#: what is on Al before and after, the bonds broken and formed, the published activation free
#: energy in kcal/mol where the text gives one, and the name of the transition state there
STEPS = (
    ("CH3 CH3 CH3 + O3", "CH3 CH3 O3CH3", 1, 2, 1.9, "1a1"),
    ("CH3 CH3 O3CH3", "CH3 CH3 OCH3 O2", 1, 1, 5.3, "2a1"),
    ("CH3 CH3 OCH3 O2", "CH3 CH3 OCH3 + O2", 1, 0, None, "none"),
    ("CH3 CH3 OCH3 O2", "CH3 CH3 OCH2 O2H", 1, 1, 3.6, "3c1"),
    ("CH3 CH3 OCH2 O2H", "CH3 CH3 OCH2OOH", 1, 1, 9.3, "4c1"),
    ("CH3 CH3 OCH2OOH", "CH3 CH3 OCH2OOH*", 0, 1, 1.6, "5c1"),
    ("CH3 CH3 OCH2OOH*", "CH3 CH3 OCHOH OH", 2, 1, 11.7, "6c1"),
    ("CH3 CH3 OCHOH OH", "CH3 CH3 OCHO OH2", 1, 1, 5.4, "8c1"),
    ("CH3 CH3 OCHO OH2", "CH3 OCHO OH + CH4", 2, 1, 27.0, "9c1"),
    ("CH3 OCHO OH", "CH3 OCHO* OH", 0, 1, 1.1, "10c1"),
    ("OCHO OCHO OH + O3", "OCHO OH O3H + CO2", 2, 2, None, "2a4"),
    ("OCHO OH O3H + CO2", "OCHO OH OCO4H", 1, 2, 16.0, "3a4"),
    ("OCHO OH OCO4H", "OCHO OH OCO2H + O2", 2, 1, 8.3, "4a4"),
    ("OCHO OH OCO2H", "OCHO OH OH + CO2", 2, 1, None, "none"),
    ("OCHO OH OCO2H", "OH OH OCO2H + CO", 2, 1, 78.2, "6e4"))
#: the groups the infrared spectra show, and the gases of the mass spectra by source
OBSERVED = {"OCH3": "-OCH3", "OCHO": "-OCHO", "OCO2H": "-OCO2H", "OH": "-OH"}
DETECTED = {"CH4": "goldstein2008", "CO": "goldstein2008", "CO2": "goldstein2008",
            "H2O": "rose2010", "C2H4": "goldstein2008"}
AMIDES = {"TDMAT": ("Ti", [("N", [METHYL, METHYL])] * 3),
          "TEMAZ": ("Zr", [("N", [ETHYL, METHYL])] * 3)}
WHAT = {"TDMAT": "O-Ti(NMe2)3", "TEMAZ": "O-Zr(NEtMe)3"}
FAMILIES = {"beta_h_elimination": "β-H elimination", "metallaziridine": "metallaziridine",
            "intraligand_cleavage": "C-N cleavage", "beta_alkyl_elimination": "β-alkyl shift",
            "six_center_elimination": "H from the third atom"}


def hang(text: str, symbols: dict, bonds: list, metal: int | None = None) -> None:
    """The atoms of ``text`` behind those there are; "0" is ``metal``."""
    base = max(symbols, default=-1)
    for n, atom in enumerate(text.split(), start=1):
        symbols[base + n] = atom[0]
        for on in filter(None, atom[1:].split("+")):
            bonds.append((metal if on == "0" else base + int(on), base + n))


def complex_of(groups: str) -> Molecule:
    symbols, bonds = {0: "Al"}, []
    for group in groups.split():
        hang(GROUPS[group], symbols, bonds, 0)
    return Molecule.from_graph(dict(symbols=symbols, bonds=bonds), 0)


def gas(name: str) -> Molecule:
    text, center = GASES[name]
    symbols, bonds = {}, []
    hang(text, symbols, bonds)
    return Molecule.from_graph(dict(symbols=symbols, bonds=bonds), center)


def side(text: str) -> list:
    groups, _, molecules = text.partition(" + ")
    return [complex_of(groups), *(gas(g) for g in molecules.split())]


def published_steps(bundle: Bundle) -> list:
    """Each published step, looked for among all that change as many bonds."""
    rows = []
    for before, after, breaks, forms, barrier, name in STEPS:
        rule = BondChange(breaks=breaks, forms=forms, reach=5, bimolecular=True)
        network = enumerate_gas_network(side(before), [rule], max_depth=1)
        target = enumerate_gas_network(side(after), [], max_depth=0).root
        ways = [e.paths for e in network.edges if (e.source, e.target) == (network.root, target)]
        rows.append(dict(before=before, after=after, found=bool(ways),
                         ways=ways[0] if ways else 0, others=len(network.states) - 2,
                         transition_state=name,
                         published_barrier_eV=None if barrier is None else barrier * KCAL))
    found = sum(r["found"] for r in rows)
    bundle.check("recall.steps", found == len(rows), "published steps of trimethylaluminum "
                 "and ozone that are found", value=found, expected=f"{len(rows)} of {len(rows)}")
    return rows


def bound(metal: str, *groups: str) -> tuple:
    """``(state, framework)``: ``metal`` with ``groups`` on two oxygens of the surface."""
    symbols, bonds = {0: "O", 1: "O", 2: metal}, [(0, 2), (1, 2)]
    for group in groups:
        hang(GROUPS[group], symbols, bonds, 2)
    return NetworkState.from_graph(symbols, bonds), frozenset({0, 1, 2})


def groups_on(state: NetworkState, metal: int = 2) -> set:
    """The groups bonded to ``metal``, as species that do not depend on numbering."""
    out = set()
    for i in state.neighbors[metal] - {0, 1}:
        piece = set(reached_atoms(i, state.neighbors, blocked={metal}))
        out.add(gas_species({k: state.symbols[k] for k in piece},
                            [b for b in state.bonds if piece.issuperset(b)]))
    return out


def ozone_half(bundle: Bundle) -> dict:
    """What ozone makes of a surface methyl, by the families for a co-reactant."""
    root, framework = bound("Al", "CH3")
    network = enumerate_network(root, coreactant_families(gas("O3"), center="Al", max_doses=4),
                                framework=framework, max_depth=6)
    wanted = {k: next(iter(groups_on(bound("Al", k)[0]))) for k in OBSERVED}
    ozone: dict = {}
    for state in network.states.values():
        here = groups_on(state)
        for name, species in wanted.items():
            if species in here:
                used = -state.gas_dict.get("O3", 0)
                ozone[name] = min(used, ozone.get(name, used))
    by_families = {g for s in network.states.values() for g in s.gas_dict}
    # methane takes a methyl and a hydrogen from another ligand
    root, framework = bound("Al", "CH3", "CH3")
    pair = enumerate_network(root, coreactant_families(gas("O3"), center="Al", max_doses=1),
                             framework=framework, max_depth=3)
    by_families |= {g for s in pair.states.values() for g in s.gas_dict}
    # a formate that loses CO: two bonds of its carbon and one new, in no family
    root, framework = bound("Al", "OCHO")
    valence = enumerate_network(root, [BondChange(breaks=2, forms=1, reach=5)],
                                framework=framework, max_depth=1)
    by_valence = {g for s in valence.states.values() for g in s.gas_dict}
    bundle.check("recall.groups", set(ozone) == set(OBSERVED), "groups of the infrared spectra "
                 "that are found", value=len(ozone), expected=f"{len(OBSERVED)}")
    rows = []
    for name, source in DETECTED.items():
        how = ("families" if name in by_families else
               "bond changes" if name in by_valence else "not found")
        rows.append(dict(gas=name, found=how, source=source))
        if name != "C2H4":
            bundle.check(f"recall.gas {name}", how != "not found", f"{name} is found by {how}")
    bundle.check("recall.gas O2", "O2" in by_families, "O2 leaves with every oxygen used")
    return dict(groups=ozone, gases=rows, states=len(network.states))


def amide_networks(bundle: Bundle) -> tuple:
    """The two bound amides and what they lose first."""
    slabs = {name: on_silica(tree) for name, tree in AMIDES.items()}
    networks = {name: decomposition_network(slab) for name, slab in slabs.items()}
    imines, families = {}, {}
    for name, network in networks.items():
        families[name] = Counter(e.family for e in network.edges)
        imines[name] = sorted(
            (next(iter(network.states[e.target].gas_dict)), e.paths) for e in network.edges
            if e.family == "beta_h_elimination" and network.states[e.target].gas_dict)
        bundle.structure(f"{name}_start", slabs[name])
    for name, amine in (("TDMAT", "C2H7N"), ("TEMAZ", "C3H9N")):
        lost = {g for e in networks[name].edges if e.family == "metallaziridine"
                for g in networks[name].states[e.target].gas_dict}
        bundle.check(f"mechanism.metallaziridine {name}", lost == {amine},
                     f"{name} closes an M-N-C ring and loses {amine}")
    # hydrogens on carbons next to N: 3 x 6 on methyls; 3 x 3 on methyls and 3 x 2 on CH2
    bundle.check("mechanism.imine TDMAT", imines["TDMAT"] == [("C2H5N", 18)],
                 "TDMAT can only lose CH2=NMe", value=len(imines["TDMAT"]), expected="1 imine")
    bundle.check("mechanism.imine TEMAZ", imines["TEMAZ"] == [("C3H7N", 6), ("C3H7N", 9)],
                 "TEMAZ loses MeN=CHMe from its ethyl and CH2=NEt from its methyl",
                 value=len(imines["TEMAZ"]), expected="2 imines")
    bundle.check("mechanism.ethylene", not any(
        "C2H4" in networks["TDMAT"].states[e.target].gas_dict for e in networks["TDMAT"].edges)
        and families["TEMAZ"]["six_center_elimination"] > 0,
        "only the amide with an ethyl group loses ethylene")
    return slabs, networks, families, imines


def handoff(bundle: Bundle, slabs: dict, networks: dict, quick: bool) -> dict:
    """The steps in the format ``msdep`` reads, each in its channel, no energies in them;
    without ``quick`` also the equivalent ways of each decomposition."""
    reason = "this example computes no energies"
    shared = dict(provenance=NAME, not_computed_reason=reason)
    steps = [dict(shared, step_id=f"TMA_ozone_{k + 1}", channel="b_clean",
                  **mechanism_fields("ozone_" + name.replace("none", "release")),
                  reactant_species=before.split(" + ")[0].split(),
                  product_species=after.split(" + ")[0].split(),
                  gas_byproducts=after.partition(" + ")[2].split())
             for k, (before, after, *_, name) in enumerate(STEPS)]
    for name, amine in (("TDMAT", "HN(CH3)2"), ("TEMAZ", "HN(CH3)C2H5")):
        steps.append(dict(shared, step_id=f"{name}_hydroxyl", channel="a_exchange",
                          mechanism_tag="protonolysis", reactant_species=["OH", name],
                          product_species=[WHAT[name]], gas_byproducts=[amine]))
        network, file = networks[name], f"structures/{name}_start.extxyz"
        bonds = set(molecule_bonds(slabs[name]))
        for edge in network.edges:
            target = network.states[edge.target]
            after = {tuple(sorted(b)) for b in network.moves(edge.source, edge.target)[0][2].bonds}
            steps.append(dict(
                shared, step_id=f"{name}_{network.names[edge.target]}", channel="decomp",
                **mechanism_fields(edge.family), reactant_species=[WHAT[name]],
                product_species=[f"{name}_{network.names[edge.target]}"],
                gas_byproducts=list(target.gas_dict), reactant_xyz=file,
                changed_bonds=None if quick else [
                    list(map(int, b)) for b in sorted(bonds ^ after)]))
    request = dict(system="TMA and ozone; TDMAT and TEMAZ on silica", provenance=NAME,
                   level_of_theory="none: bond graphs", steps=steps,
                   species=[dict(name=WHAT[n], xyz=f"structures/{n}_start.extxyz",
                                 atoms=[0, *range(8, len(s))]) for n, s in slabs.items()])
    bundle.path("data/handoff_request.json").write_text(json.dumps(request, indent=1),
                                                        encoding="utf-8")
    made = write_handoff(bundle.out / "data/handoff_request.json",
                         bundle.path("data/handoff.json"), bundle.out)
    problems = validate_handoff(made)
    bundle.check("handoff.valid", not problems, "the hand-off file is sound",
                 value=len(problems), expected="0 problems")
    channels = dict(Counter(s["channel"] for s in made["steps"]))
    decomposing = {f"{n}_{net.names[e.target]}" for n, net in networks.items() for e in net.edges}
    bundle.check("handoff.channels", decomposing == {s["step_id"] for s in made["steps"]
                                                    if s["channel"] == "decomp"},
                 "every step without a second molecule is in the channel of decomposition",
                 value=channels["decomp"], expected=str(len(decomposing)))
    bundle.check("handoff.not_computed", not any(s["verdict"]["converged"]
                                                 for s in made["steps"]),
                 "no step claims a barrier")
    return dict(schema=made["schema_version"], channels=channels)


def draw_recall(bundle: Bundle, steps: list, half: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 4.4), width_ratios=(1.7, 1))
    y = np.arange(len(steps))[::-1]
    values = [r["published_barrier_eV"] or 0.0 for r in steps]
    bars = left.barh(y, values, height=0.6, color=SERIES[0])
    bar_values(left, bars, [f"{v:.2f}" if r["published_barrier_eV"] is not None else "no value"
                            for v, r in zip(values, steps)], horizontal=True)

    def change(row):
        a, b = (Counter(row[k].replace(" + ", " ").split()) for k in ("before", "after"))
        if a == b:                      # what was held is now free: the same names
            return f"{row['after'].split(' + ')[-1]} leaves the metal"
        return " → ".join(" + ".join((x - z).elements()) for x, z in ((a, b), (b, a)))
    left.set_yticks(y, [formula(change(r)).replace("*", " (ring)") for r in steps], fontsize=7)
    left.set(xlabel="published activation free energy, eV",
             title=f"{sum(r['found'] for r in steps)} of {len(steps)} published steps found")
    left.margins(x=0.16)
    left.tick_params(axis="y", length=0)
    names = [*half["groups"]]
    y = np.arange(len(names) + 1 + len(half["gases"]))[::-1]
    lines = [(formula(OBSERVED[n]), f"after {half['groups'][n]} O₃", True) for n in names]
    lines += [("", "", None)]
    lines += [(formula(r["gas"]), r["found"], r["found"] != "not found") for r in half["gases"]]
    for at, (name, said, good) in zip(y, lines):
        if good is None:
            continue
        right.scatter([0.05], [at], s=60, color=SERIES[0] if good else "white",
                      edgecolor=SERIES[0] if good else MUTED, zorder=3)
        right.annotate(name, (0.13, at), va="center", fontsize=8)
        right.annotate(said, (0.52, at), va="center", fontsize=7.5, color=INK)
    right.annotate("gases in mass spectra", (0.0, y[len(names)]), va="center", fontsize=8,
                   fontweight="bold")
    right.set(xlim=(0, 1), ylim=(-0.7, y[0] + 0.7), title="Groups in infrared")
    right.set_axis_off()
    bundle.figure("fig1_literature_mechanism_recall", fig,
                  "Left: the published steps of trimethylaluminum and ozone, all found, with the "
                  "published activation free energies. Right: what experiments saw and what "
                  "finds it; ethylene, seen in small amounts, is not found.")


def draw_amides(bundle: Bundle, families: dict, imines: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.4), width_ratios=(1.35, 1))
    y = np.arange(len(FAMILIES))[::-1]
    for k, name in enumerate(families):
        values = [families[name][f] for f in FAMILIES]
        bars = left.barh(y + 0.19 * (1 - 2 * k), values, height=0.34, color=SERIES[k],
                         label=formula(WHAT[name]))
        bar_values(left, bars, [str(v) for v in values], horizontal=True)
    left.set_yticks(y, FAMILIES.values())
    left.set(xlabel="distinct steps", title="First steps by mechanism")
    left.tick_params(axis="y", length=0)
    left.margins(x=0.1)
    rows = [("CH₂=NMe\nfrom TDMAT", imines["TDMAT"][0][1], 0),
            ("MeN=CHMe\nfrom TEMAZ", imines["TEMAZ"][0][1], 1),
            ("CH₂=NEt\nfrom TEMAZ", imines["TEMAZ"][1][1], 1)]
    y = np.arange(len(rows))[::-1]
    bars = right.barh(y, [r[1] for r in rows], height=0.5, color=[SERIES[r[2]] for r in rows])
    bar_values(right, bars, [str(r[1]) for r in rows], horizontal=True)
    right.set_yticks(y, [r[0].replace("\\\n", "\n") for r in rows])
    right.set(xlabel="hydrogens that can go to the metal", title="Imines lost with M-H")
    right.tick_params(axis="y", length=0)
    right.margins(x=0.12)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=2)
    bundle.figure("fig2_tdmat_vs_temaz_decomposition", fig,
                  "Left: distinct first steps of the two bound amides. Right: the imines of "
                  "β-hydrogen elimination and the hydrogens that make them.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Published deposition and decomposition mechanisms, found again", args)
    steps, half = published_steps(bundle), ozone_half(bundle)
    slabs, networks, families, imines = amide_networks(bundle)
    file = handoff(bundle, slabs, networks, args.quick)
    draw_recall(bundle, steps, half)
    draw_amides(bundle, families, imines)
    bundle.say("Trimethylaluminum and ozone, step by step", markdown_table(steps),
               "`others` counts the other states as many bond changes give. `*`: held by two "
               "atoms. The barriers are the published activation free energies on molecules.")
    bundle.say("Groups and gases seen", markdown_table([
        dict(group=OBSERVED[k], ozone_needed=n) for k, n in half["groups"].items()]),
        markdown_table(half["gases"]),
        "CO comes from no family for oxidants, only from the search over all bond changes; its "
        "published barrier, 3.39 eV, says why it is little. Ethylene, seen in small amounts, "
        "needs a C-C bond between two methyls, which neither search is given.")
    bundle.say("Two amides", markdown_table([
        dict(precursor=n, **{f: families[n][f] for f in FAMILIES}) for n in families]),
        "Both have hydrogens on the carbon next to N, so both can lose an imine: CH2=NMe from "
        "a dimethylamide. Only the ethyl group gives MeN=CHMe, a shift of an alkyl, and "
        "ethylene. The infrared study of the Ti ethylmethylamide "
        "writes CH2=NEt, from the N-methyl, as the likely imine, and names M-N-C rings; that "
        "of the dimethylamide on Si(100) sees C-H and C-N bonds break.")
    bundle.say("Hand-off", markdown_table([file["channels"]]),
               f"`data/handoff.json`, format `{file['schema']}`; no step has energies.")
    bundle.say("Sources", cited("kayanuma2021", "goldstein2008", "rose2010", "rodriguez2008",
                                "kim2006"))
    return bundle.close(dict(steps=steps, ozone_half=half, families={
        k: dict(v) for k, v in families.items()}, imines=imines, handoff=file), steps)


if __name__ == "__main__":
    raise SystemExit(main())
