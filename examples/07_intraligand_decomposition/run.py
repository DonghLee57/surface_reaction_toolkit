"""How three precursors on silica fall apart by heat: the ways, the structures, the barriers.

    python examples/07_intraligand_decomposition/run.py [--out DIR] [--quick]
    python examples/07_intraligand_decomposition/run.py --stage compute \\
        --calculator sevennet:7net-nano --refine-calculator sevennet:7net-mf-ompa

Zr(NEtMe)3, Al(CH3)2 and Ti(OiPr)3 on an oxygen of a silica cluster.  The first stage uses
bonds and structures only, no energy; the second a potential the user has installed.
"""

from __future__ import annotations

import logging
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import (
    BAD,
    INK,
    SERIES,
    bar_values,
    draw_bonds,
    element_marks,
    flat_view,
    formula,
    panels,
    plt,
)

from srxnkit.atoms import (
    connected_path,
    load_umlip,
    refine_barrier_with_calculator,
    relax_to_minimum,
)
from srxnkit.atoms.band_start import idpp_images, start_report
from srxnkit.geometry import embed_graph
from srxnkit.graphs import AtomRole, StructureRoles, attach_roles, read_roles
from srxnkit.graphs.bonds import connected_pieces, molecule_bonds
from srxnkit.networks import (
    compare_with_bond_changes,
    decomposition_network,
    step_ends,
)
from srxnkit.paths import NEBSettings, ligand_images
from srxnkit.saddles import DimerSettings, FollowingSettings
from srxnkit.validation.role_checks import role_integrity
from srxnkit.validation.transition_checks import band_start_sound

NAME = Path(__file__).resolve().parent.name
METHYL = ("C", ["H", "H", "H"])
ETHYL = ("C", [METHYL, "H", "H"])
ISOPROPYL = ("C", [METHYL, METHYL, "H"])
#: the center and what it holds, as a tree
PRECURSORS = {"TEMAZ": ("Zr", [("N", [ETHYL, METHYL])] * 3), "TMA": ("Al", [METHYL] * 2),
              "TTIP": ("Ti", [("O", [ISOPROPYL])] * 3)}
WHAT = {"TEMAZ": "O-Zr(NEtMe)3", "TMA": "O-Al(CH3)2", "TTIP": "O-Ti(OiPr)3"}
#: (HO)3Si-, below the oxygen that holds the center
CLUSTER = ("Si", [("O", ["H"])] * 3)
MECHANISMS = {"beta_h_elimination": "β-H elimination",
              "beta_alkyl_elimination": "β-alkyl elimination",
              "alpha_abstraction": "α-H abstraction or shift",
              "metallaziridine": "metallaziridine",
              "six_center_elimination": "H from the third atom",
              "intraligand_cleavage": "C-N or C-O cleavage",
              "reductive_elimination": "reductive elimination",
              "homolysis": "homolysis (radicals)"}
#: what the second figure shows: precursor, mechanism, part of the label, title
SHOWN = (("TEMAZ", "metallaziridine", "Zr(N-C-H)", "Zr-N-C ring + amine"),
         ("TEMAZ", "beta_h_elimination", "held", "imine held, Zr-H"),
         ("TMA", "alpha_abstraction", "Al=C + C-H", "Al=CH2 + CH4"),
         ("TTIP", "six_center_elimination", "-> O-H +", "Ti-OH + propene"))
IMAGES = 7
#: the minima: a molecule that has left lies on a surface almost flat
RELAX = FollowingSettings(fmax=0.02)


def grown(tree, symbols: list, bonds: list, parent: int | None = None) -> None:
    """The atoms and bonds of ``tree`` behind those there are."""
    element, children = tree if isinstance(tree, tuple) else (tree, [])
    me = len(symbols)
    symbols.append(element)
    if parent is not None:
        bonds.append((parent, me))
    for child in children:
        grown(child, symbols, bonds, me)


def on_silica(tree) -> Atoms:
    """``tree`` on the oxygen of the cluster, atom 0, from its bonds alone, with roles."""
    symbols, bonds = ["O"], []
    grown(CLUSTER, symbols, bonds, 0)
    center = len(symbols)
    grown(tree, symbols, bonds, 0)
    x = 3.0 * np.random.default_rng(1).normal(size=(len(symbols), 3))
    x[:, 2] = np.where(np.arange(len(x)) < center, -1, 1) * (abs(x[:, 2]) + 3.0)
    x[0] = 0.0
    made = embed_graph(x, symbols, bonds, range(1, len(x)), known_bonds=(), restarts=20)
    atoms = Atoms(symbols, made.positions)
    atoms.set_constraint(FixAtoms(range(1, center)))
    ligands = connected_pieces(range(center + 1, len(x)), bonds)
    return attach_roles(atoms, StructureRoles.from_atoms(
        {AtomRole.SUBSTRATE: range(center), AtomRole.PRECURSOR: [center],
         AtomRole.LIGAND: range(center + 1, len(x))},
        groups={f"ligand{k + 1}": p for k, p in enumerate(ligands)}, frozen=range(1, center)))


def first_images(initial: Atoms, final: Atoms) -> dict:
    """``{how: (images, report, verdict)}`` of a band between two structures."""
    x = ligand_images(initial.positions, final.positions, initial.get_chemical_symbols(),
                      molecule_bonds(initial), molecule_bonds(final), n_images=IMAGES,
                      roles=read_roles(initial))
    around = []
    for positions in x:
        around.append(initial.copy())
        around[-1].set_positions(positions, apply_constraint=False)
    out = {}
    for how, images in (("ligands", around), ("idpp", idpp_images(initial, final, IMAGES))):
        report = start_report(images)
        out[how] = images, report, band_start_sound(report, how, how)
    return out


def enumerated(bundle: Bundle, slabs: dict, quick: bool) -> dict:
    """The network of each precursor, held against its roles and, but for the larger ones
    with ``quick``, against every step that valence allows."""
    networks = {}
    for name, slab in slabs.items():
        network = networks[name] = decomposition_network(slab, include_radicals=True)
        roles, root = read_roles(slab), network.states[network.root]
        broken = [k for k, s in network.states.items() if not role_integrity(
            roles, root.bonds, s.bonds, symbols=root.symbols).ok]
        bundle.check(f"roles.substrate_intact {name}", not broken,
                     f"{name}: no step touches a bond of the surface", value=len(broken),
                     expected="0 states")
        bundle.check(f"network.atom_balance {name}", network.verdicts[0].ok,
                     f"{name}: no step makes or loses an atom")
        if quick and name != "TMA":
            continue
        covered = compare_with_bond_changes(network)
        bundle.check(f"decomposition.closed_shell_steps {name}", covered.verdict.ok,
                     f"{name}: every closed-shell step is one of {len(covered.shared)} + "
                     f"{len(covered.only_bond_changes)} that valence allows",
                     value=len(covered.only_families), expected="0 others")
    found = {name: {e.family for e in network.edges} for name, network in networks.items()}
    wanted = {"beta_h_elimination", "metallaziridine"}
    bundle.check("mechanisms.amide", wanted <= found["TEMAZ"],
                 "TEMAZ loses an imine and closes a metallaziridine")
    bundle.check("mechanisms.methyl", "alpha_abstraction" in found["TMA"]
                 and "beta_h_elimination" not in found["TMA"],
                 "TMA, without a second carbon, has alpha but no beta-H steps")
    bundle.check("mechanisms.alkoxide", {"six_center_elimination", "intraligand_cleavage"}
                 <= found["TTIP"], "Ti(OiPr)3 loses propene and breaks its C-O bond")
    return networks


def embedded(bundle: Bundle, slabs: dict, networks: dict, quick: bool) -> list:
    """The two ends and the first images of the steps; with ``quick`` one of each kind."""
    rows = []
    for name, network in networks.items():
        seen: set = set()
        shown = [(m, part) for p, m, part, _ in SHOWN if p == name]
        for edge in network.edges:
            chosen = any(edge.family == m and part in edge.label for m, part in shown)
            if quick and not chosen and edge.family in seen:
                continue
            seen.add(edge.family)
            initial, final, placement = step_ends(network, slabs[name], edge)
            starts = first_images(initial, final)
            state = network.names[edge.target]
            bundle.structure(f"{name}_{state}", final, mechanism=edge.family,
                             step=edge.label.replace("->", "to"))
            sound = {how: verdict.ok for how, (_, _, verdict) in starts.items()}
            rows.append(dict(
                precursor=name, state=state, mechanism=edge.family, step=edge.label,
                gas=" ".join(network.states[edge.target].gas_dict) or None, ways=edge.paths,
                open_shell=edge.open_shell, bonds_right=placement.ok,
                ligands_sound=sound["ligands"], idpp_sound=sound["idpp"],
                ligands_stretch=starts["ligands"][1].stretch,
                idpp_stretch=starts["idpp"][1].stretch,
                ligands_closest=starts["ligands"][1].closest,
                idpp_closest=starts["idpp"][1].closest, edge=edge, final=final, initial=initial))
    wrong = [r for r in rows if not r["bonds_right"]]
    bundle.check("structures.bonds", not wrong, "every product is built with its own bonds",
                 value=len(wrong), expected="0 without")
    neither = [r for r in rows if not (r["ligands_sound"] or r["idpp_sound"])]
    bundle.check("band_start.sound", not neither,
                 "every step has first images that keep atoms apart and bonds whole",
                 value=len(neither), expected="0 without")
    return rows


def draw_mechanisms(bundle: Bundle, networks: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 4.9), width_ratios=(1, 1.25))
    count = {n: Counter(e.family for e in net.edges) for n, net in networks.items()}
    y = np.arange(len(MECHANISMS))[::-1]
    for k, name in enumerate(networks):
        values = [count[name][m] for m in MECHANISMS]
        bars = left.barh(y + 0.27 * (1 - k), values, height=0.24, color=SERIES[k],
                         label=formula(WHAT[name]))
        bar_values(left, bars, [str(v) for v in values], horizontal=True)
    left.set_yticks(y, [textwrap.fill(m, 15) for m in MECHANISMS.values()])
    left.set(title="Distinct steps", xlabel="steps")
    left.tick_params(axis="y", length=0)
    left.margins(x=0.12)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=3)

    network = networks["TEMAZ"]
    groups = [(m, [e for e in network.edges if e.family == m]) for m in MECHANISMS]
    groups = [(m, edges) for m, edges in groups if edges]
    rows = sum(len(edges) for _, edges in groups)
    middle, at = (rows - 1) / 2, 0
    for mechanism, edges in groups:
        here = -(at + (len(edges) - 1) / 2)
        color = BAD if edges[0].open_shell else SERIES[0]
        right.plot([0.0, 0.42], [-middle, here], color=color, lw=1.1, zorder=1)
        right.annotate(textwrap.fill(MECHANISMS[mechanism], 15), (0.46, here), va="center",
                       fontsize=7)
        for edge in edges:
            right.plot([1.02, 1.28], [here, -at], color=color, lw=1.1, zorder=1)
            gas = " + ".join(network.states[edge.target].gas_dict)
            label = f"{network.names[edge.target]}: " + (
                f"{formula(gas)} leaves" if gas else "nothing leaves")
            right.annotate(label, (1.31, -at), va="center", fontsize=7)
            at += 1
    right.scatter([0], [-middle], s=430, color="white", edgecolor=INK, lw=1.2, zorder=3)
    right.annotate("start", (0, -middle), ha="center", va="center", fontsize=7, zorder=4)
    right.set(xlim=(-0.15, 2.15), ylim=(-rows + 0.3, 0.8),
              title=formula(f"{WHAT['TEMAZ']}: one step from the start"))
    right.set_axis_off()
    bundle.figure("fig1_decomposition_mechanisms", fig,
                  "Left: distinct first steps of each precursor by mechanism; like ligands and "
                  "hydrogens are counted once. Right: the network of the zirconium amide; red "
                  "steps make radicals.")


def draw_channels(bundle: Bundle, rows: list) -> None:
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(2, 4, height_ratios=(1.35, 1))
    chosen = [next(r for r in rows if r["precursor"] == p and r["mechanism"] == m
                   and part in r["step"]) for p, m, part, _ in SHOWN]
    for k, (row, (precursor, *_, title)) in enumerate(zip(chosen, SHOWN)):
        ax, atoms = fig.add_subplot(grid[0, k]), row["final"]
        bonds = molecule_bonds(atoms)
        changed = set(bonds) - set(molecule_bonds(row["initial"]))
        held = read_roles(atoms).of("substrate") - {0, 1}
        kept = [i for i in range(len(atoms)) if i not in held]
        place = {i: n for n, i in enumerate(kept)}
        inside = [(place[i], place[j]) for i, j in bonds if i in place and j in place]
        up = atoms.positions[kept[2]] - atoms.positions[0]
        draw_bonds(ax, [atoms.symbols[i] for i in kept], flat_view(atoms.positions[kept], up),
                   inside, marked=[(place[i], place[j]) for i, j in changed])
        ax.set_title(f"{precursor}\n{formula(title)}", fontsize=8)
    fig.legend(handles=element_marks([s for r in chosen for s in r["final"].symbols]),
               loc="outside upper center", ncols=8)
    names = [formula(title) for *_, title in SHOWN]
    for ax, key, title, limit in (
            (fig.add_subplot(grid[1, :2]), "closest", "Closest two atoms on the way", None),
            (fig.add_subplot(grid[1, 2:]), "stretch", "Longest a kept bond gets", 1.0)):
        for k, (how, said) in enumerate((("ligands", "ligands go around"), ("idpp", "IDPP"))):
            values = [r[f"{how}_{key}"] for r in chosen]
            bars = ax.barh(np.arange(4)[::-1] + 0.2 * (1 - 2 * k), values, height=0.36,
                           color=SERIES[k], label=said)
            bar_values(ax, bars, [f"{v:.2f}" for v in values], horizontal=True)
        ax.set_yticks(np.arange(4)[::-1], names if key == "closest" else [""] * 4)
        ax.set(title=title, xlabel="over the covalent radii" if limit is None
               else "over its length at the ends")
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.14)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    bundle.figure("fig2_embedded_channels", fig,
                  "Above: four products as built from their bonds, not relaxed; the bonds the "
                  "step made in blue, only the Si-O of the surface drawn. Below: the first "
                  f"{IMAGES} images of a band to each, made two ways.")


def computed(bundle: Bundle, args, slabs: dict, networks: dict) -> list:
    """The barriers of each step asked for, by the fast potential and then the accurate one:
    as many as there are intermediates on the way, and one."""
    fast = load_umlip(args.calculator, device=args.device)
    accurate = load_umlip(args.refine_calculator, device=args.device) \
        if args.refine_calculator else None
    bundle.potentials += [h.provenance for h in (fast, accurate) if h]
    names = list(slabs) if args.precursor == "all" else [args.precursor]
    rows = []
    for name in names:
        network = networks[name]
        edges = [e for e in network.edges if args.mechanism in ("all", e.family)
                 and args.state in ("all", network.names[e.target])]
        if not edges:
            continue
        start = relax_to_minimum(slabs[name], fast.calculator, verify=False,
                                 settings=RELAX)["atoms"]
        for edge in edges:
            tag = f"{name}_{network.names[edge.target]}"
            _, final, _ = step_ends(network, start, edge)
            final = relax_to_minimum(final, fast.calculator, verify=False,
                                     settings=RELAX)["atoms"]
            found = connected_path(
                start, final, fast.calculator, relabel=False, identity="bond_graph",
                settings=NEBSettings(n_images=IMAGES, fmax=0.05, max_steps=500),
                refine_settings=DimerSettings(fmax=0.02), tag=tag)
            bundle.report.absorb(found["guards"], source=tag)
            shared = dict(precursor=name, state=network.names[edge.target],
                          mechanism=edge.family, step=edge.label)
            if found["chain"] is None:
                rows.append(dict(shared, part="not joined", trusted=False))
                continue
            chain, energies = found["atoms"], found["chain"]["energies_eV"]
            bundle.structure(f"{tag}_path", chain)
            parts = len(chain) // 2
            for k in range(parts):
                low, top, end = energies[2 * k:2 * k + 3]
                row = dict(shared, part=f"{k + 1} of {parts}", start_eV=low - energies[0],
                           barrier_eV=top - low, reverse_barrier_eV=top - end,
                           refined_barrier_eV=None, refined_reverse_barrier_eV=None,
                           trusted=found["trusted"])
                if accurate:
                    refined = refine_barrier_with_calculator(
                        dict(atoms=chain[2 * k + 1], images=chain[2 * k:2 * k + 3],
                             initial_barrier_eV=top - low, final_barrier_eV=top - end),
                        accurate, fast_calculator=fast, identity="bond_graph",
                        relax_settings=RELAX, open_shell=edge.open_shell, tag=f"{tag}_{k + 1}")
                    bundle.report.absorb(refined["guards"], source=f"{tag}_{k + 1}")
                    bundle.structure(f"{tag}_{k + 1}_refined", refined["images"])
                    row.update(refined_barrier_eV=refined["initial_barrier_eV"],
                               refined_reverse_barrier_eV=refined["final_barrier_eV"],
                               trusted=refined["trusted"])
                rows.append(row)
    if not rows:
        raise SystemExit("no such step: see the table in summary.md of --stage build")
    return rows


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv, options={
        "--stage": dict(choices=("build", "compute"), default="build",
                        help="structures only, or barriers too (default: %(default)s)"),
        "--calculator": dict(help="the fast potential, as srxnkit.atoms.load_umlip names it"),
        "--refine-calculator": dict(help="the accurate one; without it nothing is refined"),
        "--device": dict(default="auto", help="cpu, cuda, ... (default: %(default)s)"),
        "--precursor": dict(choices=(*PRECURSORS, "all"), default="TMA"),
        "--mechanism": dict(choices=(*MECHANISMS, "all"), default="all"),
        "--state": dict(default="S1", help="the product in the table, S1, S2, ... or all")})
    if args.stage == "compute" and not args.calculator:
        raise SystemExit("--stage compute needs --calculator, sevennet:7net-nano for one")
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "How precursors on a surface fall apart", args)
    slabs = {name: on_silica(tree) for name, tree in PRECURSORS.items()}
    for name, slab in slabs.items():
        bundle.structure(f"{name}_start", slab)
    networks = enumerated(bundle, slabs, args.quick)
    steps = embedded(bundle, slabs, networks, args.quick)
    draw_mechanisms(bundle, networks)
    draw_channels(bundle, steps)
    table = [{k: v for k, v in r.items() if k not in ("edge", "initial", "final")}
             for r in steps]
    short = ("precursor", "state", "mechanism", "step", "gas", "ways")
    bundle.say("Steps", markdown_table([{k: r[k] for k in short} for r in table]),
               "`ways` counts the like ligands and hydrogens that give the same product. The "
               "structures are starting guesses, not minima; no energy is computed.")
    sound = {how: sum(r[f"{how}_sound"] for r in table) for how in ("ligands", "idpp")}
    bundle.say("First images", f"Of {len(table)} steps, {sound['ligands']} have sound first "
               f"images when the ligands go around, {sound['idpp']} by IDPP.")
    results = dict(steps=table, first_images_sound=sound, barriers=[])
    if args.stage == "compute":
        results["barriers"] = computed(bundle, args, slabs, networks)
        bundle.say("Barriers", markdown_table(results["barriers"]))
    return bundle.close(results, table)


if __name__ == "__main__":
    raise SystemExit(main())
