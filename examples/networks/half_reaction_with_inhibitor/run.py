"""A reaction network beside an inhibitor, without and with the roles of the atoms.

    python examples/networks/half_reaction_with_inhibitor/run.py [--out DIR] [--quick]

Pt(111) with three hydroxyls and one methoxy, which is there to keep a precursor off;
TiCl4 and Al(CH3)3 from the gas.  Bonds and structures only: no energy is computed.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table, verdict_record
from _common.plotting import (
    INK,
    MUTED,
    PALE,
    SERIES,
    bar_values,
    draw_atoms,
    formula,
    panels,
)
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from srxnkit.geometry import network_structures
from srxnkit.graphs import AtomRole, StructureRoles, attach_roles, read_roles
from srxnkit.graphs.bonds import graph_data, molecule_bonds
from srxnkit.networks import (
    EnumerationSettings,
    enumerate_network,
    half_reaction_network,
)
from srxnkit.networks.drawings import paths_html
from srxnkit.numerics import rotation_about
from srxnkit.reactions import BondChange, Molecule, NetworkState
from srxnkit.validation.role_checks import inhibitor_intact

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
METAL, HYDROXYLS, METHOXY = range(8), range(8, 14), range(14, 19)
FAMILY = {"molecular_adsorption": "adsorption", "hydrogen_transfer": "proton transfer",
          "ligand_exchange": "exchange, HCl leaves"}
ROLE_COLOR = {"substrate": PALE, "reactive_group": SERIES[0], "inhibitor": SERIES[1]}


def turned(vector, degrees):
    return rotation_about([0.0, 0.0, 1.0], np.deg2rad(degrees)) @ np.asarray(vector, float)


def blocked_surface() -> Atoms:
    """The slab with its roles: the three hydroxyls go into one another when it is
    turned by 120 degrees about the methoxy."""
    slab = fcc111("Pt", (2, 2, 2), a=4.8, vacuum=9.0)
    top = slab.positions[4:].copy()
    for k, atom in enumerate((1, 3, 2)):
        slab += Atoms("OH", top[atom] + [[0, 0, 2.0], turned([0.75, 0, 2.6], 330 + 120 * k)])
    slab += Atoms("OCH3", top[0] + [[0, 0, 2.0], [0, 0, 3.43],
                                    *(turned([1.03, 0, 3.8], 30 + 120 * k) for k in range(3))])
    slab.set_constraint(FixAtoms(range(4)))
    attach_roles(slab, StructureRoles.from_atoms(
        {AtomRole.SUBSTRATE: METAL, AtomRole.REACTIVE_GROUP: HYDROXYLS,
         AtomRole.INHIBITOR: METHOXY}, groups={"methoxy": METHOXY}, frozen=range(4)))
    return slab


def titanium_chloride() -> Atoms:
    s = 2.17 / 3**0.5
    return Atoms("TiCl4", [[0, 0, 0], [s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]])


def trimethylaluminum() -> Atoms:
    x = [np.zeros(3)]
    for degrees in (0, 120, 240):
        out, side = turned([1, 0, 0], degrees), turned([0, 1, 0], degrees)
        x.append(1.96 * out)
        x += [2.32 * out + 1.03 * (np.cos(a) * side + np.sin(a) * np.array([0, 0, 1.0]))
              for a in 2 * np.pi * np.arange(3) / 3]
    return Atoms("Al" + "CH3" * 3, x)


def one_step(slab, precursor, roles) -> dict:
    """Every way to break and form up to two bonds, one step from the start."""
    state = NetworkState.from_graph(dict(enumerate(slab.symbols)), molecule_bonds(slab))
    family = BondChange(molecules=(Molecule.from_graph(graph_data(precursor), center=0),),
                        reach=5)
    began = time.perf_counter()
    network = enumerate_network(state, [family], framework=METAL, roles=roles,
                                options=EnumerationSettings(max_depth=1))
    seconds = time.perf_counter() - began
    before, inhibitor = network.states[network.root].bonds, set(METHOXY)
    touched = [s for s in network.states.values()
               if any(inhibitor & set(bond) for bond in before ^ s.bonds)]
    return dict(network=network, seconds=seconds, states=len(network.states),
                violations=len(touched), touched=touched)


def pruning(bundle: Bundle, slab, precursors: dict) -> list:
    roles, rows = read_roles(slab), []
    for name, precursor in precursors.items():
        free, guided = (one_step(slab, precursor, r) for r in (None, roles))
        bundle.check(f"roles.pruned {name}", free["violations"] > 50 and not guided["violations"],
                     f"{name}: steps that change a bond of the inhibitor, none with roles",
                     value=guided["violations"], expected="0; more than 50 without")
        inhibitor = set(METHOXY)
        held = inhibitor | set(METAL)
        root = free["network"].states[free["network"].root].bonds
        wanted = {frozenset(root ^ s.bonds) for s in free["network"].states.values()
                  if not any(held & set(b) for b in root ^ s.bonds)}
        found = {frozenset(root ^ s.bonds) for s in guided["network"].states.values()}
        bundle.check(f"roles.nothing_lost {name}", wanted == found,
                     f"{name}: with roles every other step is still there",
                     value=len(found), expected=f"{len(wanted)} states")
        rows += [dict(precursor=name, roles=said, states=r["states"],
                      inhibitor_changed=r["violations"], seconds=round(r["seconds"], 3))
                 for said, r in (("without", free), ("with", guided))]
        if name == "TiCl4":
            broken = inhibitor_intact(roles, root, free["touched"][0].bonds,
                                      symbols=free["touched"][0].symbols)
    return rows, broken


def built_network(bundle: Bundle, slab, precursor) -> tuple:
    """Two steps by the reaction families of a half-reaction, each state built."""
    network = half_reaction_network(slab, precursor, max_depth=2, reach_A=4.0)
    built = network_structures(network, slab, {precursor.get_chemical_formula(): precursor})
    before = [b for b in molecule_bonds(slab) if set(b) & set(METHOXY)]
    wrong, broken = [], []
    for key, made in built.items():
        name, atoms = network.names[key].replace("*", "start"), made["atoms"]
        if made["mismatched"] or not made["placement"].ok:
            wrong.append(name)
        # an atom keeps its id when others leave with the gas, not its place in the list
        ids = made["ids"]
        after = [(ids[i], ids[j]) for i, j in molecule_bonds(atoms)
                 if {ids[i], ids[j]} & set(METHOXY)]
        held = [ids.index(i) for i in METHOXY]
        if (not inhibitor_intact(read_roles(slab), before, after).ok
                or read_roles(atoms).of("inhibitor") != set(held)
                or not np.allclose(atoms.positions[held], slab.positions[METHOXY])):
            broken.append(name)
        bundle.structure(f"state_{name}", atoms, state=network.describe(key).replace("*", "·"),
                         depth=network.depth[key])
    bundle.structure("start", slab)
    bundle.check("structures.bonds", not wrong, "every structure has the bonds of its state",
                 value=len(wrong), expected="0 without")
    bundle.check("structures.inhibitor_intact", not broken,
                 "the inhibitor is whole and in its place in every structure",
                 value=len(broken), expected="0 broken")
    balance = network.verdicts[0]
    bundle.check("network.atom_balance", balance.ok, "no step makes or loses an atom")
    return network, built


def draw_pruning(bundle: Bundle, rows: list) -> None:
    fig, axes = panels(1, 3, (7.2, 2.8))
    names = list(dict.fromkeys(r["precursor"] for r in rows))
    for ax, (key, title, unit, form) in zip(axes, (
            ("states", "States one step away", "states", "{}"),
            ("inhibitor_changed", "Inhibitor taken apart", "states", "{}"),
            ("seconds", "Time to list them", "seconds", "{:.2f}"))):
        for k, said in enumerate(("without", "with")):
            values = [r[key] for r in rows if r["roles"] == said]
            bars = ax.bar(np.arange(len(names)) + 0.34 * (k - 0.5), values, width=0.31,
                          color=(PALE, SERIES[0])[k], label=f"{said} roles")
            bar_values(ax, bars, [form.format(v) for v in values])
        ax.set_xticks(range(len(names)), [formula(n) for n in names])
        ax.set(title=title, ylabel=unit, xlim=(-0.6, len(names) - 0.4))
        ax.tick_params(axis="x", length=0)
        ax.margins(y=0.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    bundle.figure("fig1_role_pruning", fig,
                  "Every way to break and form up to two bonds, one step from the blocked "
                  "surface, listed without and with the roles of its atoms.")


def draw_network(bundle: Bundle, slab, network) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 4.3), width_ratios=(1, 1.9))
    roles = read_roles(slab)
    draw_atoms(left, slab, depth_A=6.0, pad_A=1.6,
               colors=[ROLE_COLOR[str(roles.by_atom[i])] for i in range(len(slab))])
    left.set_title("The surface by role")
    left.legend(handles=[Line2D([], [], ls="none", marker="o", markersize=8, color=c,
                                label=text) for text, c in (
        ("hydroxyl, reacts", SERIES[0]), ("methoxy inhibitor, protected", SERIES[1]),
        ("Pt, protected", PALE))], loc="upper center", bbox_to_anchor=(0.5, -0.02))

    # a column for each depth; the states of the second above those they come from
    columns = {}
    for key, depth in network.depth.items():
        columns.setdefault(depth, []).append(key)
    at = {}
    for depth, keys in columns.items():
        for k, key in enumerate(keys):
            at[key] = (depth, (len(keys) - 1) / 2 - k if depth else 0.0)
    spread = {1: 3.6, 2: 1.0}
    at = {k: (d, y * spread.get(d, 1.0)) for k, (d, y) in at.items()}
    colors = dict(zip(FAMILY, (SERIES[6], MUTED, SERIES[2])))
    order = {key: n for n, key in enumerate(network.states)}
    for edge in network.edges:
        if order[edge.source] > order[edge.target]:
            continue                            # the way back of a step already drawn
        a, b = at[edge.source], at[edge.target]
        same = a[0] == b[0]
        right.add_patch(FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=9, color=colors[edge.family], lw=1.3,
            shrinkA=13, shrinkB=13, connectionstyle="arc3,rad=0.35" if same else "arc3",
            zorder=2))
    for key, (x, y) in at.items():
        gas = network.states[key].gas_dict
        right.scatter(x, y, s=430, color="white", edgecolor=INK, lw=1.2, zorder=3)
        right.text(x, y, "start" if key == network.root else network.names[key],
                   ha="center", va="center", fontsize=7, zorder=4)
        if x == 2:
            text = "Ti on O, HCl left" if gas.get("ClH") else "Ti on O, H moved"
            right.annotate(text, (x, y), xytext=(14, 0), textcoords="offset points",
                           va="center", fontsize=7.5)
    rows = max(len(keys) for keys in columns.values())
    right.set(xlim=(-0.2, 2.85), ylim=(-rows / 2 - 0.2, rows / 2 + 0.2),
              title=f"{len(network.states)} states two steps deep")
    right.set_axis_off()
    fig.legend(handles=[Line2D([], [], color=c, label=FAMILY[f]) for f, c in colors.items()],
               loc="outside lower right", ncols=3)
    bundle.figure("fig2_reaction_network", fig,
                  "Left: the surface from above, by role. Right: the network of TiCl4 on it, "
                  "states that the symmetry of the surface makes alike drawn once; steps "
                  "backward are not drawn.")


def structural_formulas(bundle: Bundle, network) -> bool:
    """A page with the routes as structural formulas; needs RDKit."""
    released = next(k for k, s in network.states.items() if s.gas_dict.get("ClH") == 1)
    moved = next(e.target for e in network.edges if e.family == "hydrogen_transfer"
                 and network.parents[e.target] == e.source)
    try:
        page = paths_html(network, {"HCl leaves": released, "a proton moves": moved},
                          title="TiCl4 beside an inhibitor")
    except ImportError:
        return False
    bundle.path("figures/routes.html").write_text(page, encoding="utf-8")
    return True


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "A reaction network guided by the roles of atoms", args)
    slab = blocked_surface()
    precursors = {"TiCl4": titanium_chloride()}
    if not args.quick:
        precursors["Al(CH3)3"] = trimethylaluminum()
    rows, broken = pruning(bundle, slab, precursors)
    network, built = built_network(bundle, slab, precursors["TiCl4"])
    draw_pruning(bundle, rows)
    draw_network(bundle, slab, network)
    drawn = structural_formulas(bundle, network)

    states = [dict(state=network.names[k], depth=network.depth[k],
                   gas=" ".join(f"{n:+d} {f}" for f, n in s.gas_dict.items()) or None,
                   reached_by=next((e.family for e in network.edges if e.target == k
                                    and e.source == network.parents.get(k)), None),
                   ways=next((e.paths for e in network.edges if e.target == k
                              and e.source == network.parents.get(k)), None))
              for k, s in network.states.items()]
    bundle.say("Without and with roles", markdown_table(rows),
               "Without roles the first such step gives the verdict "
               f"`{broken.id}`: **{broken.severity.name}**, {broken.detail}.")
    bundle.say("The network", markdown_table(states), "`*` is the start; `ways` counts the "
               "equivalent moves from one representative of the state before.",
               "The routes as structural formulas: [routes.html](figures/routes.html)."
               if drawn else "RDKit is not installed: no structural formulas.")
    return bundle.close(dict(
        pruning=rows, inhibitor_verdict_without_roles=verdict_record(broken),
        network=dict(states=states, structures=len(built), steps=[dict(
            source=network.names[e.source], target=network.names[e.target], family=e.family,
            ways=e.paths) for e in network.edges]), structural_formulas=drawn), rows)


if __name__ == "__main__":
    raise SystemExit(main())
