"""The second half of a cycle: what water or ozone does to the ligands a precursor left.

    python examples/networks/second_half_reaction/run.py [--out DIR] [--quick]

Al(CH3)3 on one hydroxyl of Al(111), then water until the surface is a hydroxyl again, or ozone;
and both molecules at once.  Bonds and structures only: no energy is computed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.data import atomic_numbers
from ase.formula import Formula

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.clusters import METHYL, free_molecule
from _common.plotting import (
    INK,
    MUTED,
    PALE,
    SERIES,
    bar_values,
    draw_atoms,
    element_marks,
    formula,
    panels,
)
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from srxnkit.geometry import network_structures
from srxnkit.graphs import AtomRole, StructureRoles, attach_roles
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.networks import (
    coadsorbed_network,
    coreactant_network,
    half_reaction_network,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
METAL = range(8)
PRECURSOR = free_molecule(("Al", [METHYL] * 3))
WATER = Atoms("OH2", [(0, 0, 0), (0.76, 0.59, 0), (-0.76, 0.59, 0)])
OZONE = Atoms("O3", [(0, 0, 0), (1.09, 0.67, 0), (-1.09, 0.67, 0)])
FAMILY = {"molecular_adsorption": "water binds", "ligand_exchange": "exchange, CH4 leaves"}


def hydroxylated_slab() -> Atoms:
    """Al(111), 2x2 and two layers, with one hydroxyl on an atom."""
    slab = fcc111("Al", (2, 2, 2), vacuum=10.0)
    x = slab.positions
    top = x[x[:, 2] > x[:, 2].max() - 0.1][0].copy()
    slab += Atoms("OH", [top + [0, 0, 1.85], top + [0.75, 0, 2.4]])
    slab.set_constraint(FixAtoms(METAL))
    return slab


def gas_text(state) -> str:
    """What the state took from the gas and gave to it."""
    return ", ".join(f"{n:+d} {f}" for f, n in state.gas_dict.items()) or "-"


def electrons(molecule: str) -> int:
    return sum(atomic_numbers[a] * n for a, n in Formula(molecule).count().items())


def released(network) -> set:
    return {f for s in network.states.values() for f, n in s.gas_dict.items() if n > 0}


def precursor_half(bundle: Bundle, slab: Atoms) -> tuple:
    """The network of the precursor, and the surface it leaves: one methane gone, two methyls
    on the aluminum, each atom with its role."""
    network = half_reaction_network(slab, PRECURSOR, max_depth=2)
    built = network_structures(network, slab, {"C3H9Al": PRECURSOR})
    key = next(k for k, s in network.states.items() if s.gas_dict.get("CH4") == 1)
    left = built[key]["atoms"]
    center = next(i for i in range(len(METAL), len(left)) if left.symbols[i] == "Al")
    oxygen = next(i for i in range(len(left)) if left.symbols[i] == "O")
    ligands = [i for i in range(len(METAL), len(left)) if i not in (center, oxygen)]
    attach_roles(left, StructureRoles.from_atoms({
        AtomRole.SUBSTRATE: METAL, AtomRole.REACTIVE_GROUP: [oxygen],
        AtomRole.PRECURSOR: [center], AtomRole.LIGAND: ligands}))
    bundle.structure("1_hydroxyl", slab)
    bundle.structure("2_after_precursor", left)
    return network, left


def water_half(bundle: Bundle, left: Atoms) -> tuple:
    """The network of two waters on the methyls, every state built."""
    network = coreactant_network(left, WATER, max_doses=2, max_depth=4)
    built = network_structures(network, left, {"H2O": WATER})
    wrong = [network.names[k] for k, b in built.items()
             if b["mismatched"] or not b["placement"].ok]
    bundle.check("structures.bonds", not wrong and len(built) == len(network.states),
                 "every state is built, with its own bonds", value=len(wrong),
                 expected="0 without")
    for key, b in built.items():
        bundle.structure(f"water_{network.names[key].replace('*', 'start')}", b["atoms"],
                         gas=gas_text(network.states[key]))
    return network, {k: b["atoms"] for k, b in built.items()}


def hydroxyls(atoms: Atoms) -> int:
    """Oxygen atoms with just one hydrogen."""
    count = np.zeros(len(atoms), int)
    for i, j in molecule_bonds(atoms):
        for a, b in ((i, j), (j, i)):
            count[a] += atoms.symbols[a] == "O" and atoms.symbols[b] == "H"
    return int((count == 1).sum())


def closest_apart(atoms: Atoms) -> float:
    """The shortest distance of two atoms that are not bonded, one of them of the adsorbate."""
    apart = atoms.get_all_distances(mic=True)
    np.fill_diagonal(apart, np.inf)
    for i, j in molecule_bonds(atoms):
        apart[i, j] = apart[j, i] = np.inf
    return float(apart[len(METAL):].min())


def closing(bundle: Bundle, slab: Atoms, network, atoms: dict) -> dict:
    """The state with only hydroxyls on the aluminum, and the precursor on it once more."""
    ends = [k for k, s in network.states.items() if s.gas_dict == {"CH4": 2, "H2O": -2}]
    key = max(ends, key=lambda k: hydroxyls(atoms[k]))
    surface = atoms[key]
    again = half_reaction_network(surface, PRECURSOR, max_depth=2)
    regrown = [s for s in again.states.values() if s.gas_dict.get("CH4") == 1]
    bundle.check("cycle.closed", hydroxyls(surface) > 0 and "C" not in surface.symbols
                 and bool(regrown), "water leaves hydroxyls and no carbon, and the precursor "
                 "reacts on them again", value=hydroxyls(surface), expected="above 0")
    bundle.structure("3_after_water", surface)
    return dict(key=key, state=network.names[key], hydroxyls_before=hydroxyls(slab),
                hydroxyls_after=hydroxyls(surface), surface=surface)


def without_templates(bundle: Bundle, left: Atoms, depth: int) -> dict:
    """The same network from every way to break and form up to two bonds."""
    kinds = coreactant_network(left, WATER, max_depth=depth, reach=3)
    free = coreactant_network(left, WATER, max_depth=depth, reach=3, families="bond_change")
    lost = set(kinds.states) - set(free.states)
    bundle.check("families.contained", not lost, "what the known kinds of step reach is reached "
                 "without them too", value=len(lost), expected="0 lost")
    return dict(depth=depth, states_known_kinds=len(kinds.states),
                states_without_templates=len(free.states))


def ozone_half(bundle: Bundle, left: Atoms, depth: int) -> tuple:
    """How many states and which gases there are with one step more each time."""
    rows, gases = [], set()
    for d in range(1, depth + 1):
        network = coreactant_network(left, OZONE, max_doses=3, max_depth=d)
        new = released(network) - gases
        gases |= new
        rows.append(dict(steps=d, states=len(network.states),
                         new_gases=" ".join(sorted(new)) or None))
    return rows, network


def together(bundle: Bundle, slab: Atoms, depth: int) -> tuple:
    """The most methane one hydroxyl gives, with each molecule alone and with both at once."""
    rows, networks = [], []
    for said, molecules in (("Al(CH3)3 alone", [PRECURSOR]), ("water alone", [WATER]),
                            ("both at once", [PRECURSOR, WATER])):
        network = coadsorbed_network(slab, molecules, max_depth=depth,
                                     include_decomposition=False,
                                     include_coadsorbate_reactions=False)
        networks.append(network)
        rows.append(dict(gas=said, states=len(network.states),
                         most_CH4=max(s.gas_dict.get("CH4", 0)
                                      for s in network.states.values())))
    alone, water, both = (r["most_CH4"] for r in rows)
    bundle.check("together.more", both > alone + water, "both at once release more methane than "
                 "each alone", value=both, expected=f"above {alone + water}")
    return rows, networks


def draw_cycle(bundle: Bundle, frames: list) -> None:
    fig, axes = panels(1, len(frames), (7.2, 2.9))
    own = np.concatenate([a.positions[len(METAL):] for _, a in frames])
    window = ((own[:, 0].min() - 1.5, own[:, 0].max() + 1.5),
              (own[:, 2].min() - 2.8, own[:, 2].max() + 1.0))
    for ax, (said, atoms) in zip(axes, frames):
        draw_atoms(ax, atoms, view="side", window=window)
        ax.set_title(said, fontsize=8, loc="center")
    fig.legend(handles=element_marks(sorted({s for _, a in frames for s in a.symbols})),
               loc="outside lower center", ncols=4)
    bundle.figure("fig1_one_cycle", fig,
                  "One cycle from the side, as built from the bonds, not relaxed: a hydroxyl; "
                  "Al(CH3)2 on its oxygen after one methane left; one methyl exchanged by water; "
                  "both exchanged, hydroxyls again.")


def draw_networks(bundle: Bundle, network, closed: str, rows: list) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.7), width_ratios=(1.9, 1))
    columns: dict = {}
    for key, depth in network.depth.items():
        columns.setdefault(depth, []).append(key)
    at = {key: (depth, (len(keys) - 1) / 2 - k)
          for depth, keys in columns.items() for k, key in enumerate(keys)}
    colors = dict(zip(FAMILY, (SERIES[0], SERIES[1])))
    for edge in network.edges:
        if network.depth[edge.source] < network.depth[edge.target]:
            left.add_patch(FancyArrowPatch(at[edge.source], at[edge.target], arrowstyle="-|>",
                                           mutation_scale=9, color=colors[edge.family], lw=1.3,
                                           shrinkA=13, shrinkB=13, zorder=2))
    for key, (x, y) in at.items():
        left.scatter(x, y, s=430, color=PALE if key == closed else "white", edgecolor=INK,
                     lw=1.2, zorder=3)
        left.text(x, y, "start" if key == network.root else network.names[key], ha="center",
                  va="center", fontsize=7, zorder=4)
        gone = network.states[key].gas_dict.get("CH4", 0)
        if gone:
            left.annotate(formula(f"{gone} CH4"), (x, y), xytext=(0, 13), va="bottom",
                          textcoords="offset points", ha="center", fontsize=7, color=MUTED)
    left.set(xlim=(-0.35, max(columns) + 0.35), ylim=(-0.85, 1.0),
             title="Water on the two methyls")
    left.set_axis_off()
    y = np.arange(len(rows))[::-1]
    bars = right.barh(y, [r["most_CH4"] for r in rows], height=0.5,
                      color=[PALE, PALE, SERIES[0]])
    bar_values(right, bars, [str(r["most_CH4"]) for r in rows], horizontal=True)
    right.set_yticks(y, [formula(r["gas"]).replace(" a", "\na") for r in rows])
    right.set(title="Methane from one OH", xlabel=formula("most CH4 released"))
    right.tick_params(axis="y", length=0)
    right.margins(x=0.15)
    fig.legend(handles=[Line2D([], [], color=c, label=formula(FAMILY[f]))
                        for f, c in colors.items()], loc="outside lower left", ncols=2)
    bundle.figure("fig2_water_network_and_both_gases", fig,
                  "Left: the states of up to two waters on Al(CH3)2; in the gray one the surface "
                  "is hydroxyl again. Right: the most methane that can leave by one hydroxyl "
                  "with each gas alone and with both at once.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "The second half of a cycle", args)
    slab = hydroxylated_slab()
    first, left = precursor_half(bundle, slab)
    network, atoms = water_half(bundle, left)
    closed = closing(bundle, slab, network, atoms)
    free = without_templates(bundle, left, 1 if args.quick else 2)
    burnt, ozone = ozone_half(bundle, left, 4 if args.quick else 6)
    rows, pair = together(bundle, slab, 6)

    everything = [first, network, ozone, *pair]
    odd = sorted(f for n in everything for f in released(n) if electrons(f) % 2)
    bundle.check("gases.closed_shell", not odd, "no radical leaves: every gas has an even number "
                 "of electrons", value=len(odd), expected="0 with an odd number")
    bundle.check("network.atom_balance", all(n.verdicts[0].ok for n in everything),
                 "no step makes or loses an atom")

    half = next(k for k, s in network.states.items() if s.gas_dict == {"CH4": 1, "H2O": -1})
    draw_cycle(bundle, [("hydroxyl", slab), (formula("+ Al(CH3)3\n- CH4"), left),
                        (formula("+ H2O\n- CH4"), atoms[half]),
                        (formula("+ H2O\n- CH4"), closed["surface"])])
    draw_networks(bundle, network, closed["key"], rows)

    states = [dict(state=network.names[k], steps=network.depth[k], gas=gas_text(s),
                   reached_by="; ".join(sorted({e.family for e in network.edges
                                                if e.target == k and network.depth[e.source]
                                                < network.depth[k]})) or None,
                   closest_apart_A=closest_apart(atoms[k]))
              for k, s in network.states.items()]
    bundle.say("Water", markdown_table(states), f"In {closed['state']} both methyls are "
               f"exchanged: {closed['hydroxyls_before']} hydroxyl became "
               f"{closed['hydroxyls_after']}, and Al(CH3)3 reacts on them again.")
    bundle.say("Without templates", markdown_table([free]))
    bundle.say("Ozone", markdown_table(burnt), "Which gases can leave, not which do: that takes "
               "barriers.")
    bundle.say("Both gases at once", markdown_table(rows))
    return bundle.close(dict(
        water=states, closed={k: closed[k] for k in ("state", "hydroxyls_before",
                                               "hydroxyls_after")},
        without_templates=free, ozone=burnt, together=rows), states)


if __name__ == "__main__":
    raise SystemExit(main())
