"""A whole network computed: states relaxed, a verified barrier on each step, a run taken up again.

    python examples/networks/network_barriers/run.py [--out DIR] [--quick]

LiCl on one hydroxyl of Al(111), and HBr + Cl in the gas.  The energies come from the formula in
valence_bond.py: the barriers are right for it and say nothing about the real materials.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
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
    plt,
)
from valence_bond import MORSE, SLAB, ValenceBond

from srxnkit.networks import (
    explore_gas_network,
    explore_network,
    gas_phase_network,
    half_reaction_network,
    read_bands,
    refine_network_bands,
    released_molecules,
)
from srxnkit.paths import NEBSettings
from srxnkit.saddles import EigenvectorFollowingSettings, FollowingSettings

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
#: overlaps of Sato's formula: of every run, and of the potential the barriers are refined with
SATO, SATO_REFINED = 0.10, 0.12
RELAX = FollowingSettings(fmax=0.01)
#: tighter than the default: the pass to BrCl + H is so flat that the default is met at once
REFINE = EigenvectorFollowingSettings(fmax=0.003)
#: force calls before its end at which the run is stopped
STOP_BEFORE_END = 50


def pair(a: str, b: str) -> Atoms:
    """Two atoms at the length of their Morse curve."""
    return Atoms(a + b, [(0, 0, 0), (0, 0, MORSE[tuple(sorted((a, b)))][2])])


def hydroxylated_slab() -> Atoms:
    """Al(111), 3x3 and two layers, with one hydroxyl; all but the hydrogen held."""
    slab = fcc111(SLAB, (3, 3, 2), vacuum=8.0)
    x = slab.positions
    top = x[x[:, 2] > x[:, 2].max() - 0.1][4].copy()
    slab += Atoms("OH", [top + [0, 0, 1.9], top + [0.4, 0.3, 2.75]])
    slab.set_constraint(FixAtoms(range(19)))
    return slab


def surface_run() -> tuple:
    """The network of LiCl on the hydroxyl, computed; the calculator, for its calls."""
    slab, molecules = hydroxylated_slab(), {"LiCl": pair("Li", "Cl")}
    network = half_reaction_network(slab, molecules["LiCl"], max_depth=2)
    molecules = released_molecules(network, slab, molecules)
    calculator = ValenceBond(SATO)
    found = explore_network(
        network, slab, molecules, calculator, max_step_eV=2.0, identity="bond_graph",
        refine="eigenvector", lift_A=1.0, settings=RELAX, tag="surface",
        neb_settings=NEBSettings(n_images=7, fmax=0.05, max_steps=400, optimizer="fire"))
    return found, calculator


def gas_run(calculator, max_step_eV: float, workdir: Path, resume: bool = False) -> dict:
    """The network of HBr + Cl, computed; states and bands kept in ``workdir``."""
    molecules = [pair("H", "Br"), Atoms("Cl")]
    network = gas_phase_network(*molecules, families="bond_change", max_depth=1,
                                allow_radicals=True)
    return explore_gas_network(
        network, molecules, calculator, max_step_eV=max_step_eV, identity="bond_graph",
        refine="eigenvector", settings=RELAX, tag="gas", workdir=workdir, resume=resume,
        neb_settings=NEBSettings(n_images=9, fmax=0.03, max_steps=400, optimizer="fire"))


def levels(system: str, found: dict) -> list:
    """A row for each state: its level, or what it became."""
    network, real = found["network"], found["realized"]
    rows = []
    for key, level in real["levels_eV"].items():
        gas = {k: n for k, n in network.states[key].gas_dict.items() if n > 0}
        rows.append(dict(system=system, state=network.names[key],
                         gas_released=" ".join(gas) or None,
                         level_eV=float(level) if np.isfinite(level) else None,
                         minimum=bool(np.isfinite(level))))
    return rows


def steps(system: str, found: dict) -> list:
    """A row for each step of the network: its barrier, or why there is none."""
    network, bands = found["network"], found["bands"]
    level = found["realized"]["levels_eV"]
    rows = []
    for edge in network.edges:
        band = bands.get((edge.source, edge.target))
        if band is not None and band["computed"]:
            said = "one step, saddle verified" if band["elementary"] else "not one step"
        elif not np.isfinite([level[edge.source], level[edge.target]]).all():
            said = "an end is no minimum"
        elif band is not None:
            said = "band failed"
        else:
            kept = {(e.source, e.target) for e in found["pruned"].edges}
            said = "adsorption, no band asked for" if (edge.source, edge.target) in kept \
                else "too far uphill, no band"
        done = band is not None and band["computed"]
        rows.append(dict(
            system=system, step=f"{network.names[edge.source]} to {network.names[edge.target]}",
            what=edge.label.replace("->", "to"),
            barrier_eV=band["barrier_eV"] if done else None,
            reaction_energy_eV=band["reaction_energy_eV"] if done else None,
            result=said,
            trusted=band["elementary"] and band["converged"] if done else None))
    return rows


def barrier_on_a_grid(spacing_A: float = 0.025) -> float:
    """Height of the lowest pass from HBr + Cl to Br + HCl above HBr, with the three atoms on a
    line: the lowest level at which the two valleys of a map of the energy are one."""
    calculator = ValenceBond(SATO)
    r = np.arange(1.15, 2.6, spacing_A)

    def energy(positions, symbols):
        atoms = Atoms(symbols, positions, calculator=calculator)
        return atoms.get_potential_energy()
    grid = np.array([[energy([(0, 0, 0), (0, 0, a), (0, 0, a + b)], "BrHCl") for b in r]
                     for a in r])
    near = [int(np.argmin(abs(r - MORSE[k][2]))) for k in (("Br", "H"), ("Cl", "H"))]
    low, high = max(grid[near[0], -1], grid[-1, near[1]]), grid.max()
    while high - low > 1e-4:
        middle = (low + high) / 2
        valley, _ = label(grid <= middle, structure=np.ones((3, 3)))
        joined = valley[near[0], -1] == valley[-1, near[1]] != 0
        low, high = (low, middle) if joined else (middle, high)
    alone = energy([(0, 0, 0), (0, 0, MORSE["Br", "H"][2])], "BrH")
    return float(high - alone)


def stopped_and_resumed(reference: dict, calls: int, max_step_eV: float, folder: Path) -> dict:
    """The gas run stopped shortly before its end and taken up again: the calls of each part,
    what was read, and how far its barriers are from those of the run that was not stopped."""
    first = ValenceBond(SATO, stop_after=calls - STOP_BEFORE_END)
    try:
        gas_run(first, max_step_eV, folder)
        stopped = False
    except KeyboardInterrupt:
        stopped = True
    kept = {kind: len(list(folder.glob(f"{kind}/*/record.json")))
            for kind in ("molecules", "bands")}
    second = ValenceBond(SATO)
    again = gas_run(second, max_step_eV, folder, resume=True)
    apart = max(abs(again["bands"][k]["barrier_eV"] - b["barrier_eV"])
                for k, b in reference["bands"].items())
    return dict(stopped=stopped, calls_whole=calls, calls_before_stop=calls - STOP_BEFORE_END,
                calls_after=second.calls, kept=kept, barriers_apart_eV=apart)


def refined(bundle: Bundle, folder: Path) -> list:
    """The bands left in ``folder``, each taken to its saddle on a second potential."""
    bands = read_bands(folder)
    calculator = ValenceBond(SATO_REFINED)
    found = refine_network_bands(bands, calculator, fast_calculator=ValenceBond(SATO),
                                 settings=REFINE, relax_settings=RELAX, tag="refined")
    bundle.report.absorb(found["guards"], source="refined")
    return [dict(step=b["label"].replace("->", "to"), barrier_eV=b["fast_barrier_eV"],
                 refined_barrier_eV=b["barrier_eV"], saddle_moved_A=b["saddle_moved_A"],
                 ends_kept=b["ends_kept"]) for b in found["bands"].values()]


def draw_levels(bundle: Bundle, found: dict) -> None:
    fig, axes = panels(1, 2, (7.2, 3.7))
    titles = dict(surface="LiCl on a hydroxyl of Al(111)", gas="HBr + Cl")
    for ax, (system, result) in zip(axes, found.items()):
        network, level = result["network"], result["realized"]["levels_eV"]
        place = {key: k for k, key in enumerate(level)}
        real = {k: v for k, v in level.items() if np.isfinite(v)}
        low, high = min(real.values()), max(real.values())
        for key, k in place.items():
            name = "start" if key == network.root else network.names[key]
            if key not in real:
                ax.annotate(f"{name}\nno minimum", (k, 0.02), xycoords=("data", "axes fraction"),
                            ha="center", va="bottom", fontsize=7.5, color=MUTED)
                continue
            ax.plot([k - 0.3, k + 0.3], [real[key]] * 2, color=INK, lw=2.5,
                    solid_capstyle="butt")
            ax.annotate(f"{name}\n{real[key]:.2f}", (k, real[key]), xytext=(0, -4),
                        textcoords="offset points", ha="center", va="top", fontsize=7.5)
        for n, ((source, target), band) in enumerate(result["bands"].items()):
            a, b = place[source], place[target]
            top = real[source] + band["barrier_eV"]
            high = max(high, top)
            middle = a + (0.5 if b - a == 1 else 0.62) * (b - a) - (0.12 if n == 0 else 0)
            ax.plot([a + 0.3, middle - 0.12], [real[source], top], color=SERIES[n], lw=1.2)
            ax.plot([middle + 0.12, b - 0.3], [top, real[target]], color=SERIES[n], lw=1.2)
            ax.plot([middle - 0.12, middle + 0.12], [top] * 2, color=SERIES[n], lw=2.5,
                    solid_capstyle="butt")
            ax.annotate(f"barrier {band['barrier_eV']:.2f}", (middle, top), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=7.5)
        span = high - low
        ax.set(title=titles[system], ylabel="energy (eV)", xlim=(-0.5, len(place) - 0.5),
               ylim=(low - 0.2 * span, high + 0.12 * span))
        ax.set_xticks([])
        ax.grid(axis="y")
    bundle.figure("fig1_levels_and_barriers", fig,
                  "Black: the relaxed states, against the start. Color: the saddle between two "
                  "states, where a band was asked for; its barrier is from the state it leaves.")


def draw_step(bundle: Bundle, band: dict, resumed: dict) -> None:
    fig = plt.figure(figsize=(7.2, 4.6))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.5, 1))
    shown = [band["initial"], band["saddle"], band["final"]]
    own = np.concatenate([a.positions[band["adsorbate_atoms"]] for a in shown])
    window = ((own[:, 0].min() - 1.6, own[:, 0].max() + 1.6),
              (own[:, 2].min() - 2.8, own[:, 2].max() + 1.4))
    for k, (atoms, said) in enumerate(zip(shown, ("LiCl held by OH", "saddle",
                                                  "HCl leaves"))):
        ax = fig.add_subplot(grid[0, k])
        draw_atoms(ax, atoms, view="side", window=window)
        ax.set_title(said, fontsize=8.5)
    fig.legend(handles=element_marks(shown[0].symbols), loc="outside upper center", ncols=5)
    ax = fig.add_subplot(grid[1, :])
    left = 0
    for calls, color, said in ((resumed["calls_before_stop"], PALE, "before the stop"),
                               (resumed["calls_after"], SERIES[0], "after it")):
        ax.barh([0], [calls], left=[left], height=0.5, color=color, label=said, ec="white")
        left += calls
    bars = ax.barh([1], [resumed["calls_whole"]], height=0.5, color=INK, label="not stopped")
    bar_values(ax, bars, [f"{resumed['calls_whole']}"], horizontal=True)
    ax.annotate(f"{resumed['calls_before_stop']} + {resumed['calls_after']}", (left, 0),
                xytext=(2, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.set_yticks([1, 0], ["whole run", "stopped,\ntaken up again"])
    ax.set(title=formula("HBr + Cl: force calls"), xlabel="force calls")
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.12)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    bundle.figure("fig2_step_and_resumed_run", fig,
                  "Above: the step on the surface from the side: LiCl held by the hydroxyl, the "
                  "saddle, and HCl leaving Li on the oxygen. Below: force calls of the gas "
                  "network in one run, and of the same run stopped and taken up again.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "The barriers of a whole network", args)
    max_step = 1.0 if args.quick else 2.0

    surface, on_surface = surface_run()
    in_gas = ValenceBond(SATO)
    with tempfile.TemporaryDirectory() as whole, tempfile.TemporaryDirectory() as cut:
        gas = gas_run(in_gas, max_step, Path(whole))
        resumed = stopped_and_resumed(gas, in_gas.calls, max_step, Path(cut))
        better = refined(bundle, Path(cut))
    found = dict(surface=surface, gas=gas)
    for system, result in found.items():
        bundle.report.absorb(result["guards"], source=system)
        for (source, target), band in result["bands"].items():
            names = result["network"].names
            tag = f"{system}_{names[source]}_to_{names[target]}".replace("*", "start")
            bundle.structure(tag, [band["initial"], band["saddle"], band["final"]])
    states = [row for system, result in found.items() for row in levels(system, result)]
    table = [row for system, result in found.items() for row in steps(system, result)]

    exchange = min(gas["bands"].values(), key=lambda b: b["barrier_eV"])
    on_grid = barrier_on_a_grid()
    apart = exchange["barrier_from_separated_eV"] - on_grid
    bundle.check("barrier.map", abs(apart) < 0.01, "the barrier of HBr + Cl to Br + HCl is the "
                 "lowest pass of a map of the energy", value=apart, expected="within 0.01 eV")
    bundle.check("resume.same", resumed["stopped"] and resumed["barriers_apart_eV"] < 1e-6,
                 "the run stopped and taken up again gives the barriers of the whole one",
                 value=resumed["barriers_apart_eV"], expected="below 1e-6 eV")
    bundle.check("resume.fewer", resumed["calls_after"] < resumed["calls_whole"],
                 "what was done before the stop is not computed again",
                 value=resumed["calls_after"], expected=f"below {resumed['calls_whole']} calls")

    draw_levels(bundle, found)
    draw_step(bundle, next(iter(surface["bands"].values())), resumed)
    bundle.say("Steps", markdown_table(table), "Energies are of the formula in "
               "`valence_bond.py`, not of the real materials.")
    bundle.say("States", markdown_table(states))
    bundle.say("Stopped and taken up again",
               f"The whole gas run takes {resumed['calls_whole']} force calls. Stopped after "
               f"{resumed['calls_before_stop']}, it had kept "
               f"{resumed['kept']['molecules']} molecules and "
               f"{resumed['kept']['bands']} of {len(gas['bands'])} bands; "
               f"with `resume=True` it needed {resumed['calls_after']} more: "
               "the band it was stopped in begins anew.")
    bundle.say("Refined with a second potential", markdown_table(better),
               f"The second potential is the same formula with the overlap {SATO_REFINED} in "
               f"place of {SATO}.")
    return bundle.close(dict(states=states, steps=table, resumed=resumed, refined=better,
                             barrier_on_map_eV=on_grid, calls_surface=on_surface.calls), table)


if __name__ == "__main__":
    raise SystemExit(main())
