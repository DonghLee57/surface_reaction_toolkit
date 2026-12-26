"""Three cycles of Al(CH3)3 and water on silica, bare and covered by an inhibitor.

    python examples/08_deposition_cycles/run.py [--out DIR] [--quick]

Silanols without order; an inhibitor, (CH3)3Si-N(CH3)2, on one copy of them.  Al(CH3)3
binds to one hydroxyl or between two, water replaces the methyls that are left, and the
hydroxyls it makes take the next pulse.  Then one pulse by rates: how fast each surface
fills.  Molecules are rigid and the reaction energies made up: no potential is needed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.molecules import alumina_species, inhibitors, silanols, trimethylsilyl
from _common.plotting import MUTED, SERIES, panels

from srxnkit.graphs import read_roles
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.roles import validate_roles
from srxnkit.surfaces import (
    DepositionSettings,
    GCMCSettings,
    GCMCSpecies,
    KMCSettings,
    PulseSpec,
    find_groups,
    run_deposition_cycles,
    run_off_lattice_gcmc,
    run_off_lattice_kmc,
    selectivity,
    vacuum_gap,
)

NAME = Path(__file__).resolve().parent.name
TEMPERATURE_K = 423.0
COLOR = {"bare": SERIES[0], "inhibited": SERIES[1]}
#: molecules come, turn, and with these energies would not leave
WEIGHTS = (0.8, 0.0, 0.2)


def dose(steps: int, seed: int = 0) -> GCMCSettings:
    """A pulse to saturation."""
    return GCMCSettings(TEMPERATURE_K, 0.0, steps, move_weights=WEIGHTS, seed=seed)


def surfaces(n: int, steps: int) -> dict:
    """The silanols, and the same after a dose of the inhibitor too short to fill them."""
    slab = silanols(n, disorder_A=1.2, seed=1)
    inhibitor = GCMCSpecies("DMATMS", trimethylsilyl(), inhibitors()["DMATMS"], -1.0)
    return {"bare": slab, "inhibited": run_off_lattice_gcmc(slab, inhibitor, dose(steps)).atoms}


def grown(slabs: dict, species: dict, cycles: int, steps: int, seeds: int) -> dict:
    """``{surface: [run, ...]}``, one run for each seed."""
    pulses = [
        PulseSpec("Al(CH3)3", [species["Al(CH3)2"], species["AlCH3"]],
                  gcmc_settings=dose(steps)),
        PulseSpec("H2O", species["OH"], site_finder="Al-C", role="coreactant",
                  gcmc_settings=dose(steps))]
    return {name: [run_deposition_cycles(slab, pulses, settings=DepositionSettings(
        cycles, growth_elements=("Al", "O"), seed=seed)) for seed in range(seeds)]
        for name, slab in slabs.items()}


def exposed(slabs: dict, species: dict, seeds: int) -> dict:
    """One pulse of Al(CH3)3 by rates: 1 per second at a free hydroxyl, times the part of
    the orientations that have room."""
    out = {}
    for name, slab in slabs.items():
        sites = find_groups(slab, "O-H", operations=())
        out[name] = [run_off_lattice_kmc(
            slab, species["Al(CH3)2"], sites=sites, settings=KMCSettings(30.0, 500, seed=seed),
            rate_fn=lambda site, one, clear, state: clear) for seed in range(seeds)]
    return out


def bridges(run) -> list:
    """How many aluminums came between two hydroxyls, cycle by cycle."""
    def there(atoms):
        return sum(n.startswith("AlCH3-") for n in read_roles(atoms).groups_of("ligand")) \
            if read_roles(atoms) else 0
    steps = run.trajectory
    return [there(steps[k + 1]) - there(steps[k]) for k in range(0, len(steps) - 1, 2)]


def table_of(runs: dict) -> list:
    """One row for each surface, seed and cycle."""
    return [dict(surface=name, seed=seed, cycle=c.cycle,
                 **{f"molecules_{p}": n for p, n in c.pulse_counts.items()},
                 between_two=bridges(run)[c.cycle - 1],
                 **{f"{e}_nm2": v for e, v in c.areal_loading_nm2.items()},
                 O_per_Al=c.stoichiometry.get("O", 0.0), gpc_A=c.gpc_A,
                 roughness_A=c.roughness_rq_A, carbon_fraction=c.impurity_fraction["C"],
                 **{f"sites_after_{p}": n for p, n in c.site_counts.items()})
            for name, some in runs.items() for seed, run in enumerate(some)
            for c in run.cycles]


def mean_of(table: list, name: str, key: str) -> np.ndarray:
    """The mean over the seeds, cycle by cycle."""
    cycles = sorted({r["cycle"] for r in table})
    return np.array([np.mean([r[key] for r in table
                              if r["surface"] == name and r["cycle"] == c]) for c in cycles])


def checked(bundle: Bundle, slabs: dict, runs: dict, table: list, doses: dict) -> list:
    """The checks; the selectivity, cycle by cycle, of the first runs and in the mean."""
    first = runs["bare"][0]
    count = sum(c.pulse_counts["Al(CH3)3"] for c in first.cycles)
    there = list(first.atoms.symbols).count("Al")
    bundle.check("growth.atoms_accounted_for", count == there,
                 "every aluminum on the surface came in a pulse", value=there, expected=count)
    bundle.check("growth.sites_come_back",
                 min(r["sites_after_H2O"] for r in table if r["surface"] == "bare") > 0,
                 "water leaves hydroxyls for the next cycle")
    gap = min(vacuum_gap(a) for some in runs.values() for r in some for a in r.trajectory)
    bundle.check("growth.vacuum", gap >= 12.0 - 1e-9, "the vacuum was kept", value=gap,
                 expected="at least 12 A")
    for name, some in runs.items():
        bundle.check(f"growth.verdicts {name}", all(r.verdicts.trusted for r in some),
                     "the runs pass their own checks")
        bundle.check(f"growth.roles {name}", validate_roles(
            read_roles(some[0].atoms), len(some[0].atoms), molecule_bonds(some[0].atoms)).ok,
            "the roles fit the bonds: no inhibitor is part of the film")
    bundle.check("growth.both_ways_to_bind",
                 0 < sum(r["between_two"] for r in table) < sum(
                     r["molecules_Al(CH3)3"] for r in table),
                 "aluminum on one hydroxyl and between two",
                 value=sum(r["between_two"] for r in table), expected="some, not all")
    pairs = [selectivity(a, b) for a, b in zip(runs["bare"], runs["inhibited"])]
    rows = [dict(cycle=k[0]["cycle"], **{key: float(np.mean([r[key] for r in k])) for key in (
        "growth_nm2", "nongrowth_nm2", "selectivity", "delay_cycles")}) for k in zip(*pairs)]
    bundle.check("selectivity.inhibitor_holds_back", all(r["selectivity"] > 0 for r in rows),
                 "less grows where the inhibitor is", value=min(r["selectivity"] for r in rows),
                 expected="above 0 in every cycle")
    ends = {name: np.mean([r.coverage_nm2 for r in some]) for name, some in doses.items()}
    bundle.check("dose.inhibited_takes_less", ends["inhibited"] < ends["bare"],
                 "a pulse stops earlier on the inhibited surface", value=ends["inhibited"],
                 expected=f"below {ends['bare']:.2f} per nm2")
    return rows


def draw_growth(bundle: Bundle, table: list) -> None:
    fig, axes = panels(2, 2, (7.2, 5.0))
    cycles = sorted({r["cycle"] for r in table})
    for ax, (title, unit, key) in zip(axes.flat, (
            ("Aluminum deposited", "atoms per nm²", "Al_nm2"),
            ("Growth", "rise of the surface (Å per cycle)", "gpc_A"),
            ("Hydroxyls after water", "in the cell", "sites_after_H2O"),
            ("Roughness", "root mean square (Å)", "roughness_A"))):
        for name, color in COLOR.items():
            ax.plot(cycles, mean_of(table, name, key), color=color, marker="o", markersize=5,
                    label=name)
            some = [r for r in table if r["surface"] == name]
            ax.plot([r["cycle"] for r in some], [r[key] for r in some], ls="none", marker="o",
                    markersize=2.5, color=color, alpha=0.5)
        ax.set(title=title, ylabel=unit, xticks=cycles, ylim=(0, None))
        ax.margins(x=0.12)
    for ax in axes[1]:
        ax.set_xlabel("cycle")
    axes[0, 0].legend(loc="upper left")
    bundle.figure("fig1_multicycle_growth", fig,
                  "Three cycles of Al(CH3)3 and water on silanols, bare and after a short dose "
                  "of the inhibitor. Lines: means over the runs; small dots: each run.")


def draw_selectivity(bundle: Bundle, rows: list, doses: dict, density: float) -> None:
    fig, (left, middle, right) = panels(1, 3, (7.8, 2.9))
    cycles = [r["cycle"] for r in rows]
    for name, key in (("bare", "growth_nm2"), ("inhibited", "nongrowth_nm2")):
        left.plot([0, *cycles], [0, *(r[key] for r in rows)], color=COLOR[name], marker="o",
                  markersize=5, label=name)
    left.set(title="Growth and non-growth", xlabel="cycle", ylabel="Al atoms per nm²",
             xticks=[0, *cycles], ylim=(0, None))
    left.legend(loc="upper left")
    middle.plot(cycles, [r["selectivity"] for r in rows], color=SERIES[6], marker="o",
                markersize=5)
    middle.set(title="Selectivity", xlabel="cycle", ylabel="(G - NG) / (G + NG)", xticks=cycles,
               ylim=(0, 1))
    middle.margins(x=0.15)
    times = np.linspace(0.0, 10.0, 200)
    right.plot(times, density * (1 - np.exp(-times)), color=MUTED, lw=1.0, ls=(0, (4, 3)),
               label="independent sites")
    for name, some in doses.items():
        right.plot(times, np.mean([r.coverage_at(times) for r in some], axis=0),
                   color=COLOR[name], label=name)
    right.set(title="One pulse", xlabel="time × rate of a free site",
              ylabel="Al(CH₃)₂ per nm²", ylim=(0, 1.45 * density))
    right.legend(loc="upper left", fontsize=7.5)
    bundle.figure("fig2_asd_selectivity_and_kmc", fig,
                  "Left: aluminum on the growth surface (bare) and the non-growth surface "
                  "(inhibited). Middle: the selectivity from the two. Right: a pulse of "
                  "Al(CH3)3 by kinetic Monte Carlo, beside bare silanols that would not see "
                  "each other.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    # pulses that only fill the surface say so each time: the checks here look at the rest
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Deposition cycles and selectivity", args)
    n, steps, seeds = (4, 150, 1) if args.quick else (6, 800, 4)
    slabs, species = surfaces(n, 10 if args.quick else 20), alumina_species()
    runs = grown(slabs, species, 3, steps, seeds)
    doses = exposed(slabs, species, 2 if args.quick else 8)
    table = table_of(runs)
    rows = checked(bundle, slabs, runs, table, doses)
    area = np.linalg.norm(np.cross(slabs["bare"].cell[0], slabs["bare"].cell[1])) / 100
    draw_growth(bundle, table)
    draw_selectivity(bundle, rows, doses, n**2 / area)
    for name, some in runs.items():
        bundle.structure(f"{name}_start", some[0].trajectory[0])
        bundle.structure(f"{name}_after_3_cycles", some[0].atoms)

    keys = [k for k in table[0] if k not in ("surface", "seed", "cycle")]
    bundle.say("Cycle by cycle", f"Means over {seeds} runs.", markdown_table([
        dict(surface=name, cycle=c + 1, **{k: float(mean_of(table, name, k)[c]) for k in keys})
        for name in runs for c in range(3)]))
    bundle.say("Selectivity", markdown_table(rows))
    bundle.say("One pulse of Al(CH3)3 by rates", markdown_table([
        dict(surface=name, seed=seed, molecules_nm2=r.coverage_nm2, ended=r.stopped,
             last_event_s=r.history[-1]["time_s"], free_and_blocked=len(r.free_sites))
        for name, some in doses.items() for seed, r in enumerate(some)]))
    return bundle.close(dict(
        temperature_K=TEMPERATURE_K, cycles=table, selectivity=rows,
        mean_gpc_A={name: float(np.mean([r.mean_gpc_A for r in some]))
                    for name, some in runs.items()},
        pulse={name: [[dict(time_s=h["time_s"], coverage_nm2=h["coverage_nm2"])
                       for h in r.history] for r in some] for name, some in doses.items()}),
        table)


if __name__ == "__main__":
    raise SystemExit(main())
