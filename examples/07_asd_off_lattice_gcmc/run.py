"""Two inhibitors that leave the same group on silica, and what a precursor still reaches.

    python examples/07_asd_off_lattice_gcmc/run.py [--out DIR] [--quick]

Silanols without order; (CH3)3Si-N(CH3)2 (DMATMS) and (CH3)3Si-NH-Si(CH3)3 (HMDS), which
both turn a Si-O-H into Si-O-Si(CH3)3; TiCl4 and Al(CH3)3 as precursors.  Molecules are
rigid and one reaction energy stands for all sites: no potential is needed.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.molecules import inhibitors, precursors, silanols, trimethylsilyl
from _common.plotting import (
    INK,
    MUTED,
    PALE,
    SERIES,
    bar_values,
    draw_atoms,
    formula,
    panels,
    scale_bar,
)
from matplotlib.lines import Line2D

from srxnkit.graphs import read_roles
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.roles import validate_roles
from srxnkit.numerics.units import kT
from srxnkit.surfaces import (
    GCMCSettings,
    GCMCSpecies,
    evaluate_precursor_blocking,
    find_groups,
    run_off_lattice_gcmc,
)

NAME = Path(__file__).resolve().parent.name
TEMPERATURE_K = 423.0
#: of Si-O-H + inhibitor -> Si-O-Si(CH3)3 + amine, the same for both here
REACTION_ENERGY_EV = -0.6
SATURATED_KT = 14.0
COLOR = {"DMATMS": SERIES[0], "HMDS": SERIES[1]}


def langmuir(driving_kT):
    """The fraction of independent sites that is occupied."""
    return 1.0 / (1.0 + np.exp(-np.asarray(driving_kT, float)))


def settings(driving_kT: float, steps: int, **more) -> GCMCSettings:
    """``driving_kT``: how far the chemical potential is above the reaction energy."""
    return GCMCSettings(TEMPERATURE_K, REACTION_ENERGY_EV + driving_kT * kT(TEMPERATURE_K),
                        steps, **more)


def isotherms(bundle: Bundle, slab, species: dict, density_nm2: float, quick: bool) -> list:
    """The mean coverage of each inhibitor over the driving force; and one run with
    nothing in the way, whose answer is known."""
    free = replace(species["HMDS"], intact=None)
    for x in (0.0,) if quick else (-2.0, 0.0, 2.0):
        got = run_off_lattice_gcmc(slab, free, settings(
            x, 3000 if quick else 20000, contact_scale=0.0, orientation_tries=1))
        bundle.check(f"langmuir {x:+.0f} kT", abs(got.mean_fraction(0.1) - langmuir(x)) < 0.03,
                     "with nothing in the way the coverage is that of independent sites",
                     value=got.mean_fraction(0.1), expected=f"{langmuir(x):.3f}, within 0.03")
    rows = []
    for x in (0.0, 5.0) if quick else (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        for name, one in species.items():
            got = run_off_lattice_gcmc(slab, one, settings(x, 80 if quick else 2500))
            theta = got.mean_fraction(0.4)
            rows.append(dict(inhibitor=name, driving_kT=x,
                             delta_mu_eV=REACTION_ENERGY_EV + x * kT(TEMPERATURE_K),
                             fraction=theta, langmuir=float(langmuir(x)),
                             coverage_nm2=theta * density_nm2))
    bundle.check("isotherm.below_langmuir",
                 all(r["fraction"] < r["langmuir"] + 0.05 for r in rows),
                 "molecules in each other's way cover less than independent ones",
                 value=max(r["fraction"] - r["langmuir"] for r in rows), expected="below 0.05")
    return rows


def saturated(bundle: Bundle, slab, species: dict, probes: dict, quick: bool) -> dict:
    """``{inhibitor: [run, ...]}`` far above the reaction energy, one for each seed, and
    what each leaves to the precursors."""
    out = {}
    for name, one in species.items():
        out[name] = []
        for seed in range(2 if quick else 5):
            run = run_off_lattice_gcmc(slab, one, settings(
                SATURATED_KT, 250 if quick else 1500, seed=seed,
                move_weights=(0.7, 0.1, 0.2)))
            out[name].append(dict(run=run, seed=seed, blocking={
                p: evaluate_precursor_blocking(run.atoms, run.open_sites, probe)
                for p, probe in probes.items()}))
            roles = read_roles(run.atoms)
            contacts = next(v for v in run.verdicts.verdicts if v.id == "gcmc.contacts")
            if not seed:
                bundle.check(f"layer.contacts {name}", contacts.ok, contacts.summary)
                bundle.check(f"layer.roles {name}", validate_roles(
                    roles, len(run.atoms), molecule_bonds(run.atoms)).ok
                    and len(roles.groups_of("inhibitor")) == len(run.occupied_sites),
                    "every fragment is one inhibitor, whole", value=len(run.occupied_sites))
    small, large = ([r["run"].coverage_nm2 for r in out[n]] for n in ("DMATMS", "HMDS"))
    bundle.check("saturation.larger_covers_less", np.mean(large) < np.mean(small),
                 "the same fragment from the larger molecule: a lower coverage",
                 value=np.mean(large), expected=f"below {np.mean(small):.2f} per nm2")
    return out


def table_of(layers: dict) -> list:
    rows = []
    for name, runs in layers.items():
        for r in runs:
            run = r["run"]
            row = dict(inhibitor=name, seed=r["seed"], coverage_nm2=run.coverage_nm2,
                       fraction=run.fractional_coverage,
                       no_room_for_molecule=int(run.acceptance_rates["intact_blocked"]),
                       no_room_for_fragment=int(run.acceptance_rates["fragment_blocked"]))
            for p, report in r["blocking"].items():
                row[f"open_to_{p}_nm2"] = report.accessible_density_nm2
                row[f"blocking_{p}"] = report.blocking_efficiency
            rows.append(row)
    return rows


def draw_isotherm(bundle: Bundle, rows: list, layers: dict, density_nm2: float) -> None:
    fig, (left, middle, right) = panels(1, 3, (7.6, 3.1), width_ratios=(1.25, 1, 0.95))
    x = np.linspace(min(r["driving_kT"] for r in rows), max(r["driving_kT"] for r in rows), 100)
    left.plot(x, langmuir(x), color=MUTED, lw=1.0, ls=(0, (4, 3)),
              label="independent sites")
    for name in layers:
        mine = [r for r in rows if r["inhibitor"] == name]
        left.plot([r["driving_kT"] for r in mine], [r["fraction"] for r in mine], marker="o",
                  markersize=4, color=COLOR[name], label=name)
        run = layers[name][0]["run"]
        middle.plot([h["step"] for h in run.history],
                    [h["coverage_nm2"] for h in run.history], color=COLOR[name], label=name)
    left.set(xlabel="(Δμ - ΔE) / kT", ylabel="fraction of silanols", ylim=(0, 1.02),
             title="Coverage")
    left.secondary_yaxis("right", functions=(
        lambda y: y * density_nm2, lambda y: y / density_nm2)).set_ylabel("per nm²")
    left.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=7.5)
    middle.set(xlabel="Monte Carlo step", ylabel="molecules per nm²", title="One run",
               ylim=(0, None))
    middle.legend(loc="lower right")
    kinds = (("intact_blocked", "whole\nmolecule"), ("fragment_blocked", "fragment"))
    for k, name in enumerate(layers):
        values = [np.mean([r["run"].acceptance_rates[key] for r in layers[name]])
                  for key, _ in kinds]
        bars = right.bar(np.arange(2) + 0.36 * (k - 0.5), values, width=0.33,
                         color=COLOR[name])
        bar_values(right, bars, [f"{v:.0f}" for v in values])
    right.set_xticks(range(2), [label for _, label in kinds])
    right.margins(y=0.12)
    right.set(ylabel="insertions refused in a run", title="No room for")
    bundle.figure("fig1_gcmc_isotherm_and_sterics", fig,
                  "Left: mean coverage over the driving force, with the Langmuir isotherm of "
                  "sites that do not see each other. Middle: a run far to the right of it. "
                  "Right: why insertions were refused there, a mean over the runs; the whole "
                  "molecule is looked at first.")


def draw_map(bundle: Bundle, layers: dict, probe: str) -> None:
    fig, axes = panels(1, 2, (7.2, 4.2))
    marks = {"held by the inhibitor": ("o", SERIES[0]), "blocked": ("X", SERIES[3]),
             "open to the precursor": ("*", SERIES[1])}
    for ax, (name, runs) in zip(axes, layers.items()):
        run, report = runs[0]["run"], runs[0]["blocking"][probe]
        atoms = run.atoms
        roles = read_roles(atoms)
        colors = [PALE if i in roles.of("inhibitor") else "#f2f2f2" for i in range(len(atoms))]
        draw_atoms(ax, atoms, colors=colors, size=1.5, edge="#b5b5b5")
        found = {"held by the inhibitor": [
            atoms.positions[g[0]] for g in roles.groups_of("inhibitor").values()]}
        for s in report.per_site_status:
            found.setdefault("open to the precursor" if s.accessible else "blocked",
                             []).append(s.position)
        for kind, places in found.items():
            marker, color = marks[kind]
            ax.scatter(*np.array(places)[:, :2].T, marker=marker, s=95 if marker == "*" else 42,
                       color=color, edgecolor=INK, linewidth=0.6, zorder=6)
        count = Counter(s.accessible for s in report.per_site_status)
        ax.set_title(f"{name}: {100 * report.blocking_efficiency:.0f} % blocked "
                     f"({count[True]} of {report.total_sites} open)")
        scale_bar(ax, 5.0)
    fig.legend(handles=[Line2D([], [], ls="none", marker=m, color=c, markeredgecolor=INK,
                               markeredgewidth=0.6, markersize=8, label=label)
                        for label, (m, c) in marks.items()],
               loc="outside lower center", ncols=3)
    bundle.figure("fig2_surface_blocking_map", fig,
                  f"The surface from above after each inhibitor, fragments in gray, and which "
                  f"silanols {formula(probe)} still gets to. Blocked: 1 less the open fraction "
                  "of all silanols. One run each: the means are in the summary.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    # a short run has not settled, and says so: shown in the summary instead
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Inhibitor coverage and precursor blocking", args)
    slab = silanols(5 if args.quick else 6)
    fragment, probes = trimethylsilyl(), precursors()
    species = {name: GCMCSpecies(name, fragment, whole, REACTION_ENERGY_EV)
               for name, whole in inhibitors().items()}
    groups = find_groups(slab, "O-H", operations=())
    bare = {p: evaluate_precursor_blocking(slab, groups, probe) for p, probe in probes.items()}
    density = len(groups) * 100 / np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))

    rows = isotherms(bundle, slab, species, density, args.quick)
    layers = saturated(bundle, slab, species, probes, args.quick)
    table = table_of(layers)
    for p, report in bare.items():
        least = min(r[f"blocking_{p}"] for r in table)
        bundle.check(f"blocking.grows {p}", report.blocking_efficiency < 0.1 < least,
                     f"{p} gets to the bare silanols and is kept off by either layer",
                     value=least, expected=f"above that of the bare surface, "
                     f"{report.blocking_efficiency:.2f}")
    draw_isotherm(bundle, rows, layers, density)
    draw_map(bundle, layers, "TiCl4")
    bundle.structure("bare", slab)
    for name, runs in layers.items():
        bundle.structure(f"covered_{name}", runs[0]["run"].atoms)

    means = [dict(inhibitor=name, **{key: float(np.mean([r[key] for r in table
                                                         if r["inhibitor"] == name]))
                                     for key in table[0] if key not in ("inhibitor", "seed")})
             for name in layers]
    bundle.say("Saturated layers", f"{len(groups)} silanols, {density:.2f} per nm²; means over "
               f"{len(layers['HMDS'])} runs.", markdown_table(means))
    bundle.say("Coverage and driving force", markdown_table(rows))
    bundle.say("What the runs say of themselves", markdown_table([
        dict(inhibitor=name, verdict=v.id, result=v.severity.name, what=v.summary)
        for name, runs in layers.items() for v in runs[0]["run"].verdicts.verdicts]))
    return bundle.close(dict(
        temperature_K=TEMPERATURE_K, reaction_energy_eV=REACTION_ENERGY_EV,
        silanols_nm2=density, isotherm=rows, saturated=table, means=means,
        bare={p: r.blocking_efficiency for p, r in bare.items()},
        saturated_delta_mu_eV=REACTION_ENERGY_EV + SATURATED_KT * kT(TEMPERATURE_K),
        sites={name: [dict(position_A=s.position, accessible=s.accessible)
                      for s in runs[0]["blocking"]["TiCl4"].per_site_status]
               for name, runs in layers.items()}), table)


if __name__ == "__main__":
    raise SystemExit(main())
