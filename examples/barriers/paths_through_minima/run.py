"""The way between two minima through others, and whether two structures are one.

    python examples/barriers/paths_through_minima/run.py [--out DIR] [--quick]

A: one atom on a surface of five wells, where the straight way is not the easy one.
B: an adsorbate moved by operations that change nothing, and by some that do.
"""

from __future__ import annotations

import heapq
import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.calculator import Calculator, all_changes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import BAD, GOOD, INK, MUTED, SERIES, panels
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from srxnkit.atoms import (
    ConnectedPathSettings,
    connected_path,
    match_structures,
    relax_to_minimum,
)
from srxnkit.numerics import rotation_about
from srxnkit.paths import NEBSettings
from srxnkit.surfaces import place_molecule, slab_sites

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
#: depth (eV), center and width (A) of each well: two ends, one above the line between
#: them, two below it
WELLS = np.array([[1.30, -2.00, 0.00, 0.62, 0.62], [1.20, 2.00, 0.00, 0.62, 0.62],
                  [0.75, 0.00, 1.05, 0.60, 0.50], [0.95, -0.88, -1.35, 0.60, 0.55],
                  [0.85, 0.88, -1.35, 0.60, 0.55]])
BOWL_EV_A2 = 0.06


def surface(x, y):
    """The energy at ``x``, ``y`` (arrays), eV."""
    energy = 0.5 * BOWL_EV_A2 * (x**2 + y**2)
    for depth, a, b, s, t in WELLS:
        energy = energy - depth * np.exp(-((x - a) ** 2) / (2 * s**2)
                                         - (y - b) ** 2 / (2 * t**2))
    return energy


class FiveWells(Calculator):
    """:func:`surface` for the first two coordinates of one atom, a spring for the third."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[0]
        depth, a, b, s, t = WELLS.T
        well = depth * np.exp(-((x - a) ** 2) / (2 * s**2) - (y - b) ** 2 / (2 * t**2))
        slope = [BOWL_EV_A2 * x + (well * (x - a) / s**2).sum(),
                 BOWL_EV_A2 * y + (well * (y - b) / t**2).sum(), 2.0 * z]
        self.results = dict(energy=float(surface(x, y)) + z**2, forces=-np.array([slope]))


def lowest_pass(start, end, step: float = 0.02) -> float:
    """The least energy the highest point of a way from ``start`` to ``end`` can have, by
    flooding a grid: no band and no saddle search."""
    axis = np.arange(-3.2, 3.2 + step / 2, step)
    energy = surface(axis[:, None], axis[None, :])
    first, last = (tuple(int(round((v + 3.2) / step)) for v in p[:2]) for p in (start, end))
    level = np.full(energy.shape, np.inf)
    level[first] = energy[first]
    queue = [(float(energy[first]), first)]
    while queue:
        high, (i, j) = heapq.heappop(queue)
        if (i, j) == last:
            return high
        for u, v in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= u < len(axis) and 0 <= v < len(axis):
                reached = max(high, float(energy[u, v]))
                if reached < level[u, v]:
                    level[u, v] = reached
                    heapq.heappush(queue, (reached, (u, v)))
    raise RuntimeError("the grid does not join the two points")


def searched(bundle: Bundle, quick: bool) -> dict:
    ends = [relax_to_minimum(Atoms("H", [[x, 0, 0]]), FiveWells(), rigid="none",
                             verify=False)["atoms"] for x in (-2.0, 2.0)]
    options = ConnectedPathSettings(
        settings=NEBSettings(n_images=7 if quick else 9, fmax=5e-3), interpolation="linear",
        tolerance_A=0.1)
    common = dict(calculator=FiveWells(), rigid="none")
    direct = connected_path(*ends, options=options, **common)
    lowest = connected_path(*ends, options=ConnectedPathSettings(
        settings=options.settings, interpolation="linear", tolerance_A=0.1,
        lower_routes=True, max_cycles=15), **common)
    chain, graph = lowest["chain"], lowest["graph"]
    flooded = lowest_pass(ends[0].positions[0], ends[1].positions[0])
    bundle.report.absorb(lowest["guards"], source="lowest chain")
    bundle.check("chain.lowest_pass", abs(chain["highest_saddle_eV"] - flooded) < 2e-3,
                 "the highest saddle of the chain is the lowest pass that flooding a grid finds",
                 value=chain["highest_saddle_eV"], expected=f"{flooded:.4f} eV, within 2 meV")
    bundle.check("chain.lower_than_direct",
                 chain["overall_barrier_eV"] < direct["chain"]["overall_barrier_eV"] - 0.05,
                 "asking for lower routes leaves the first one found",
                 value=chain["overall_barrier_eV"],
                 expected=f"below {direct['chain']['overall_barrier_eV']:.3f} eV")
    for k, m in enumerate(graph.minima):
        bundle.structure(f"minimum_{k}", Atoms("H", m.x.reshape(-1, 3)), energy_eV=m.energy_eV)
    for k, s in enumerate(graph.saddles):
        bundle.structure(f"saddle_{k}", Atoms("H", s.x.reshape(-1, 3)), energy_eV=s.energy_eV,
                         joins=" ".join(map(str, s.minima)))
    bundle.structure("lowest_chain", lowest["atoms"])
    return dict(direct=direct, lowest=lowest, flooded=flooded)


# --- B


def pairs_of_structures() -> list:
    """``(title, first, second, whether they are one, settings)``."""
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    sites, _ = slab_sites(slab)
    hollows = [s for s in sites if s.kind == "hollow"]
    co = molecule("CO")
    carbon = int(np.flatnonzero(co.numbers == 6)[0])
    on = {k: place_molecule(slab, co, site, binding=carbon, height_A="bonded")
          for k, site in enumerate(hollows)}
    first = on[0]

    moved = first.copy()
    moved.positions += (slab.cell[0] + 2 * slab.cell[1]) / 3
    turned = first.copy()
    turned.positions = first.positions @ rotation_about([0, 0, 1.0], 2 * np.pi / 3).T
    wrapped = first.copy()
    wrapped.positions += [1.7, -2.3, 0.4]
    wrapped.wrap()
    order = np.random.default_rng(0).permutation(len(first))
    renumbered = first[order]
    renumbered.positions += slab.cell[1] / 3
    flipped = place_molecule(slab, co, hollows[0], binding=1 - carbon, height_A="bonded")
    x = np.array([[0, 0, 0], [0.63, 0.63, 0.63], [0.8, -0.8, -0.8], [-1.02, 1.02, -1.02],
                  [-1.1, -1.1, 1.1]])
    chiral = Atoms("CHFClBr", x)
    mirrored = Atoms("CHFClBr", x * [-1, 1, 1])
    return [("moved by a surface vector", first, moved, True, {}),
            ("turned by 120°", first, turned, True, {}),
            ("shifted and wrapped", first, wrapped, True, {}),
            ("renumbered and moved", first, renumbered, True, {}),
            ("CHFClBr, mirror admitted", chiral, mirrored, True, dict(mirror=True)),
            ("CHFClBr, its mirror image", chiral, mirrored, False, {}),
            ("the other hollow", first, on[1], False, {}),
            ("CO upside down", first, flipped, False, {})]


def compared(bundle: Bundle) -> list:
    rows = []
    for k, (title, first, second, same, given) in enumerate(pairs_of_structures()):
        match = match_structures(first, second, **given)
        bundle.check(f"match.{k}", match.matched == same,
                     f"{title}: {'one structure' if same else 'two structures'}",
                     value=match.rmsd_A if np.isfinite(match.rmsd_A) else None)
        rows.append(dict(pair=title, matched=match.matched,
                         rmsd_A=match.rmsd_A if np.isfinite(match.rmsd_A) else None,
                         largest_displacement_A=match.max_disp_A
                         if np.isfinite(match.max_disp_A) else None,
                         reason=match.reason or None))
        bundle.structure(f"pair_{k}_{'same' if same else 'different'}", [first, second],
                         pair=title.replace("°", " degrees"), matched=match.matched)
    return rows


def draw_landscape(bundle: Bundle, found: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.7), width_ratios=(1.2, 1))
    graph, chain = found["lowest"]["graph"], found["lowest"]["chain"]
    first = found["direct"]["chain"]
    x, y = np.linspace(-3.1, 3.1, 240), np.linspace(-2.5, 2.2, 180)
    energy = surface(x[None, :], y[:, None])
    shades = LinearSegmentedColormap.from_list("depth", ["#8f8f8f", "#f7f7f7"])
    levels = np.arange(-1.3, 0.5, 0.1)
    left.contourf(x, y, energy, levels=levels, cmap=shades, extend="both")
    left.contour(x, y, energy, levels=levels, colors="white", linewidths=0.5,
                 linestyles="solid")

    def at(node):
        return np.reshape(node.x, (-1, 3))[0, :2]
    on_chain = set(chain["saddles"])
    for k, s in enumerate(graph.saddles):
        a, b = (at(graph.minima[m]) for m in s.minima)
        way = np.array([a, at(s), b])
        left.plot(*way.T, color=SERIES[1] if k in on_chain else SERIES[0],
                  lw=2.4 if k in on_chain else 1.5, ls="-" if k in on_chain else (0, (4, 2)),
                  zorder=3)
        left.scatter(*at(s), marker="X", s=48, color=SERIES[1] if k in on_chain else SERIES[0],
                     edgecolor="white", lw=0.8, zorder=5)
    for k, m in enumerate(graph.minima):
        left.scatter(*at(m), s=130, color="white", edgecolor=INK, zorder=6)
        left.text(*at(m), str(k), ha="center", va="center", fontsize=7.5, zorder=7)
    left.set(xlabel="x (Å)", ylabel="y (Å)", aspect="equal", xlim=(-3.1, 3.1), ylim=(-2.5, 2.2),
             title="Minima, saddles and the ways found")

    for path, color, style, width in ((first, SERIES[0], (0, (4, 2)), 1.5),
                                      (chain, SERIES[1], "-", 2.4)):
        height = np.array(path["energies_eV"]) - path["energies_eV"][0]
        place = np.linspace(0, 1, len(height))
        right.plot(place, height, color=color, ls=style, lw=1.0, zorder=2)
        for p, e in zip(place, height):
            right.plot([p - 0.035, p + 0.035], [e, e], color=color, lw=width + 1.2, zorder=3)
        k = 2 * path["rate_limiting_step"] + 1
        right.annotate(f"{height[k]:.3f} eV", (place[k], height[k]), xytext=(0, 5),
                       textcoords="offset points", ha="center", fontsize=8)
    top = first["overall_barrier_eV"]
    right.set(ylim=(-0.1 * top, 1.2 * top), xlim=(-0.08, 1.08), xticks=[0, 1],
              xticklabels=["initial", "final"], ylabel="energy from the initial minimum (eV)",
              title="Along each way")
    fig.legend(handles=[
        Line2D([], [], color=SERIES[0], ls=(0, (4, 2)), label="other ways; right: the first found"),
        Line2D([], [], color=SERIES[1], lw=2.4, label="lowest chain"),
        Line2D([], [], ls="none", marker="X", color=MUTED, label="saddle")],
        loc="outside lower center", ncols=3)
    bundle.figure("fig1_landscape_and_chain", fig,
                  "Left: the five wells (dark is deep), the minima (numbered) and saddles found, "
                  "joined as each saddle descends. Right: energies along the first chain found "
                  "and along the one with the lowest highest saddle.")


def draw_matches(bundle: Bundle, rows: list) -> None:
    fig, axes = panels(1, 2, (7.2, 3.5), sharey=True)
    places = -np.arange(len(rows))
    for ax, (key, title, limit) in zip(axes, (
            ("rmsd_A", "Root mean square", 0.1), ("largest_displacement_A", "Farthest atom", 0.3))):
        colors = [SERIES[0] if r["matched"] else SERIES[1] for r in rows]
        values = [r[key] or 0.0 for r in rows]
        ax.barh(places, values, height=0.5, color=colors)
        for p, r, v in zip(places, rows, values):
            text = "cannot be laid on it" if r[key] is None else f"{v:.2f}"
            ax.annotate(text, (v, p), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.axvline(limit, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
        ax.annotate(f"limit {limit} Å", (limit, 0.62), xytext=(3, 0), fontsize=7.5,
                    textcoords="offset points", va="center")
        ax.set(title=title, xlabel="distance after the best motion (Å)", ylim=(places[-1] - 0.6, 1),
               xlim=(0, 1.35 * max([*values, 1.5 * limit])))
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(places, [r["pair"] for r in rows])
    for tick, r in zip(axes[1].get_yticks(), rows):
        axes[1].annotate("one" if r["matched"] else "two", (1.0, tick), va="center",
                         xycoords=("axes fraction", "data"), ha="right", fontsize=8,
                         color=GOOD if r["matched"] else BAD, fontweight="bold")
    fig.legend(handles=[Line2D([], [], lw=6, color=c, label=t) for t, c in (
        ("one structure", SERIES[0]), ("two structures", SERIES[1]))],
        loc="outside lower center", ncols=2)
    bundle.figure("fig2_structure_matching", fig,
                  "CO in a hollow of Cu(111) and a chiral molecule, each against a moved copy or "
                  "another structure. Both limits have to hold, and the bonds to agree.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    # the general check of a minimum, loud on the one imaginary mode a saddle must have
    logging.getLogger("srxnkit").setLevel(logging.CRITICAL)
    bundle = Bundle(NAME, "Connected paths and structure matching", args)
    found = searched(bundle, args.quick)
    rows = compared(bundle)
    draw_landscape(bundle, found)
    draw_matches(bundle, rows)

    lowest, direct = found["lowest"], found["direct"]
    steps = [dict(step=k, **{key: value for key, value in step.items()})
             for k, step in enumerate(lowest["chain"]["steps"])]
    bundle.say("The two chains", markdown_table([dict(
        search=name, bands=len(run["cycles"]), minima=len(run["graph"].minima),
        saddles=len(run["graph"].saddles), steps=len(run["chain"]["saddles"]),
        barrier_eV=run["chain"]["overall_barrier_eV"], force_calls=run["force_calls"])
        for name, run in (("first chain", direct), ("lower_routes=True", lowest))]),
        f"Flooding a grid of the surface gives {found['flooded']:.4f} eV for the lowest pass; the "
        f"highest saddle of the chain is at {lowest['chain']['highest_saddle_eV']:.4f} eV.")
    bundle.say("Steps of the lowest chain", markdown_table(steps))
    bundle.say("One structure or two", markdown_table(rows))
    return bundle.close(dict(
        lowest_pass_by_flooding_eV=found["flooded"], first_chain=direct["chain"],
        lowest_chain=lowest["chain"], bands_run=len(lowest["cycles"]),
        minima=[dict(position_A=m.x, energy_eV=m.energy_eV) for m in lowest["graph"].minima],
        saddles=[dict(position_A=s.x, energy_eV=s.energy_eV, joins=s.minima)
                 for s in lowest["graph"].saddles], matches=rows), rows)


if __name__ == "__main__":
    raise SystemExit(main())
