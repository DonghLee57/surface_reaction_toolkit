"""The same barriers in fewer force calls: the search for the saddle, and the ways down from it.

    python examples/barriers/fewer_force_calls/run.py [--out DIR] [--quick]

Hops of atoms on copper with EMT, each searched in three ways.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from ase.build import add_adsorbate, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import PALE, SERIES, bar_values, draw_atoms, panels

from srxnkit.atoms import QUICK_DESCENT, minimum_energy_path, relax_to_minimum
from srxnkit.paths import NEBSettings
from srxnkit.saddles import FollowingSettings

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
RELAX = FollowingSettings(fmax=0.01)
#: what is changed from one way to the next; the band before is the same
WAYS = {"dimer": dict(refine="dimer"), "surrogate": dict(refine="surrogate"),
        "surrogate, quick descent": dict(refine="surrogate", descent_settings=QUICK_DESCENT)}


class CountedEMT(EMT):
    """EMT that counts what it computes."""

    calls = 0

    def calculate(self, *args, **kwargs):
        self.calls += 1
        super().calculate(*args, **kwargs)


def hop(build, sites: tuple, element: str, height_A: float) -> tuple:
    """The relaxed atom on two neighboring hollows of a 2x2 slab, the lowest layer held."""
    ends = []
    for site in sites:
        slab = build("Cu", (2, 2, 3), vacuum=8.0)
        add_adsorbate(slab, element, height_A, site)
        slab.set_constraint(FixAtoms([a.index for a in slab if a.tag >= 2]))
        ends.append(relax_to_minimum(slab, EMT(), verify=False, settings=RELAX)["atoms"])
    return tuple(ends)


def searched(ends: tuple, name: str) -> tuple:
    """A row for each way, and the saddles."""
    rows, saddles = [], []
    for said, chosen in WAYS.items():
        calculator = CountedEMT()
        path = minimum_energy_path(*ends, calculator, tag=name, settings=NEBSettings(
            n_images=5, fmax=0.05, max_steps=300), **chosen)
        rows.append(dict(hop=name, way=said, barrier_eV=path["initial_barrier_eV"],
                         force_calls=calculator.calls, trusted=bool(path["trusted"])))
        saddles.append(path["atoms"])
    return rows, saddles


def draw(bundle: Bundle, rows: list, saddles: dict) -> None:
    names = list(saddles)
    fig, axes = panels(1, 2, (7.2, 3.2), width_ratios=(1.6, 1))
    for k, way in enumerate(WAYS):
        mine = [r for r in rows if r["way"] == way]
        y = np.arange(len(names))[::-1] + 0.27 * (1 - k)
        bars = axes[0].barh(y, [r["force_calls"] for r in mine], height=0.24, label=way,
                            color=(PALE, SERIES[0], SERIES[1])[k])
        bar_values(axes[0], bars, [str(r["force_calls"]) for r in mine], horizontal=True)
        axes[1].plot([r["barrier_eV"] for r in mine], np.arange(len(names))[::-1], ls="none",
                     marker="osD"[k], ms=10 - 3 * k, color=("#9a9a9a", *SERIES[:2])[k])
    for ax in axes:
        ax.set_yticks(np.arange(len(names))[::-1], names if ax is axes[0] else [""] * len(names))
        ax.tick_params(axis="y", length=0)
    axes[0].set(title="Force calls, band included", xlabel="force calls")
    axes[1].set(title="Barrier", xlabel="eV")
    axes[0].margins(x=0.14)
    axes[1].margins(y=0.4)
    axes[1].set_xlim(0.0, 1.25 * max(r["barrier_eV"] for r in rows))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    bundle.figure("fig1_force_calls", fig,
                  "Left: all force calls of a search, from the band to the check of both ends. "
                  "Right: the barrier each way gives; the marks lie on each other.")

    fig, axes = panels(1, len(names), (7.2, 2.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        draw_atoms(ax, saddles[name], depth_A=4.0)
        ax.set_title(name, fontsize=8.5)
    bundle.figure("fig2_saddles", fig, "The saddles from above: Cu tan, N blue, O red.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Barriers in fewer force calls", args)
    hops = {"N, Cu(111)": (fcc111, ("fcc", "hcp"), "N", 1.0)}
    if not args.quick:
        hops["O, Cu(111)"] = (fcc111, ("fcc", "hcp"), "O", 1.1)
        hops["Cu, Cu(111)"] = (fcc111, ("fcc", "hcp"), "Cu", 2.0)
    rows, saddles = [], {}
    for name, chosen in hops.items():
        found, structures = searched(hop(*chosen), name)
        rows += found
        saddles[name] = structures[0]
        bundle.structure(name.replace(", ", "_").replace("(", "").replace(")", ""), structures)
        barriers = [r["barrier_eV"] for r in found]
        apart = max(barriers) - min(barriers)
        bundle.check(f"barrier.same {name}", apart < 1e-3, f"{name}: the three ways give one "
                     "barrier", value=apart, expected="within 1 meV")
    bundle.check("path.trusted", all(r["trusted"] for r in rows), "every saddle has one "
                 "imaginary mode and leads down to both ends")
    for name in hops:
        calls = [r["force_calls"] for r in rows if r["hop"] == name]
        bundle.check(f"calls.fewer {name}", calls[2] < calls[0], f"{name}: the third way takes "
                     "fewer calls than the first", value=calls[2], expected=f"below {calls[0]}")
    draw(bundle, rows, saddles)
    bundle.say("Three ways", markdown_table(rows))
    return bundle.close(dict(searches=rows), rows)


if __name__ == "__main__":
    raise SystemExit(main())
