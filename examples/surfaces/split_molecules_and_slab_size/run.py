"""Molecules that adsorb in pieces, and how large a slab has to be.

    python examples/surfaces/split_molecules_and_slab_size/run.py [--out DIR] [--quick]

The two H of H2 on Cu(111), every distinct way to put them, relaxed with EMT; and the adsorption
energy of Cu on Cu(100) on slabs of more layers and wider cells.
"""

from __future__ import annotations

import logging
import sys
from math import comb
from pathlib import Path

from ase import Atoms
from ase.build import add_adsorbate, fcc100, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import INK, SERIES, draw_atoms, panels

from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import (
    dissociated_candidates,
    relax_candidates,
    scan_slab_size,
    smallest_converged,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
#: farther apart than in H2, near enough to have come from one
APART_A = (1.48, 3.0)
TOLERANCE_EV = 0.02
RELAX = FollowingSettings(fmax=0.005, max_relax_steps=1000)


def split_hydrogen(bundle: Bundle, quick: bool) -> tuple:
    """Every distinct placement of two H, and the lowest minima they relax to."""
    slab = fcc111("Cu", (2, 2, 3), vacuum=8.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag > 1]))
    every = dissociated_candidates(slab, ("H", "H"))
    near = dissociated_candidates(slab, ("H", "H"), min_distance_A=APART_A[0],
                                  max_distance_A=APART_A[1])
    sites = len(every.every_site)
    bundle.check("placements.all", every.arrangements == comb(sites, 2), "the distinct "
                 "placements stand for every choice of two sites", value=every.arrangements,
                 expected=f"{comb(sites, 2)}")
    chosen = set(range(3 if quick else len(near.candidates)))
    records = relax_candidates(near, EMT(), bundle.out / "structures" / "relaxed",
                               indices=chosen, settings=RELAX)
    lowest = min(r.energy_eV for r in records if r.is_minimum)
    rows = [dict(placement=near.candidates[r.index].name, ways=near.candidates[r.index]
                 .multiplicity, ends_on=" + ".join(r.end_sites), pieces=" ".join(r.pieces),
                 energy_eV=r.energy_eV - lowest, minimum=bool(r.is_minimum)) for r in records]
    bundle.check("relaxed.minimum", all(r["minimum"] for r in rows),
                 "every placement comes to rest in a minimum")
    for file in sorted((bundle.out / "structures" / "relaxed").rglob("*")):
        if file.is_file():
            bundle.path(file.relative_to(bundle.out).as_posix())
    counts = dict(sites=sites, choices=comb(sites, 2), distinct=len(every.candidates),
                  distinct_near=len(near.candidates))
    return counts, rows, [near.candidates[r.index].structure for r in records]


def build(layers: int, size: tuple) -> Atoms:
    slab = fcc100("Cu", (*size, layers), vacuum=8.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == layers]))
    return slab


def place(slab: Atoms) -> Atoms:
    slab = slab.copy()
    add_adsorbate(slab, "Cu", 1.8, "hollow")
    return slab


def slab_size(bundle: Bundle, quick: bool) -> tuple:
    """The two scans and what each decides."""
    atom = Atoms("Cu", calculator=EMT()).get_potential_energy()
    layers = (2, 3, 4) if quick else (2, 3, 4, 5, 6)
    thick = scan_slab_size(build, place, EMT(), atom, layers=layers, sizes=[(2, 2)])
    wide = scan_slab_size(build, place, EMT(), atom, layers=[3],
                          sizes=[(1, 1), (2, 2), (3, 3)] if quick
                          else [(1, 1), (2, 2), (3, 3), (4, 4)])
    chosen = (smallest_converged(thick, lambda p: p.layers, TOLERANCE_EV),
              smallest_converged(wide, lambda p: p.image_distance_A, TOLERANCE_EV))
    for points, best, said in ((thick, chosen[0], "layers"), (wide, chosen[1], "cell")):
        off = None if best is None else max(
            abs(p.adsorption_eV - best.adsorption_eV) for p in points[points.index(best):])
        bundle.check(f"size.{said}", off is not None and off <= TOLERANCE_EV,
                     "the size taken is within the tolerance of every larger one", value=off,
                     expected=f"at most {TOLERANCE_EV} eV")
    rows = [dict(scan=said, slab=p.label, atoms=p.n_atoms, adsorption_eV=p.adsorption_eV,
                 taken=p is best) for points, best, said in (
        (thick, chosen[0], "layers"), (wide, chosen[1], "cell")) for p in points]
    return thick, wide, chosen, rows


def draw(bundle: Bundle, starts: list, thick: list, wide: list, chosen: tuple) -> None:
    fig, axes = panels(1, 2, (7.2, 3.0))
    for ax, points, best, x, label, title in (
            (axes[0], thick, chosen[0], lambda p: p.layers, "layers", "Thickness, 2x2 cell"),
            (axes[1], wide, chosen[1], lambda p: p.image_distance_A,
             "distance to the next atom (Å)", "Width, 3 layers")):
        ax.plot([x(p) for p in points], [p.adsorption_eV for p in points], color=SERIES[0],
                marker="o", ms=5)
        if best is not None:
            ax.axhspan(best.adsorption_eV - TOLERANCE_EV, best.adsorption_eV + TOLERANCE_EV,
                       color=SERIES[0], alpha=0.12, lw=0)
            ax.plot([x(best)], [best.adsorption_eV], marker="o", ms=11, mfc="none", mec=INK)
        ax.set(title=title, xlabel=label, ylabel="adsorption energy (eV)")
        ax.margins(x=0.1, y=0.2)
    axes[0].set_xticks([p.layers for p in thick])
    bundle.figure("fig1_slab_size", fig, "Adsorption energy of Cu on Cu(100) by EMT against the "
                  "size of the slab. Circle: the size taken; band: the tolerance around it.")
    shown = starts[:5]
    fig, axes = panels(1, len(shown), (7.2, 2.2), squeeze=False)
    for k, (ax, atoms) in enumerate(zip(axes[0], shown)):
        draw_atoms(ax, atoms, depth_A=3.0)
        ax.set_title(f"{k + 1}", fontsize=8.5)
    bundle.figure("fig2_split_hydrogen", fig, "The first distinct ways to put the two H of H2 on "
                  "Cu(111), as placed.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Split molecules, and the size of a slab", args)
    counts, rows, starts = split_hydrogen(bundle, args.quick)
    for k, atoms in enumerate(starts):
        bundle.structure(f"split_{k + 1}", atoms)
    thick, wide, chosen, sizes = slab_size(bundle, args.quick)
    draw(bundle, starts, thick, wide, chosen)
    bundle.say("Size of the slab", markdown_table(sizes))
    bundle.say("Placements", markdown_table([counts]))
    bundle.say("Relaxed", markdown_table(rows), "Energies are from the lowest.")
    return bundle.close(dict(placements=counts, relaxed=rows, sizes=sizes), sizes)


if __name__ == "__main__":
    raise SystemExit(main())
