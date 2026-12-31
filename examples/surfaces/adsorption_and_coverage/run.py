"""Molecules on one site, on two, and several at once: every distinct start, relaxed.

    python examples/surfaces/adsorption_and_coverage/run.py [--out DIR] [--quick]

CO, formate, ethylene, O and H on Cu(111) and Cu(100).  O is relaxed with EMT, which holds
it in the hollows; formate and ethylene, whose bonds EMT does not know, with a model that
keeps them whole (``whole_molecule.py``).
"""

from __future__ import annotations

import logging
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc111, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import (
    ELEMENTS,
    PALE,
    SERIES,
    bar_values,
    draw_atoms,
    formula,
    panels,
)
from matplotlib.gridspec import GridSpec
from whole_molecule import WholeMoleculeOnMetal

from srxnkit.atoms import match_structures
from srxnkit.reactions import hill_formula
from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import (
    adsorption_candidates,
    bidentate_candidates,
    coverage_candidates,
    relax_candidates,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
FORMATE = Atoms("CHOO", [[0, 0, 0], [0, 0, 1.10], [1.12, 0, -0.56], [-1.12, 0, -0.56]])
RELAXATION = FollowingSettings(fmax=0.02, curvature_method="lanczos")


def copper(facet, size, held: bool = False):
    slab = facet("Cu", size, vacuum=7.5)
    if held:
        slab.set_constraint(FixAtoms(mask=[atom.tag == size[2] for atom in slab]))
    return slab


def enumerated(quick: bool) -> list:
    """Every way to place the molecules, and how many of them are distinct."""
    n = 2 if quick else 3
    co, wide = molecule("CO"), {f: copper(f, (n, n, 4)) for f in (fcc111, fcc100)}
    half = {f: copper(f, (2, 2, 4)) for f in (fcc111, fcc100)}
    cell = f"{n}x{n}"
    cases = [("one site", f"CO, Cu(111) {cell}", adsorption_candidates(wide[fcc111], co, 1)),
             ("two sites", f"HCOO, Cu(111) {cell}",
              bidentate_candidates(wide[fcc111], FORMATE)),
             ("two sites", f"C2H4, Cu(100) {cell}",
              bidentate_candidates(wide[fcc100], molecule("C2H4"))),
             ("coverage", "2 O, Cu(100) 2x2", coverage_candidates(half[fcc100], [("O", 2)])),
             ("coverage", "O + H, Cu(100) 2x2",
              coverage_candidates(half[fcc100], [("O", 1), ("H", 1)])),
             ("coverage", "CO + O, Cu(111) 2x2",
              coverage_candidates(half[fcc111], [(co, 1, 1), ("O", 1)]))]
    out = []
    for kind, name, found in cases:
        times = [c.multiplicity if kind != "one site"
                 else c.site_multiplicity * c.orientation_multiplicity
                 for c in found.candidates]
        crowded = found.n_crowded if kind == "coverage" else 0
        out.append(dict(kind=kind, name=name, candidates=found.candidates, times=times,
                        crowded=crowded, found=found, total=sum(times) + crowded,
                        coverage=found.coverage if kind == "coverage" else None))
    return out


def distances(atoms) -> np.ndarray:
    return np.linalg.norm(atoms.positions[:, None] - atoms.positions[None], axis=-1)


def relaxed_starts(found, calculator, *, molecule=None, starts=None) -> list:
    """The candidates relaxed, and equal minima merged; of a ``molecule``, how far its
    inner distances came from those it began with."""
    with tempfile.TemporaryDirectory() as folder:
        done = relax_candidates(found, calculator, folder, settings=RELAXATION, indices=starts)
    place = {r.index: k for k, r in enumerate(done)}
    out = []
    for r in done:
        same = None if r.same_as is None else place[r.same_as]
        strain = None if molecule is None else float(np.abs(
            distances(r.structure[-len(molecule):]) - distances(molecule)).max())
        out.append(dict(
            start=r.start, atoms=r.structure, energy=r.energy_eV, minimum=r.is_minimum,
            converged=r.converged, pieces=r.pieces, end=r.end_state, strain=strain,
            same_as=same, rmsd=None if same is None else match_structures(
                done[same].structure, r.structure).rmsd_A))
    return out


def relaxed_families(quick: bool) -> dict:
    """``{name: (what has to be left of it, records)}``.  EMT holds O on copper; a
    molecule is relaxed with a potential that keeps it whole."""
    slab = copper(fcc100, (2, 2, 2 if quick else 3), held=True)
    starts = {"O": [1], "2 O": [1, 2], "HCOO": [4]} if quick else {}
    out = {
        "O": (("O",), relaxed_starts(adsorption_candidates(slab, Atoms("O")), EMT(),
                                     starts=starts.get("O"))),
        "2 O": (("O", "O"), relaxed_starts(coverage_candidates(slab, [("O", 2)]), EMT(),
                                           starts=starts.get("2 O")))}
    molecules = {"HCOO": FORMATE} if quick else {"HCOO": FORMATE, "C2H4": molecule("C2H4")}
    for name, adsorbate in molecules.items():
        found = bidentate_candidates(slab, adsorbate)
        out[name] = ((hill_formula(adsorbate.get_chemical_symbols()),), relaxed_starts(
            found, WholeMoleculeOnMetal(adsorbate, found.donors[0]), molecule=adsorbate,
            starts=starts.get(name)))
    return out


def draw_reduction(bundle: Bundle, cases: list) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.3), sharey=True, width_ratios=(1.25, 1))
    names = [formula(c["name"]) for c in cases][::-1]
    kept = np.array([sum(c["times"]) for c in cases][::-1])
    crowded = np.array([c["crowded"] for c in cases][::-1])
    left.barh(names, kept, height=0.55, color=SERIES[0], label="with room")
    bars = left.barh(names, crowded, left=kept, height=0.55, color=PALE, edgecolor="white",
                     label="too near each other")
    for bar, a, b in zip(bars, kept, crowded):
        left.annotate(f"{a + b}" + (f", {b} left out" if b else ""),
                      (a + b, bar.get_y() + bar.get_height() / 2), xytext=(3, 0),
                      textcoords="offset points", va="center", fontsize=7.5)
    left.set(xlim=(0, 1.45 * (kept + crowded).max()), xlabel="arrangements in the cell",
             title="All arrangements")
    distinct = [len(c["times"]) for c in cases][::-1]
    bars = right.barh(names, distinct, height=0.55, color=SERIES[1])
    bar_values(right, bars, [
        "{}: {}".format(n, ", ".join(f"{k}×{m}" for m, k in sorted(Counter(c["times"]).items())))
        for n, c in zip(distinct, cases[::-1])], horizontal=True)
    right.set(xlim=(0, 2.6 * max(distinct)), xlabel="distinct by symmetry",
              title="Distinct: how many × multiplicity")
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=2)
    bundle.figure("fig1_symmetry_reduction", fig,
                  "Left: every arrangement in the cell as given, and those left out because two "
                  "adsorbates are too near. Right: what symmetry leaves; 4×54 is four "
                  "candidates that stand for 54 arrangements each.")


def draw_spectrum(bundle: Bundle, families: dict) -> None:
    distinct = [(name, k, r) for name, records in families.items()
                for k, r in enumerate(records) if r["same_as"] is None]
    fig = panels(1, 1, (7.2, 5.2))[0]
    fig.clear()
    grid = GridSpec(3, len(distinct), figure=fig, height_ratios=(1.25, 0.8, 1.5))
    letters = {}
    for column, (name, k, record) in enumerate(distinct):
        letter = letters[name, k] = "abcdefghij"[column]
        for row, view in enumerate(("top", "side")):
            ax = fig.add_subplot(grid[row, column])
            colors = [ELEMENTS.get(s, PALE) for s in record["atoms"].get_chemical_symbols()]
            low = record["atoms"].positions[:, 2].min()
            window = None if view == "top" else ((-0.9, 6.0), (low - 1.2, low + 6.9))
            draw_atoms(ax, record["atoms"], view=view, colors=colors, pad_A=0.9, window=window)
            if view == "top":
                ax.set_title(f"{letter}  {formula(name)}", fontsize=8.5)
    ax = fig.add_subplot(grid[2, :])
    for column, (name, records) in enumerate(families.items()):
        zero = min(r["energy"] for r in records)
        for k, r in enumerate(records):
            if r["same_as"] is not None:
                continue
            others = [q for q in records if q["same_as"] == k]
            merged = len(others)
            level = 1000 * (min(q["energy"] for q in [r, *others]) - zero)
            ax.plot([column - 0.3, column + 0.05], [level, level], color=SERIES[column], lw=3,
                    solid_capstyle="butt")
            ax.annotate(f"{letters[name, k]}: {1 + merged} start{'s' if merged else ''}",
                        (column + 0.05, level), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8)
    minima = {name: sum(r["same_as"] is None for r in rs) for name, rs in families.items()}
    ax.set_xticks(range(len(families)), [
        f"{formula(name)}\n{len(families[name])} starts, {n} {'minimum' if n == 1 else 'minima'}"
        for name, n in minima.items()])
    ax.margins(y=0.25)
    ax.set(xlim=(-0.5, len(families) - 0.3), ylabel="energy above\nthe lowest (meV)")
    ax.tick_params(axis="x", length=0)
    bundle.figure("fig2_relaxed_spectrum", fig,
                  "The distinct minima from above and from the side (Cu tan, O red, C dark gray, "
                  "H white), and their energies, each group from its own lowest. Starts that "
                  "ended in the same structure are counted on one level.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Adsorption on one site, on two, and coverage", args)
    cases = enumerated(args.quick)
    for case in cases:
        if case["kind"] == "coverage":
            total = case["found"].n_apart
            bundle.check(f"multiplicity {case['name']}", case["total"] == total,
                         f"{case['name']}: the multiplicities and those left out add up to all",
                         value=case["total"], expected=str(total))
        elif case["kind"] == "two sites":
            total = case["found"].arrangements
            bundle.check(f"multiplicity {case['name']}", case["total"] == total,
                         f"{case['name']}: the multiplicities add up to all", expected=str(total),
                         value=case["total"])
        step = "bidentate" if case["kind"] == "two sites" else "coverage"
        if case["kind"] != "one site":
            for k, c in enumerate(case["candidates"][:3]):
                name = "".join(ch if ch.isalnum() else "_" for ch in case["name"].split(" 2x")[0])
                bundle.structure(f"{step}_{name}_{k}".replace("__", "_"), c.structure,
                                 multiplicity=c.multiplicity,
                                 sites=" ".join(s.label for s in c.sites))

    families, table = {}, []
    for name, (whole, records) in relaxed_families(args.quick).items():
        families[name] = records
        lowest = min(r["energy"] for r in records)
        bundle.check(f"minima {name}", all(r["minimum"] for r in records),
                     f"{name}: every start converged to a minimum (no imaginary mode)",
                     value=sum(r["minimum"] for r in records), expected=str(len(records)))
        bundle.check(f"whole {name}", all(r["pieces"] == whole for r in records),
                     f"{name}: what was put on the slab is still there, in no other pieces",
                     value=sum(r["pieces"] == whole for r in records), expected=str(len(records)))
        for k, r in enumerate(records):
            table.append(dict(adsorbate=name, start_number=k, start=r["start"], end=r["end"],
                              converged=r["converged"], minimum=r["minimum"],
                              whole=r["pieces"] == whole,
                              energy_eV=r["energy"], above_lowest_meV=1000 * (r["energy"] - lowest),
                              same_as=r["same_as"], rmsd_to_it_A=r["rmsd"],
                              molecule_strain_A=r["strain"]))
            if r["same_as"] is None:
                bundle.structure(f"minimum_{name.replace(' ', '')}_{k}", r["atoms"],
                                 energy_eV=r["energy"], start=r["start"])
    draw_reduction(bundle, cases)
    draw_spectrum(bundle, families)

    bundle.say("Method", (
        "Orientations of a molecule are reduced by the operations that keep its site, pairs of "
        "sites and coverages by the operations of the whole slab. Each candidate is then "
        "relaxed by `relax_candidates`, which merges those that ended in one minimum."))
    bundle.say("Arrangements", markdown_table([dict(
        case=c["name"], kind=c["kind"], arrangements=c["total"], too_near=c["crowded"],
        distinct=len(c["times"]), multiplicities=" ".join(map(str, c["times"])))
        for c in cases]))
    bundle.say("Relaxed starts", markdown_table(table),
               "O is relaxed with EMT, formate and ethylene with a model that keeps them whole: "
               "`molecule_strain_A` is the largest change of a distance inside the molecule. "
               "Energies are compared within one adsorbate only.")
    return bundle.close(dict(
        enumeration=[dict(case=c["name"], kind=c["kind"], coverage_ML=c["coverage"],
                          arrangements=c["total"], too_near=c["crowded"],
                          distinct=len(c["times"]), multiplicities=c["times"]) for c in cases],
        relaxed=table), table)


if __name__ == "__main__":
    raise SystemExit(main())
