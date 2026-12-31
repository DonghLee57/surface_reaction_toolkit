"""Every numbering with every way to make images, over the cases of ``cases.py``.

    python examples/studies/ligand_images/compare.py [--case N ...] [--energies] [--band STEPS]

Numberings of the final end:

    given         as the two ends came
    by element    least displacement, element by element: ignores bonds
    by fragment   least displacement that keeps every bond
                  (srxnkit.graphs.relabeling)
    by path       the shortest way around the metal
                  (srxnkit.paths.match_ligands)

Images: a straight line, the image dependent pair potential (IDPP, from ASE)
and srxnkit.paths.ligand_images.

Written to ``runs/ligand_images/``: ``results.json``, the images as extended
XYZ, and ``review.html``, where any two of them play side by side.  With
``--energies`` every image is also given its energy, and with ``--band`` a
band is run for that many steps from each sound or best start; both need the
``sevenn`` package.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings

import numpy as np
from ase import Atoms
from ase.io import write
from cases import HERE, cases
from scipy.optimize import linear_sum_assignment

from srxnkit.graphs.relabeling import least_motion_relabeling
from srxnkit.paths import image_report, ligand_images, match_ligands

OUT = HERE.parents[2] / "runs" / "ligand_images"
IMAGES = 9


def by_element(case, symbols):
    a, b = case.initial.positions, case.final.positions
    order = np.arange(len(a))
    fixed = set(case.held) | set(case.keep)
    for element in set(symbols):
        some = [i for i, s in enumerate(symbols) if s == element and i not in fixed]
        cost = ((a[some][:, None] - b[some][None]) ** 2).sum(-1)
        rows, columns = linear_sum_assignment(cost)
        order[np.array(some, int)[rows]] = np.array(some, int)[columns]
    return order.tolist()


def by_fragment(case, symbols):
    free = [i for i in range(len(symbols)) if i not in case.held]
    return least_motion_relabeling(symbols, case.initial.positions, case.final.positions,
                                   case.bonds, case.bonds_final, movable=free)[0]


def by_path(case, symbols):
    return match_ligands(case.initial.positions, case.final.positions, symbols,
                         case.bonds, case.bonds_final, held=case.held, keep=case.keep,
                         exchange_ligands=case.renumber)[0]


def straight(case, b, symbols, bonds_final):
    t = np.linspace(0, 1, IMAGES + 2)[:, None, None]
    return (1 - t) * case.initial.positions + t * b


def idpp(case, b, symbols, bonds_final):
    from ase.mep.neb import idpp_interpolate
    images = [Atoms(symbols, x) for x in straight(case, b, symbols, bonds_final)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        idpp_interpolate(images, traj=None, log=None, fmax=0.1, steps=200)
    return np.array([i.positions for i in images])


def around(case, b, symbols, bonds_final):
    return ligand_images(case.initial.positions, b, symbols, case.bonds, bonds_final,
                         n_images=IMAGES, held=case.held)


NUMBERINGS = {"given": lambda c, s: list(range(len(s))), "by element": by_element,
              "by fragment": by_fragment, "by path": by_path}
MAKERS = {"straight": straight, "IDPP": idpp, "ligands": around}


def compared(case, skip_torn=False) -> dict:
    """Every numbering and maker of one case, with what they do to the atoms.
    ``torn`` -- bonds the numbering breaks that the step does not; with
    ``skip_torn`` no images are made from such a numbering."""
    symbols = case.initial.get_chemical_symbols()
    out = dict(name=case.name, question=case.question, symbols=symbols, results=[])
    paths = {name: number(case, symbols) for name, number in NUMBERINGS.items()}
    # the fewest bonds the two graphs can differ by: what the step changes
    differ = {}
    for name, order in paths.items():
        back = np.argsort(order)
        differ[name] = frozenset((min(p, q), max(p, q)) for p, q in (
            (int(back[i]), int(back[j])) for i, j in case.bonds_final))
    step = min(len(case.bonds ^ b) for b in differ.values())
    out["bonds"] = sorted(case.bonds)
    for name, order in paths.items():
        b = case.final.positions[order]
        if name != "by path" and not case.renumber and name != "given":
            continue                         # the numbers say who goes where
        torn = (len(case.bonds ^ differ[name]) - step) // 2
        for maker, make in MAKERS.items():
            if torn and skip_torn:
                out["results"].append(dict(numbering=name, images=maker, torn=torn, sound=False))
                continue
            x = make(case, b, symbols, differ[name])
            r = image_report(x, symbols, case.bonds, differ[name], held=case.held)
            out["results"].append(dict(
                numbering=name, images=maker, torn=torn, sound=bool(r.sound() and not torn),
                through_metal=r.through_metal, contact=r.contact, stretch=r.stretch,
                squeeze=r.squeeze, length=r.length, positions=x))
    return out


def with_energies(done, held, band_steps):
    """``peak_eV`` -- the highest image over the higher end; ``band_eV`` and
    ``band_fmax`` -- the same, and the largest force, after a short band."""
    from ase.constraints import FixAtoms
    from ase.mep import NEB
    from ase.optimize import FIRE
    from sevenn.calculator import SevenNetCalculator

    from srxnkit.atoms.band_start import with_stored_ends
    calculator = SevenNetCalculator("7net-nano-6.0")

    def peak(images):
        e = [i.get_potential_energy() for i in images]
        return float(max(e) - max(e[0], e[-1]))

    for r in done["results"]:
        if r["torn"] or not np.isfinite(r["positions"]).all():
            continue
        images = [Atoms(done["symbols"], x) for x in r["positions"]]
        for i in images:
            i.set_constraint(FixAtoms(list(held)))
            i.calc = calculator
        r["peak_eV"] = peak(images)
        if band_steps and r["numbering"] == "by path":
            images = with_stored_ends(images)
            band = NEB(images, k=1.0, allow_shared_calculator=True, method="improvedtangent")
            FIRE(band, logfile=None, maxstep=0.1).run(fmax=0.1, steps=band_steps)
            r["band_eV"] = peak(images)
            r["band_fmax"] = float(np.linalg.norm(band.get_forces().reshape(-1, 3),
                                                  axis=1).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", type=int, nargs="*")
    parser.add_argument("--energies", action="store_true")
    parser.add_argument("--band", type=int, default=0, metavar="STEPS")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    every = cases()
    for k in range(len(every)) if args.case is None else args.case:
        case = every[k]
        done = compared(case)
        if args.energies or args.band:
            with_energies(done, case.held, args.band)
        print(f"\n{case.name}: {case.question}")
        print(f"  {'numbering':12} {'images':9} sound  torn  metal contact stretch squeeze"
              "  path/A  peak/eV  band/eV")
        stem = re.sub(r"\W+", "_", case.name)
        for r in done["results"]:
            print(f"  {r['numbering']:12} {r['images']:9} {'yes' if r['sound'] else 'NO':5}"
                  f" {r['torn']:5} {r['through_metal']:6.2f} {r['contact']:7.2f}"
                  f" {r['stretch']:7.2f} {r['squeeze']:7.2f} {r['length']:7.2f} {r.get('peak_eV', np.nan):8.2f}"
                  f" {r.get('band_eV', np.nan):8.2f}")
            x = r.pop("positions")
            if np.isfinite(x).all():
                write(OUT / f"{stem}__{r['numbering']}__{r['images']}.xyz".replace(" ", "_"),
                      [Atoms(done["symbols"], y) for y in x])
                r["x"] = np.round(x, 2).tolist()
            for key, v in r.items():
                if isinstance(v, float) and not np.isfinite(v):
                    r[key] = None
        (OUT / f"{k}.json").write_text(json.dumps(done), encoding="utf-8")
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("?.json"))]
    page = (HERE / "review_template.html").read_text(encoding="utf-8")
    (OUT / "review.html").write_text(
        page.replace("/*DATA*/[]", json.dumps(parts, separators=(",", ":"))),
        encoding="utf-8")
    print(f"\n{OUT / 'review.html'}")


if __name__ == "__main__":
    main()
