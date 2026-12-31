"""Al(CH3)3 and water on hydroxylated alumina, computed and handed to a kinetics code.

    python examples/studies/tma_on_alumina/handoff.py                       # every step, then the file
    python examples/studies/tma_on_alumina/handoff.py --step TMA_OH_methane

Four steps on clusters with one reacting group: each molecule binds, then methane leaves.
The bands are of the fast potential, the saddles and the modes of the accurate one.  What did
not converge stands in the file as not converged, with its reason; a step computed before is
taken from the folder of the output.

``runs/msdep_handoff/tma_al2o3_handoff.json``; its structures are in ``tma_al2o3/`` beside it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.clusters import METHYL, free_molecule
from _common.steps import (
    FAST,
    FINE,
    calculator,
    computed_step,
    level_of_theory,
    without_false_saddle,
)

from srxnkit.atoms import relax_to_minimum
from srxnkit.export import write_handoff
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.saddles import FollowingSettings

ROOT = Path(__file__).resolve().parents[3]
#: channel, tag, what goes in, what stays, gas, bond that a spectrum of the product shows
STEPS = {
    "TMA_OH_adduct": ("adsorption", "other", ["Al(CH3)3", "OH*"], ["Al(CH3)3-OH*"], [], "Al-CH3"),
    "TMA_OH_methane": ("a_exchange", "protonolysis", ["Al(CH3)3-OH*"], ["Al(CH3)2*"], ["CH4"],
                       "Al-CH3"),
    "H2O_AlMe_adduct": ("adsorption", "other", ["H2O", "Al(CH3)2*"], ["H2O-Al(CH3)2*"], [],
                        "Al-CH3"),
    "H2O_AlMe_methane": ("b_clean", "protonolysis", ["H2O-Al(CH3)2*"], ["Al(CH3)(OH)*"],
                         ["CH4"], "Al-OH"),
}


def ends() -> dict:
    """The two ends of each step, from bonds alone, as the literature example builds them."""
    file = Path(__file__).resolve().parents[2] / "literature/deposition_barriers/run.py"
    spec = importlib.util.spec_from_file_location("clusters_of_the_literature", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {**module.on_cluster("TMA", 12), **module.on_cluster("H2O", 12)}


def compute(task: dict) -> tuple:
    """One step, in a process of its own; its request stays in the folder."""
    folder, name = Path(task["folder"]), task["name"]
    initial, final = read(folder / f"{name}_ends.extxyz", ":")
    channel, tag, before, after, gas, bond = STEPS[name]
    left = {"C": 0, "H": 0}
    for species in after:                                   # the carbon that stays, and its H
        for group, n in (("(CH3)3", 3), ("(CH3)2", 2), ("(CH3)", 1)):
            if group in species:
                left = {"C": n, "H": 3 * n}
                break
    request, record, more = computed_step(initial, final, dict(
        step_id=name, channel=channel, mechanism_tag=tag,
        mechanism_detail="binding of a lone pair to aluminum" if tag == "other" else tag,
        reactant_species=before, product_species=after, gas_byproducts=gas,
        surface_bond_state=bond, impurity_atoms=left,
        provenance="examples/studies/tma_on_alumina/handoff.py"),
        folder, fast=task["fast"], fine=task["fine"], threads=task["threads"])
    (folder / f"{name}_request.json").write_text(
        json.dumps(request, indent=1, allow_nan=False, default=float), encoding="utf-8")
    return name, record, more


def species_files(folder: Path, fine: str) -> list:
    """Al(CH3)3 relaxed alone, and Al(CH3)2 as the saddle of the first loss leaves it."""
    made = relax_to_minimum(free_molecule(("Al", [METHYL] * 3)), calculator(fine, 3).calculator,
                            settings=FollowingSettings(fmax=0.02))
    write(folder / "species_AlMe3.extxyz", made["atoms"], format="extxyz")
    out = [dict(name="Al(CH3)3", xyz=f"{folder.name}/species_AlMe3.extxyz", binding=0)]
    product = folder / "TMA_OH_methane_product.extxyz"
    if product.is_file():
        atoms = read(product)
        bonds = molecule_bonds(atoms)
        near = {i: [j for b in bonds if i in b for j in b if j != i] for i in range(len(atoms))}
        metal = next((i for i in range(len(atoms)) if atoms.symbols[i] == "Al"
                      and sum(atoms.symbols[j] == "C" for j in near[i]) == 2), None)
        if metal is None:                                   # the product is not the one meant
            return out
        carbons = [j for j in near[metal] if atoms.symbols[j] == "C"]
        kept = [metal, *carbons, *(h for c in carbons for h in near[c] if h != metal)]
        out.append(dict(name="Al(CH3)2*", xyz=f"{folder.name}/{product.name}", atoms=kept,
                        binding=0))
    return out


def main(argv: list | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/msdep_handoff")
    parser.add_argument("--step", choices=(*STEPS, "all", "none"), default="all",
                        help="what to compute; none only writes the file again")
    parser.add_argument("--calculator", default=FAST)
    parser.add_argument("--refine-calculator", default=FINE)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2, help="of each process")
    args = parser.parse_args(argv)
    folder = args.out / "tma_al2o3"
    folder.mkdir(parents=True, exist_ok=True)
    chosen = [n for n in STEPS if args.step in (n, "all")]
    tasks = []
    if chosen:
        built = ends()
        for name in chosen:
            write(folder / f"{name}_ends.extxyz", list(built[name][:2]), format="extxyz")
            tasks.append(dict(name=name, folder=str(folder), fast=args.calculator,
                              fine=args.refine_calculator, threads=args.threads))
        with ProcessPoolExecutor(args.processes, mp_context=get_context("spawn")) as pool:
            for done in as_completed([pool.submit(compute, t) for t in tasks]):
                name, record, more = done.result()
                print(name, record["Ea_fwd_eV"], record["Ea_rev_eV"], record["n_imag_ts"],
                      record["converged"], more["wall_time_s"], [
                          c["summary"] for c in record["verdict"]["checks"] if not c["passed"]],
                      flush=True)
    steps = []
    for name in STEPS:
        file = folder / f"{name}_request.json"
        if file.is_file():
            step = without_false_saddle(json.loads(file.read_text(encoding="utf-8")), folder)
            for key in ("reactant_xyz", "ts_xyz_path"):
                if step.get(key):
                    step[key] = f"{folder.name}/{Path(step[key]).name}"
            steps.append(step)
    request = dict(
        system="tma_al2o3", precursor="Al(CH3)3", reactant="H2O",
        surface_model="cluster: (HO)2Al-OH and (HO)2Al-O-Al(CH3)2, the (HO)2Al held",
        level_of_theory=level_of_theory(args.refine_calculator),
        provenance="examples/studies/tma_on_alumina/handoff.py", steps=steps,
        species=species_files(folder, args.refine_calculator))
    asked = args.out / "tma_al2o3_request.json"
    asked.write_text(json.dumps(request, indent=1, allow_nan=False), encoding="utf-8")
    out = args.out / "tma_al2o3_handoff.json"
    made = write_handoff(asked, out)
    print(f"{out.resolve()}: {sum(s['converged'] for s in made['reactions'])} of "
          f"{len(made['reactions'])} steps converged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
