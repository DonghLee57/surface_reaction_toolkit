"""Does a force-biased walk find more than molecular dynamics for the same evaluations?

    python examples/studies/tma_on_alumina/force_bias_walk.py                      # search, then barriers
    python examples/studies/tma_on_alumina/force_bias_walk.py --stage explore      # or one after the other
    python examples/studies/tma_on_alumina/force_bias_walk.py --stage verify
    python examples/studies/tma_on_alumina/force_bias_walk.py --start adduct --temperatures-K 700 --seeds 4

Al(CH3)3 lies on a hydroxylated cluster of alumina, its two aluminum atoms and the oxygen
between them held; with ``--start adduct`` it is already bound to the oxygen of a hydroxyl,
where the next step is its proton.  From there walk, each with as many evaluations of one potential:

* ``langevin``: molecular dynamics with a thermostat, 0.5 fs a step;
* ``tfmc_exponential``: tfMC, exponential distribution, displacements as the square root of
  the mass;
* ``tfmc_tent``: tfMC as ``fix tfmc`` of LAMMPS has it: two-branched, fourth root.

Each walk is relaxed every so many steps, and changes of bonds between two minima are kept.
The distinct ones are then given to a band with the fast potential and a saddle with the
accurate one.  A walk is a search: its steps are no time, and how often it found something is
no rate.

``runs/tfmc_poc/tma_al2o3_tfmc_report.json`` has it all, the structures lie beside it; what
started at the adduct is in ``from_adduct``, there and as a folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.clusters import METHYL, TWO_ALUMINA, ends_of, free_molecule, on_silica
from _common.steps import FAST, FINE, calculator, computed_step

from srxnkit.atoms import (
    ForceBiasSettings,
    collect_rearrangements,
    force_bias_walk,
    relax_to_minimum,
)
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.numerics.units import kT
from srxnkit.saddles import FollowingSettings

ROOT = Path(__file__).resolve().parents[3]
REPORT = "tma_al2o3_tfmc_report.json"
METHODS = ("langevin", "tfmc_exponential", "tfmc_tent")
SETTINGS = {"tfmc_exponential": dict(distribution="exponential", mass_exponent=0.5),
            "tfmc_tent": dict(distribution="tent", mass_exponent=0.25)}
#: of the walks; the ends of a band are relaxed again, further
RELAX = FollowingSettings(fmax=0.05, curvature_method="lanczos")
TIME_STEP_FS, FRICTION_PER_FS = 0.5, 0.02


def start_structure() -> Atoms:
    """Al(CH3)3 flat over a hydroxyl of (HO)2Al-O-Al(OH)2, too far away for a bond."""
    cluster = on_silica("H", TWO_ALUMINA)
    cluster.info = {}
    molecule = free_molecule(("Al", [METHYL] * 3))
    x = molecule.positions - molecule.positions[0]
    normal = np.linalg.svd(x[[i for i in range(13) if molecule.symbols[i] == "C"]])[2][2]
    v, c = np.cross(normal, [0, 0, 1.0]), normal[2]
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    molecule.positions = x @ (np.eye(3) + k + k @ k / (1.0 + c)).T + cluster.positions[0] \
        + [0, 0, 4.0]
    held = [i for i in range(len(cluster)) if cluster.symbols[i] == "Al"
            or (cluster.symbols[i] == "O" and sum(
                i in b and "Al" in (cluster.symbols[b[0]], cluster.symbols[b[1]])
                for b in molecule_bonds(cluster)) == 2)]
    out = cluster + molecule
    out.set_constraint(FixAtoms(held))
    return out


def dynamics(atoms: Atoms, calc, n_steps: int, temperature_K: float, seed: int):
    """``n_steps`` structures of molecular dynamics, each with its energy and forces."""
    atoms, rng = atoms.copy(), np.random.default_rng(seed)
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    run = Langevin(atoms, TIME_STEP_FS * units.fs, temperature_K=temperature_K,
                   friction=FRICTION_PER_FS / units.fs, fixcm=False, rng=rng)
    for _ in run.irun(n_steps - 1):
        frame = atoms.copy()
        frame.set_velocities(np.zeros((len(atoms), 3)))
        frame.calc = SinglePointCalculator(frame, energy=float(atoms.get_potential_energy()),
                                           forces=atoms.get_forces(apply_constraint=False))
        yield frame


def kind_of(candidate: dict) -> list:
    """What changed, in words of its bonds."""
    symbols = candidate["initial"].get_chemical_symbols()
    broken, formed = ([tuple(sorted((symbols[i], symbols[j]))) for i, j in candidate[k]]
                      for k in ("broken", "formed"))
    out = []
    if ("C", "H") in formed and ("H", "O") in broken:
        out.append("proton_to_methyl")
    if ("H", "O") in formed and ("H", "O") in broken:
        out.append("proton_between_oxygens")
    if ("Al", "O") in formed:
        out.append("Al-O_formed")
    if ("Al", "O") in broken:
        out.append("Al-O_broken")
    if ("Al", "C") in formed + broken and "proton_to_methyl" not in out:
        out.append("Al-C_changed")
    return out or ["other"]


def explore_one(task: dict) -> dict:
    """One walk; run in a process of its own."""
    began = time.perf_counter()
    handle = calculator(task["calculator"], 1)
    start, n, t = task["start"], task["steps"], task["temperature_K"]
    if task["method"] == "langevin":
        walk = dynamics(start, handle.calculator, n, t, task["seed"])
    else:
        walk = force_bias_walk(start, handle.calculator, n, ForceBiasSettings(
            temperature_K=t, max_displacement_A=task["max_displacement_A"],
            **SETTINGS[task["method"]]), seed=task["seed"])
    found = collect_rearrangements(walk, handle.calculator, check_every=task["check_every"],
                                   settings=RELAX)
    energy = np.array(found["energies_eV"])
    free = 3 * (len(start) - len(start.constraints[0].index))
    lowest, half = found["minima"][0]["energy_eV"], energy[n // 2:]
    summary = dict(
        {k: task[k] for k in ("method", "temperature_K", "seed", "steps")},
        walk_force_calls=found["walk_calls"], relaxation_force_calls=found["relaxation_calls"],
        mean_displacement_per_step_A=found["mean_step_A"],
        mean_energy_above_start_eV=float(half.mean() - lowest),
        harmonic_energy_at_temperature_eV=0.5 * free * kT(t),
        highest_energy_above_start_eV=float(energy.max() - lowest),
        energy_std_eV=float(half.std()),
        lowest_minimum_above_start_eV=min(m["energy_eV"] for m in found["minima"]) - lowest,
        unconverged_minima=sum(not m["converged"] for m in found["minima"]),
        candidates=len(found["candidates"]),
        first_candidate_step=found["candidates"][0]["step"] if found["candidates"] else None,
        kinds=dict(Counter(k for c in found["candidates"] for k in kind_of(c))),
        wall_time_s=round(time.perf_counter() - began, 1))
    return dict(summary=summary, candidates=[dict(c, kinds=kind_of(c), **{
        k: task[k] for k in ("method", "temperature_K", "seed")}) for c in found["candidates"]])


def distinct(candidates: list) -> list:
    """One of each change of bonds between like atoms, with the walks that found it."""
    groups: dict = {}
    for c in candidates:
        symbols = c["initial"].get_chemical_symbols()
        changed = [tuple(sorted("-".join(sorted((symbols[i], symbols[j]))) for i, j in c[k]))
                   for k in ("broken", "formed")]
        groups.setdefault((*changed, round(c["energy_change_eV"], 1)), []).append(c)
    out = []
    for (broken, formed, _), some in groups.items():
        out.append(dict(some[0], broken_kinds=list(broken), formed_kinds=list(formed),
                        times_found=len(some), found_by=dict(Counter(c["method"] for c in some))))
    # what is asked for first: protons, then the fewest bonds changed at once
    return sorted(out, key=lambda c: ("proton_to_methyl" not in c["kinds"],
                                      "proton_between_oxygens" not in c["kinds"],
                                      len(c["broken"]) + len(c["formed"]), c["step"]))


def explore(args, report: dict) -> None:
    """Every walk, several at a time, and the distinct candidates in a file."""
    handle = calculator(args.calculator, 1)
    raw = start_structure()
    if args.start == "adduct":
        raw = ends_of(raw, [], [(0, len(raw) - 13)], 12)[1]
    first = relax_to_minimum(raw, handle.calculator, settings=FollowingSettings(fmax=0.02),
                             verify=False)
    start = first["atoms"]
    metal = len(raw) - 13
    near = min(start.get_distance(metal, i) for i in range(metal) if start.symbols[i] == "O")
    report["start"] = dict(
        formula=start.get_chemical_formula(), atoms=len(start),
        held_atoms=[int(i) for i in start.constraints[0].index], converged=bool(first["converged"]),
        shortest_Al_O_of_the_molecule_A=float(near),
        molecule_bound=any((min(b) < metal <= max(b)) for b in molecule_bonds(start)))
    write(args.out / "start.extxyz", start, format="extxyz")
    print(f"start: {report['start']}", flush=True)
    tasks = [dict(method=m, temperature_K=t, seed=s, steps=args.steps, start=start,
                  check_every=args.check_every, calculator=args.calculator,
                  max_displacement_A=args.max_displacement_A)
             for t in args.temperatures_K for s in range(args.seeds) for m in METHODS]
    runs, candidates = [], []
    with ProcessPoolExecutor(args.processes, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(explore_one, t) for t in tasks]):
            made = done.result()
            runs.append(made["summary"])
            candidates += made["candidates"]
            print(json.dumps(made["summary"]), flush=True)
    order = {m: k for k, m in enumerate(METHODS)}
    report["walks"] = sorted(runs, key=lambda r: (r["temperature_K"], order[r["method"]],
                                                  r["seed"]))
    report["methods"] = {m: compared([r for r in runs if r["method"] == m]) for m in METHODS}
    report["settings"] = dict(
        steps=args.steps, check_every=args.check_every, seeds=args.seeds,
        temperatures_K=args.temperatures_K, max_displacement_A=args.max_displacement_A,
        time_step_fs=TIME_STEP_FS, friction_per_fs=FRICTION_PER_FS, tfmc=SETTINGS,
        relaxation_fmax_eV_A=RELAX.fmax)
    report["potentials"] = {"walks": handle.provenance}
    chosen = distinct(candidates)
    report["candidates"] = []
    for k, c in enumerate(chosen):
        file = f"candidate_{k}.extxyz"
        write(args.out / file, [c["initial"], c["final"]], format="extxyz")
        report["candidates"].append(dict(
            {n: c[n] for n in ("kinds", "broken_kinds", "formed_kinds", "energy_change_eV",
                               "same_graph", "times_found", "found_by")},
            index=k, xyz_path=file, broken=[list(map(int, b)) for b in c["broken"]],
            formed=[list(map(int, b)) for b in c["formed"]]))


def compared(runs: list) -> dict:
    """The walks of one method together."""
    kinds = Counter()
    for r in runs:
        kinds.update(r["kinds"])
    return dict(
        walks=len(runs), walk_force_calls=sum(r["walk_force_calls"] for r in runs),
        walks_with_a_rearrangement=sum(r["candidates"] > 0 for r in runs),
        walks_with_a_proton_to_methyl=sum("proton_to_methyl" in r["kinds"] for r in runs),
        walks_with_a_proton_between_oxygens=sum(
            "proton_between_oxygens" in r["kinds"] for r in runs),
        candidates=sum(r["candidates"] for r in runs), kinds=dict(kinds),
        mean_displacement_per_step_A=float(np.mean(
            [r["mean_displacement_per_step_A"] for r in runs])),
        energy_over_harmonic=float(np.mean(
            [r["mean_energy_above_start_eV"] / r["harmonic_energy_at_temperature_eV"]
             for r in runs])))


def verify_one(task: dict) -> dict:
    """One candidate, in a process of its own."""
    folder, k = Path(task["folder"]), task["index"]
    initial, final = read(folder / f"candidate_{k}.extxyz", ":")
    _, record, more = computed_step(initial, final, dict(
        step_id=f"tfmc_{k}", channel=task["channel"], mechanism_tag="tfmc_discovered",
        mechanism_detail=" and ".join(task["kinds"]),
        provenance="examples/studies/tma_on_alumina/force_bias_walk.py"),
        folder, fast=task["calculator"], fine=task["refine"], threads=task["threads"])
    return dict(record, index=k, **more)


def verify(args, report: dict) -> None:
    """The first candidates of the list, two at a time."""
    tasks = [dict(index=c["index"], kinds=c["kinds"], folder=str(args.out),
                  channel="a_exchange" if "proton_to_methyl" in c["kinds"] else "adsorption",
                  calculator=args.calculator, refine=args.refine_calculator, threads=3)
             for c in report["candidates"][:args.verify]]
    report["verified"] = []
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(verify_one, t) for t in tasks]):
            made = done.result()
            report["verified"].append(made)
            save(args, report)
            print(json.dumps({k: made[k] for k in (
                "step_id", "mechanism_detail", "Ea_fwd_eV", "Ea_rev_eV", "n_imag_ts",
                "converged", "wall_time_s")}), flush=True)
            print("   failed:", [c["id"] + ": " + c["summary"] for c in made["verdict"]["checks"]
                                 if not c["passed"]], flush=True)
    report["verified"].sort(key=lambda r: r["index"])


def save(args, report: dict) -> Path:
    """The report as it is now."""
    file = args.out / REPORT
    file.write_text(json.dumps(report, indent=1, allow_nan=False, default=float) + "\n",
                    encoding="utf-8")
    return file


def main(argv: list | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("all", "explore", "verify"), default="all")
    parser.add_argument("--start", choices=("physisorbed", "adduct"), default="physisorbed")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/tfmc_poc")
    parser.add_argument("--calculator", default=FAST)
    parser.add_argument("--refine-calculator", default=FINE)
    parser.add_argument("--steps", type=int, default=4000, help="evaluations of each walk")
    parser.add_argument("--check-every", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--temperatures-K", type=float, nargs="+", default=[550.0, 700.0])
    parser.add_argument("--max-displacement-A", type=float, default=0.1)
    parser.add_argument("--processes", type=int, default=4, help="walks at a time, a thread each")
    parser.add_argument("--verify", type=int, default=6, help="candidates given to a band")
    args = parser.parse_args(argv)
    whole = args.out / REPORT
    if args.start == "adduct":
        args.out = args.out / "from_adduct"
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / REPORT
    report = json.loads(file.read_text(encoding="utf-8")) if args.stage == "verify" else dict(
        system="Al(CH3)3 on hydroxylated alumina, a cluster of two aluminum atoms",
        what="a search for steps: its steps are no time, its counts no rates")
    if args.stage != "verify":
        explore(args, report)
        save(args, report)
    if args.stage != "explore":
        verify(args, report)
    save(args, report)
    parts = [whole, whole.parent / "from_adduct" / REPORT]
    if all(p.is_file() for p in parts):                    # one report of both starts
        both, second = (json.loads(p.read_text(encoding="utf-8")) for p in parts)
        whole.write_text(json.dumps(dict(both, from_adduct=second), indent=1) + "\n",
                         encoding="utf-8")
    print(whole.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
