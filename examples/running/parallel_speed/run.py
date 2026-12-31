"""The compiled inner loops against Python, and many relaxations in several processes.

    python examples/running/parallel_speed/run.py [--out DIR] [--quick]

Times depend on the machine and are only reported; what is checked is that the numbers
are the same.  The loops are optional (``python -m srxnkit.numerics.build_kernels``);
without them the Python times alone are shown.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.geometry import embed_graph
from srxnkit.graphs.bonds import bond_pairs
from srxnkit.numerics import (
    accel,
    accel_available,
    accelerated,
    calculator_workers,
    effective_workers,
    minimum_image,
    neighbors_within,
    set_threads,
)
from srxnkit.numerics.parallel import parallel_map
from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import coordination_numbers, coverage_candidates, relax_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# soft modes, which O held by a few atoms has, are no error; in the workers too
logging.getLogger("srxnkit").setLevel(logging.ERROR)
# What draws and writes is imported where it is used: a worker process imports this
# file again, and need not load matplotlib.

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
THREADS = (1, 2, 4)
SURFACE_PBC = (True, True, False)
#: every state is relaxed until no atom free to move feels more than this, eV/A
FMAX = 0.05


# --- the compiled loops


def complex_over_a_slab(repeat: int) -> tuple:
    """A metal with twelve methyls over Pt(111), its atoms displaced at random:
    ``(atoms, bonds of the complex, its atoms)``."""
    slab = fcc111("Pt", (repeat, repeat, 3), vacuum=12.0)
    k = np.arange(12) + 0.5
    polar, turn = np.arccos(1 - k / 6), np.pi * (1 + 5**0.5) * k
    x, symbols, bonds = [np.zeros(3)], ["Zr"], []
    for u in np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar),
                       np.cos(polar)], axis=1):
        side = np.cross(u, [0.3, 0.5, 0.8])
        side /= np.linalg.norm(side)
        carbon = len(x)
        x += [3.4 * u, *(3.8 * u + 1.03 * (np.cos(a) * side + np.sin(a) * np.cross(u, side))
                         for a in 2 * np.pi * np.arange(3) / 3)]
        symbols += ["C", "H", "H", "H"]
        bonds += [(0, carbon), *((carbon, carbon + h) for h in (1, 2, 3))]
    n, top = len(slab), slab.positions[:, 2].max()
    middle = slab.positions[:, :2].mean(axis=0)
    slab += Atoms(symbols, np.array(x) + [*middle, top + 6.0])
    slab.positions[n:] += np.random.default_rng(0).normal(0, 0.15, (len(x), 3))
    return slab, [(i + n, j + n) for i, j in bonds], range(n, len(slab))


def workloads(quick: bool) -> tuple:
    """``({name: call that returns arrays}, {name: structure})``."""
    wide = 8 if quick else 16
    skewed = fcc111("Cu", (wide, wide, 4), vacuum=8.0)
    straight = fcc111("Cu", (wide, wide, 4), vacuum=8.0, orthogonal=True)
    joined, bonds, mobile = complex_over_a_slab(6 if quick else 10)
    moves = np.random.default_rng(0).uniform(-20, 20, (10_000 if quick else 100_000, 3))
    n, m = len(skewed), len(joined)

    def neighbors(atoms):
        return lambda: neighbors_within(atoms.positions, 6.0, cell=atoms.cell.array,
                                        pbc=SURFACE_PBC)

    def counted():
        found = coordination_numbers(skewed)
        return found.cn, found.gcn

    def embedded():
        return (embed_graph(joined.positions, joined.get_chemical_symbols(), bonds, mobile,
                            cell=joined.cell.array, pbc=SURFACE_PBC, known_bonds=[],
                            max_iterations=5 if quick else 40).positions,)
    calls = {
        f"neighbors_within\n{n} atoms, skewed cell": neighbors(skewed),
        f"neighbors_within\n{n} atoms, orthogonal": neighbors(straight),
        f"minimum_image\n{len(moves):,} vectors, skewed": lambda: (
            minimum_image(moves, skewed.cell.array, SURFACE_PBC),),
        f"bond_pairs\n{m} atoms": lambda: (np.array(bond_pairs(
            joined.positions, joined.get_chemical_symbols(), joined.cell.array, SURFACE_PBC)),),
        f"coordination_numbers\n{n} atoms": counted,
        f"embed_graph\n{m} atoms, {len(mobile)} move": embedded}
    done = joined.copy()
    done.positions = embedded()[0]
    return calls, {"slab_skewed": skewed, "slab_orthogonal": straight,
                   "complex_displaced": joined, "complex_embedded": done}


def shortest_time(call, seconds: float) -> tuple:
    """What ``call`` returns, and its best time in ``seconds`` of trying."""
    result, best, end = call(), np.inf, time.perf_counter() + seconds
    while best == np.inf or time.perf_counter() < end:
        began = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - began)
    return result, best


def farthest_apart(a, b) -> float:
    """The largest difference of two lists of arrays; infinite if their shapes differ."""
    pairs = [(np.asarray(p, float), np.asarray(q, float)) for p, q in zip(a, b)]
    if any(p.shape != q.shape for p, q in pairs):
        return np.inf
    return max(float(np.nanmax(np.abs(p - q), initial=0.0)) for p, q in pairs)


def compiled_against_python(bundle, calls: dict, quick: bool) -> list:
    rows, seconds = [], 0.01 if quick else 0.4
    there = accel_available()
    for name, call in calls.items():
        with accelerated(False):
            expected, python = shortest_time(call, seconds)
        row = dict(function=name.replace("\n", ", "), python_ms=1e3 * python)
        apart = []
        for n in THREADS if there else ():
            before = set_threads(n)
            try:
                got, taken = shortest_time(call, seconds)
            finally:
                set_threads(before)
            apart.append(farthest_apart(expected, got))
            row[f"cpp_{n}_threads_ms"] = 1e3 * taken
            row[f"speedup_{n}_threads"] = python / taken
        if there:
            row["largest_difference"] = max(apart)
            bundle.check(f"parity {name.splitlines()[0]}", max(apart) <= 1e-11,
                         f"{row['function']}: compiled and Python agree on any number of "
                         "threads", value=max(apart), expected="at most 1e-11")
        rows.append(row)
    return rows


# --- processes


def threads_of_a_worker(_) -> tuple:
    """What a worker may use: threads of the loops, of the numerical libraries, and the
    processes it would itself start for ``n_workers=4``."""
    from srxnkit.numerics.parallel import _workers
    return accel.threads(), os.environ.get("OMP_NUM_THREADS"), _workers(4)


def oxygen_on_copper(quick: bool):
    """The distinct ways to put O on the bridges and hollows of Cu(100), the lowest layer
    of the slab held: 3 O on 3x3 in three layers, or 2 on 2x2 in two."""
    n = 2 if quick else 3
    slab = fcc100("Cu", (n, n, n), vacuum=7.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag == n for atom in slab]))
    return coverage_candidates(slab, [("O", n)], kinds=("bridge", "hollow"))


def relaxed_in_processes(bundle, quick: bool) -> tuple:
    """``(a row for each number of processes, a row for each state)``."""
    found = oxygen_on_copper(quick)
    chosen = range(3 if quick else len(found.candidates))
    settings = FollowingSettings(fmax=FMAX, curvature_method="lanczos")
    rows, first = [], None
    for n in (1, 2) if quick else (1, 2, 4):
        with tempfile.TemporaryDirectory() as folder:
            began = time.perf_counter()
            got = relax_candidates(found, EMT(), folder, settings=settings, indices=chosen,
                                   n_workers=n)
            seconds = time.perf_counter() - began
        first = first or got
        apart = max(abs(a.energy_eV - b.energy_eV) for a, b in zip(first, got))
        minima = sum(g.is_minimum for g in got)
        rows.append(dict(n_workers=n, states=len(got), seconds=seconds,
                         speedup=(rows[0]["seconds"] if rows else seconds) / seconds,
                         converged=minima, distinct=sum(g.same_as is None for g in got),
                         largest_energy_difference_eV=apart))
        bundle.check(f"processes.converged {n}", minima == len(got) == len(chosen),
                     f"n_workers={n}: every state converged to a minimum", value=minima,
                     expected=str(len(chosen)))
        bundle.check(f"processes.same_result {n}", apart <= 1e-10
                     and [g.same_as for g in got] == [g.same_as for g in first],
                     f"n_workers={n} gives the energies of one process, and the same states "
                     "merged", value=apart, expected="at most 1e-10 eV")
    states = []
    for g in first:
        atoms = g.structure
        atoms.calc = EMT()                   # the forces once more, on their own
        fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        states.append(dict(state=g.index, start=g.start, end=g.end_state, same_as=g.same_as,
                           energy_eV=g.energy_eV, converged=g.converged,
                           minimum=g.is_minimum, force_calls=g.force_calls, fmax_eV_A=fmax))
        if g.same_as is None:
            bundle.structure(f"minimum_{g.index}", atoms, energy_eV=g.energy_eV)
    worst = max(s["fmax_eV_A"] for s in states)
    bundle.check("processes.forces", worst <= FMAX,
                 "forces calculated anew are below the limit in every state",
                 value=worst, expected=f"at most {FMAX} eV/A")
    return rows, states


def sites_of(slab: Atoms, n_adsorbates: int) -> int:
    """A small piece of work: how many arrangements of O a slab has."""
    return coverage_candidates(slab, [("O", n_adsorbates)]).n_arrangements


def small_work(bundle, quick: bool) -> tuple:
    """Work done before a process has started: ``(rows of times, a record)``.  With
    ``min_items`` four processes may be asked for, and none is started."""
    slab, items, enough = fcc100("Cu", (2, 2, 3), vacuum=7.0), [1] * 4 if quick else [1, 2, 1, 2], 100
    ways = {"one process": dict(n_workers=1),
            "four asked for, too little work": dict(n_workers=4, min_items=enough),
            "four started": dict(n_workers=4)}
    if quick:
        del ways["four started"]                  # a second to start them
    rows, results = [], []
    sites_of(slab, 1)                             # what is loaded on the first call
    for way, asked in ways.items():
        began = time.perf_counter()
        results.append(parallel_map(sites_of, items, slab, **asked))
        rows.append(dict(way=way, items=len(items), seconds=time.perf_counter() - began,
                         processes=effective_workers(asked["n_workers"], len(items),
                                                     asked.get("min_items", 2))))
    bundle.check("guard.small_work", rows[1]["processes"] == 1
                 and all(r == results[0] for r in results),
                 "too little work stays in one process, with the same result",
                 value=rows[1]["processes"], expected="1")
    cores = os.cpu_count() or 1
    most = effective_workers(1000, 1000)
    bundle.check("guard.processors", most <= cores,
                 "no more processes than processors", value=most, expected=f"at most {cores}")
    # not on one, but it says so, and that is what is looked at
    calculator = EMT()
    calculator.device = "cuda:0"
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        left = calculator_workers(calculator, 4)
    bundle.check("guard.graphics_card", left == 1 and len(told) == 1,
                 "a calculator on a graphics card stays in one process, and a warning says so",
                 value=left, expected="1")
    return rows, dict(most_processes=most, on_a_graphics_card=left,
                      warning=str(told[0].message) if told else None)


def limits_of_a_worker(bundle) -> dict:
    """Processes that each used several threads would ask for more cores than there are."""
    before = set_threads(4)
    try:
        seen = parallel_map(threads_of_a_worker, range(2), n_workers=2)
    finally:
        set_threads(before)
    bundle.check("processes.one_thread_each", all(s == (1, "1", 1) for s in seen),
                 "a worker calculates on one thread and starts no process of its own, "
                 "though the program that started it allows four threads",
                 value=max(s[0] for s in seen), expected="1")
    return dict(zip(("loop_threads", "OMP_NUM_THREADS", "nested_n_workers"), seen[0]))


# --- figures


def draw_speedup(bundle, rows: list) -> None:
    from _common.plotting import MUTED, SERIES, bar_values, panels
    names = [r["function"].replace(", ", "\n", 1) for r in rows]
    places = -np.arange(len(rows))
    if "largest_difference" not in rows[0]:
        fig, ax = panels(1, 1, (7.2, 4.2))
        bars = ax.barh(places, [r["python_ms"] for r in rows], height=0.5, color=SERIES[0])
        bar_values(ax, bars, [f"{r['python_ms']:.3g}" for r in rows], horizontal=True)
        ax.set_yticks(places, names)
        ax.margins(x=0.15)
        ax.set(xlabel="time (ms)", title="Python; the compiled loops are not used")
        bundle.figure("fig1_cpp_speedup", fig, "Times of the Python functions.")
        return
    fig, (left, right) = panels(1, 2, (7.2, 4.8), sharey=True, width_ratios=(1.7, 1))
    for k, n in enumerate(THREADS):
        values = [r[f"speedup_{n}_threads"] for r in rows]
        bars = left.barh(places - 0.27 * (k - 1), values, height=0.24, color=SERIES[k],
                         label=f"{n} thread{'s' if n > 1 else ''}")
        bar_values(left, bars, [f"{v:.1f}" for v in values], horizontal=True)
    left.axvline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    left.set_yticks(places, names)
    left.margins(x=0.12)
    left.set(xlabel="times as fast as Python", title="C++ against Python")
    floor = 1e-18
    apart = [r["largest_difference"] for r in rows]
    right.scatter([max(a, floor) for a in apart], places, s=48, color=SERIES[0], zorder=3)
    for a, place in zip(apart, places):
        right.annotate("identical" if a == 0 else f"{a:.0e}", (max(a, floor), place),
                       xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
    right.axvline(1e-11, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    right.annotate("limit", (1e-11, 0.62), xytext=(3, 0), textcoords="offset points",
                   va="center", fontsize=8)
    right.set(xscale="log", xlim=(2e-19, 1e-8), ylim=(places[-1] - 0.6, 0.9),
              xticks=[1e-18, 1e-15, 1e-12, 1e-9],
              xlabel="largest difference\n(Å, or a count)", title="Are they the same?")
    right.set_xticklabels(["0", "10⁻¹⁵", "10⁻¹²", "10⁻⁹"])
    right.minorticks_off()
    right.tick_params(axis="y", length=0)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    bundle.figure("fig1_cpp_speedup", fig,
                  "Left: how much faster the compiled loops are than Python, on one, two and "
                  "four threads. Right: the largest difference of any number between the two.")


def draw_scaling(bundle, rows: list, small: list) -> None:
    from _common.plotting import MUTED, PALE, SERIES, bar_values, panels
    fig, (left, right, guard) = panels(1, 3, (7.2, 3.0), width_ratios=(1, 1, 1.05))
    n = [r["n_workers"] for r in rows]
    places = np.arange(len(rows))
    bars = left.bar(places, [r["seconds"] for r in rows], width=0.5, color=SERIES[0])
    bar_values(left, bars, [f"{r['seconds']:.1f}" for r in rows])
    left.margins(y=0.12)
    left.set_xticks(places, n)
    left.set(xlabel="processes (n_workers)", ylabel="wall time (s)",
             title=f"Relaxing {rows[0]['states']} states")
    right.plot(n, n, color=MUTED, lw=1.0, ls=(0, (4, 3)), label="ideal")
    right.plot(n, [r["speedup"] for r in rows], color=SERIES[0], marker="o", label="measured")
    for r in rows[1:]:
        right.annotate(f"{r['speedup']:.1f}", (r["n_workers"], r["speedup"]), xytext=(0, -13),
                       textcoords="offset points", ha="center", fontsize=8)
    right.set(xlabel="processes (n_workers)", ylabel="times as fast as one", xticks=n,
              ylim=(0, max(n) * 1.1), xlim=(0.8, max(n) + 0.3), title="Speedup")
    right.legend(loc="upper left")
    named = {"one process": "one\nasked for", "four started": "four\nstarted",
             "four asked for, too little work": "four asked,\nnone started"}
    bars = guard.bar(range(len(small)), [r["seconds"] for r in small], width=0.55,
                     color=[SERIES[0] if r["processes"] == 1 else PALE for r in small])
    bar_values(guard, bars, [f"{r['seconds']:.2f}" for r in small])
    guard.margins(y=0.12)
    guard.set_xticks(range(len(small)), [named[r["way"]] for r in small], fontsize=7)
    guard.set(ylabel="wall time (s)", title=f"{small[0]['items']} small items")
    bundle.figure("fig2_parallel_scaling", fig,
                  "Left and middle: the same states relaxed to their minima in one process and "
                  "in several. Right: work that is done before four processes have started; "
                  "with `min_items` none is, though four are asked for.")


def main(argv: list | None = None) -> int:
    from _common.bundle import Bundle, arguments, markdown_table
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    bundle = Bundle(NAME, "Compiled loops and several processes", args)
    there = accel_available()
    calls, structures = workloads(args.quick)
    for name, atoms in structures.items():
        bundle.structure(name, atoms)
    speed = compiled_against_python(bundle, calls, args.quick)
    worker = None if args.quick else limits_of_a_worker(bundle)
    scaling, states = relaxed_in_processes(bundle, args.quick)
    draw_speedup(bundle, speed)
    small, guards = small_work(bundle, args.quick)
    draw_scaling(bundle, scaling, small)
    bundle.say("Compiled loops", markdown_table(speed), "" if there else (
        "The compiled loops are not built or are turned off (`SRXNKIT_NO_ACCEL`): Python "
        "alone was timed and nothing compared."))
    bundle.say("Processes", markdown_table(scaling),
               f"`relax_candidates` relaxes each state with EMT until no force is above {FMAX} eV/A; the "
               f"largest left is {max(s['fmax_eV_A'] for s in states):.3f} eV/A.",
               f"A worker uses {worker['loop_threads']} thread: with 4 workers 4 cores are "
               "busy, not 16." if worker else "")
    bundle.say("When no process is started", markdown_table(small),
               f"Of 1000 processes asked for, {guards['most_processes']} would be started: one "
               "for each processor.",
               f"Four asked for with a calculator that is on a graphics card: "
               f"{guards['on_a_graphics_card']}, and the warning \"{guards['warning']}\".")
    return bundle.close(dict(
        compiled_loops=there, cores=os.cpu_count(), functions=speed, processes=scaling,
        states=states, small_work=small, guards=guards, worker=worker), speed)


if __name__ == "__main__":
    raise SystemExit(main())
