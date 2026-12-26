"""The compiled inner loops against Python, and many relaxations in several processes.

    python examples/06_acceleration_and_parallelism/run.py [--out DIR] [--quick]

Times depend on the machine and are only reported; what is checked is that the numbers
are the same.  The loops are optional (``python -m srxnkit.numerics.build_kernels``);
without them the Python times alone are shown.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import relax_to_minimum
from srxnkit.geometry import embed_graph
from srxnkit.graphs.bonds import bond_pairs
from srxnkit.numerics import (
    accel,
    accel_available,
    accelerated,
    minimum_image,
    neighbors_within,
    set_threads,
)
from srxnkit.numerics.parallel import parallel_map
from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import coordination_numbers, coverage_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# What draws and writes is imported where it is used: a worker process imports this
# file again, and need not load matplotlib.

NAME = Path(__file__).resolve().parent.name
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


def oxygen_on_copper(quick: bool) -> list:
    """Every distinct way to put O on the bridges and hollows of Cu(100), the lowest layer
    of the slab held: 3 O on 3x3, or three ways of 2 on 2x2."""
    n = 2 if quick else 3
    slab = fcc100("Cu", (n, n, 3), vacuum=7.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag == 3 for atom in slab]))
    found = coverage_candidates(slab, [("O", n)], kinds=("bridge", "hollow"))
    return [c.structure for c in found.candidates[:3 if quick else None]]


def relaxed(settings: FollowingSettings, atoms: Atoms) -> tuple:
    """One state relaxed to its minimum, in whichever process: ``(energy, whether it
    converged, force calls, structure)``."""
    done = relax_to_minimum(atoms, EMT(), settings=settings, verify=False)
    return done["energy_eV"], done["converged"], done["force_calls"], done["atoms"]


def relaxed_in_processes(bundle, quick: bool) -> tuple:
    """``(a row for each number of processes, a row for each state)``."""
    starts = oxygen_on_copper(quick)
    settings = FollowingSettings(fmax=FMAX, curvature_method="lanczos")
    rows, first = [], None
    for n in (1, 2) if quick else (1, 2, 4):
        began = time.perf_counter()
        got = parallel_map(relaxed, starts, settings, n_workers=n)
        rows.append(dict(n_workers=n, states=len(starts), seconds=time.perf_counter() - began))
        rows[-1]["speedup"] = rows[0]["seconds"] / rows[-1]["seconds"]
        first = first or got
        apart = max(abs(a[0] - b[0]) for a, b in zip(first, got))
        rows[-1].update(converged=sum(g[1] for g in got), largest_energy_difference_eV=apart)
        bundle.check(f"processes.converged {n}", all(g[1] for g in got),
                     f"n_workers={n}: every state converged", value=rows[-1]["converged"],
                     expected=str(len(starts)))
        bundle.check(f"processes.same_result {n}", apart <= 1e-10,
                     f"n_workers={n} gives the energies of one process",
                     value=apart, expected="at most 1e-10 eV")
    states = []
    for k, (energy, converged, calls, atoms) in enumerate(first):
        atoms.calc = EMT()                   # the forces once more, on their own
        fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        states.append(dict(state=k, energy_eV=energy, converged=converged, force_calls=calls,
                           fmax_eV_A=fmax))
        if k < 4:
            bundle.structure(f"relaxed_state_{k}", atoms, energy_eV=energy)
    worst = max(s["fmax_eV_A"] for s in states)
    bundle.check("processes.forces", worst <= FMAX,
                 "forces calculated anew are below the limit in every state",
                 value=worst, expected=f"at most {FMAX} eV/A")
    return rows, states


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


def draw_scaling(bundle, rows: list) -> None:
    from _common.plotting import MUTED, SERIES, bar_values, panels
    fig, (left, right) = panels(1, 2, (7.2, 2.9))
    n = [r["n_workers"] for r in rows]
    places = np.arange(len(rows))
    bars = left.bar(places, [r["seconds"] for r in rows], width=0.5, color=SERIES[0])
    bar_values(left, bars, [f"{r['seconds']:.1f}" for r in rows])
    left.margins(y=0.12)
    left.set_xticks(places, n)
    left.set(xlabel="processes (n_workers)", ylabel="wall time (s)",
             title=f"Relaxing {rows[0]['states']} states")
    right.plot(n, n, color=MUTED, lw=1.0, ls=(0, (4, 3)), label="as many times as processes")
    right.plot(n, [r["speedup"] for r in rows], color=SERIES[0], marker="o", label="measured")
    for r in rows[1:]:
        right.annotate(f"{r['speedup']:.1f}", (r["n_workers"], r["speedup"]), xytext=(0, -13),
                       textcoords="offset points", ha="center", fontsize=8)
    right.set(xlabel="processes (n_workers)", ylabel="times as fast as one", xticks=n,
              ylim=(0, max(n) * 1.1), xlim=(0.8, max(n) + 0.3), title="Speedup")
    right.legend(loc="upper left")
    bundle.figure("fig2_parallel_scaling", fig,
                  "The same states relaxed to their minima in one process and in several. "
                  "Starting the processes takes a second or two.")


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
    draw_scaling(bundle, scaling)
    bundle.say("Compiled loops", markdown_table(speed), "" if there else (
        "The compiled loops are not built or are turned off (`SRXNKIT_NO_ACCEL`): Python "
        "alone was timed and nothing compared."))
    bundle.say("Processes", markdown_table(scaling),
               f"Each state is relaxed with EMT until no force is above {FMAX} eV/A; the "
               f"largest left is {max(s['fmax_eV_A'] for s in states):.3f} eV/A.",
               f"A worker uses {worker['loop_threads']} thread: with 4 workers 4 cores are "
               "busy, not 16." if worker else "")
    return bundle.close(dict(
        compiled_loops=there, cores=os.cpu_count(), functions=speed, processes=scaling,
        states=states, worker=worker), speed)


if __name__ == "__main__":
    raise SystemExit(main())
