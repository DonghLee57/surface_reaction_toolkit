# Compiled loops and several processes

The optional C++ loops against Python, 36 states relaxed to their minima in one,
two and four processes, and when no process is started although some are asked for.
Times depend on the machine and are only reported; what is checked is that the
numbers are the same.

## How it works

1. **Same arithmetic.** The compiled loops add and multiply in the order the
   Python does, so results do not depend on which ran or on how many threads:
   $$\max |a_\mathrm{C++} - a_\mathrm{Python}| \le 10^{-11}$$
   for one, two and four threads.
2. **Threads.** Neighbor lists and periodic images are shared out among OpenMP
   threads. `bond_pairs`, `coordination_numbers` and `embed_graph` spend their time
   elsewhere as well, and gain little from more than one.
3. **Processes.** `relax_candidates` with `n_workers` shares out whole states: the
   36 distinct ways to put three O on the bridges and hollows of Cu(100) 3x3,
   each relaxed with EMT. With $p$ processes, a time $T_1$ in one and $T_0$ to start
   them, the time is at least $T_0 + T_1 / p$.
4. **Converged.** Every state is relaxed until no atom free to move feels more
   than 0.05 eV/A. The forces are then calculated anew, and the energies of any
   number of processes may differ by $10^{-10}$ eV at most.
5. **Too little work.** $T_0$ is a second or more. Four small searches are done in
   a tenth of that, so with `min_items` they stay in the program although four
   processes are asked for. The library's own functions know what their items
   cost and do the same.
6. **Not too many.** There are never more processes than items or processors. A
   worker calculates on one thread and starts no process of its own, whatever the
   program that started it allows. So $p$ workers keep $p$ cores busy.
7. **Not every calculator.** One on a graphics card stays in one process, and a
   warning says why: each process would load the model once more. The example gives
   EMT a `device` that says so, no more.

## Functions

| Step | Function | Switch |
|---|---|---|
| 1 | `srxnkit.numerics.accel_available`, `srxnkit.numerics.accelerated` | `SRXNKIT_NO_ACCEL=1` |
| 2 | `srxnkit.numerics.set_threads` | `OMP_NUM_THREADS` |
| 1, 2 | `srxnkit.numerics.neighbors_within`, `srxnkit.numerics.minimum_image`, `srxnkit.graphs.bonds.bond_pairs`, `srxnkit.surfaces.coordination_numbers`, `srxnkit.geometry.embed_graph` | |
| 3 | `srxnkit.surfaces.coverage_candidates` | `kinds` |
| 3, 4 | `srxnkit.surfaces.relax_candidates` | `n_workers`, `srxnkit.saddles.FollowingSettings` |
| 5 | `srxnkit.numerics.parallel_map` | `n_workers`, `min_items` |
| 6 | `srxnkit.numerics.effective_workers` | `min_items` |
| 7 | `srxnkit.numerics.calculator_workers`, `srxnkit.numerics.calculator_parallel_safe` | |

The loops are built with `python -m srxnkit.numerics.build_kernels` (a C++17
compiler and the `accel` extra). Without them the example times Python alone and
compares nothing.

A program that asks for more than one process keeps what it does under
`if __name__ == "__main__":`, as `run.py` does.

## Run

    python examples/06_acceleration_and_parallelism/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/06_acceleration_and_parallelism/output`),
`--quick` uses smaller systems and at most two processes, which are then slower than one. It takes about 45 s, or 5 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/`: the slabs, the complex before and after `embed_graph`, and the
  distinct minima.
* `data/results.json`, `states`: energy, force calls and the largest force left of
  every state; `small_work` and `guards`: when no process was started.
* `fig1_cpp_speedup`: how many times as fast as Python, and the largest difference.
* `fig2_parallel_scaling`: wall time and speedup against the number of processes, and
  the time of a little work with and without starting them.
