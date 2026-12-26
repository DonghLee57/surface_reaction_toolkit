# Several species, rates and deposition cycles: state of the work

2026-12-26, on top of `eb3cc8a`.

## What is there

| Part | Where |
|---|---|
| Species that compete, molecules on two sites | `srxnkit/surfaces/gcmc.py`, `gcmc_moves.py` |
| Filling by rates | `srxnkit/surfaces/kmc.py` |
| Cycles of pulses, selectivity | `srxnkit/surfaces/deposition.py` |
| Ligands as sites, several atoms leaving | `functional_groups.find_ligands`, `steric_fit.py` |
| Tests | `tests/surfaces/test_gcmc_multi.py`, `test_kmc.py`, `test_deposition.py` |
| Example with two figures | `examples/08_deposition_cycles/`; its molecules in `examples/_common/molecules.py` |

A run of one species takes the same steps as before, to the last random number (six runs
compared by the hash of their history and positions).

## Against exact answers

| Case | Held to |
|---|---|
| two species on independent sites | their exact isotherm, 0.03 |
| one site and two on a 2 x 2 periodic lattice, bridged by one atom or two | the sum over all states, 0.03 |
| the same with molecules in each other's way, and an atom in the way of the bridge | the sum over states and turns, 0.03 |
| irreversible filling, two channels, coming and going | exponentials and the ratio of the rates, 3.5 standard errors (0.04 and 0.1 for the last) |

## Where it departs from the task

- **No step turns a molecule on one site into one on two.** The task left this open; the
  two come and go as competing species, which gives the same averages.
- **`PulseSpec` has `rate_fn` and `removal_rate_fn`**: a pulse by rates needs them.
- **`site_finder` for ligands** is a pair such as `"Al-C"`; the whole ligand leaves.
- **`run_off_lattice_kmc`** calls its optional way out `removal_rate_fn`. It takes no
  calculator: energies go into the rates.
- **`selectivity`** gives the delay as `delay_cycles`, how many cycles earlier the growth
  surface had as much.
- **Height and roughness** are of the topmost atoms, without impurities and inhibitors.

## Checks

| Gate | Result |
|---|---|
| 1. `ruff check srxnkit tests examples` | clean |
| 2. the named tests | pass, no warnings |
| 3. `pytest -n auto -m "not slow"`, 45 s | 1464 passed in 41.7 s |
| 4. `pytest -n auto`, 180 s | 1531 passed in 83 s |
| 5. lines, docstrings, types, names | at most 650 and 120 lines; none missing; none found |

- Without kernels and rdkit, as in the continuous integration, the new tests pass.
- Every name that the dependent code imports is still there: 157 names of 41 modules. Its
  own tests were not run.
- `--quick` of the example takes 2.4 s, the whole 14 s.

## What the example shows, and what not

- After a short dose of the inhibitor 0.65, 0.63 and 0.63 as much aluminum is there after one,
  two and three cycles as on the bare surface: a selectivity of 0.21 to 0.23 that hardly
  changes. After a full dose nothing grew at all.
- Nothing moves once it is bound: thickness and composition are of stacked fragments. No
  run with a machine-learned potential or an anneal was made; the hook for one is tested
  with a function that moves an atom.
