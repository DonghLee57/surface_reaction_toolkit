# Inhibitor coverage by grand canonical Monte Carlo: state of the work

2026-12-26, on top of `6ae1f70`.

## What is there

| Part | Where |
|---|---|
| Monte Carlo on reactive groups | `srxnkit/surfaces/gcmc.py` (613 lines) |
| What a precursor still reaches | `srxnkit/surfaces/blocking.py` (136) |
| Whether a rigid molecule fits on a site | `srxnkit/surfaces/steric_fit.py` (249) |
| Sides of a slab that carries roles | `srxnkit/surfaces/functional_groups.py` |
| Faster start of the neighbor search | `srxnkit/numerics/neighbors.py` |
| Tests | `tests/surfaces/test_gcmc.py`, `silylated.py`; `tests/test_examples.py` |
| Example with two figures | `examples/07_asd_off_lattice_gcmc/` |

## Where it departs from the task

- **The acceptance has one more factor.** `W`, the fraction of the orientations tried that
  fit, multiplies an insertion and divides a removal. Two sites that hinder each other
  have an exact mean coverage of 0.637; with `W` the run gives 0.641, without it 0.733.
- **The whole molecule must fit for a removal too**, as in the paper. Without that the
  same test, with a parent molecule, gives 0.54.
- **Added**: `intact_binding`, `intact_axis`, `bond_length_A`, `intact_distance_A`,
  `max_tilt_deg`, `relax_fmax`, `record_every`, `open_sites`, `mean_fraction`, the count
  `delete_blocked` and the reasons `steric_intact` for a removal and `steric_group`.
- The constant is `numerics.units.KB_EV_PER_K`; the task called it `KB_EV_K`.

## Checks

On a machine with 12 threads, 4 of them held by other calculations throughout.

| Gate | Result |
|---|---|
| 1. `ruff check srxnkit tests examples` | clean |
| 2. layers, API, GCMC and example tests | 173 passed in 25 s, no warnings |
| 3. `pytest -n auto -m "not slow"`, 45 s | 1436 passed, no warnings; **54.8 s, not met** |
| 4. `pytest -n auto`, 180 s | 1503 passed in 97 s |
| 5. lines, docstrings, types, names | at most 650 and 120 lines; none missing; none found |

- Gate 3 took 46 to 52 s before this work on the same busy machine. The new tests take
  16 s in one process, the new example 5 s.
- Without kernels and without rdkit, as in the continuous integration: the new tests pass.
- `--quick` of the example takes 4.8 to 4.9 s, the whole example 45 to 50 s.

## What the example shows, and what not

- Far above the reaction energy DMATMS holds 0.39 of the silanols (standard deviation of
  five runs 0.05), HMDS 0.33 (0.02). Below, where molecules also leave, they do not differ.
- What they keep TiCl4 from does not differ within the scatter: 0.88 (0.08), 0.85 (0.05).
- There the layer stops because nothing fits: no average over arrangements, and
  `gcmc.reversible` says so.
- Rigid molecules, one energy for all sites and a made-up surface. No run with a
  machine-learned potential was made, and the paper's coverages are not reproduced.
