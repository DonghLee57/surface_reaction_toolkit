# Examples and their output: record

Six examples in `examples/`, each checking its own results and writing the same
set of files (`examples/README.md`). Nothing was added to the library for them.

## What each one checks

| Example | Checked against | Result |
|---|---|---|
| 01 slabs, sites, coordination | top - bridge + hollow = 0; exact generalized coordination numbers; Tasker's types | 0 on four facets; 7.50, 6.67, 5.83, 5.50; types 1, 3, 2 for MgO(100), MgO(111), TiO2(110) |
| 02 adsorption, coverage | multiplicities and those left out add up to all arrangements | in all five cases counted; 594 ways for CO on Cu(111) 3x3 are 18 candidates |
| 03 bands and saddles (EMT) | the structure minimized with its mirror plane kept | hop 0.420, exchange 1.022, step hop 0.231 eV, within 3 meV; one imaginary mode each; descents reach both ends |
| 04 roles in a network | states without roles that leave the inhibitor and the metal alone | the same set; steps on the inhibitor 118 to 0 (TiCl4), 107 to 0 (Al(CH3)3); states 376 to 58, 459 to 74 |
| 05 connected path, matching | flooding a grid of the surface | lowest pass within 2 meV; barrier 0.631 eV, the first chain 0.907; 8 of 8 pairs told right |
| 06 compiled loops, processes | Python alone; one process | no difference on 1, 2 or 4 threads; 2 to 25 times as fast on one thread; 25 states in 10.0, 6.9 and 4.3 s on 1, 2 and 4 processes |

## Gates

Windows, 12 cores, Python 3.11, kernels built.

| Gate | Limit | Measured |
|---|---|---|
| `ruff check srxnkit tests examples` | 0 | 0 |
| layers, API contract, documentation, examples tests | pass | 157 passed |
| `pytest -q -n auto -m "not slow"` | 45 s | 36 s, 1390 passed |
| `pytest -q -n auto` | 180 s | 72 s, 1457 passed |
| each example with `--quick` | 5 s | 2.9 to 4.8 s |
| `networks/from_structures.py` | 650 lines | 650 |
| overlapping labels in the figures | 0 | 0 |

## Known limits

- The continuous integration installs no matplotlib and builds no kernels: there the
  tests that run the six examples are skipped, and ruff does not see `examples/`.
- `relax_candidates` does not take the candidates of `coverage_candidates`; example 02
  relaxes them with `relax_to_minimum` and merges them with `match_structures`.
- EMT splits CO on Cu(100) and takes H off ethylene: example 02 shows the
  algorithm, not the chemistry.
- The Ti(CH3)4 energies of example 03 are those of a potential made from its bonds.
