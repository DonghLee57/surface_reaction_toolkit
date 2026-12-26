# Examples and their output: record

Six examples in `examples/`, each checking its own results and writing the same
set of files (`examples/README.md`). No code of the library is for them alone.

## What each one checks

| Example | Checked against | Result |
|---|---|---|
| 01 slabs, sites, coordination | top - bridge + hollow = 0; exact generalized coordination numbers; Tasker's types | 0 on four facets; 7.50, 6.67, 5.83, 5.50; types 1, 3, 2 for MgO(100), MgO(111), TiO2(110) |
| 02 adsorption, coverage | multiplicities and those left out add up to all arrangements | in all five cases counted; 594 ways for CO on Cu(111) 3x3 are 18 candidates; 19 starts end in 6 minima |
| 03 bands and saddles (EMT) | the structure minimized with its mirror plane kept | hop 0.420, exchange 1.022, step hop 0.231 eV, within 3 meV; one imaginary mode each; descents reach both ends |
| 04 roles in a network | states without roles that leave the inhibitor and the metal alone | the same set; steps on the inhibitor 118 to 0 (TiCl4), 107 to 0 (Al(CH3)3); states 376 to 58, 459 to 74 |
| 05 connected path, matching | flooding a grid of the surface | lowest pass within 2 meV; barrier 0.631 eV, the first chain 0.907; 8 of 8 pairs told right |
| 06 compiled loops, processes | Python alone; one process | no difference on 1, 2 or 4 threads; 2 to 25 times as fast on one thread; 36 states converged in 15.6, 10.4 and 6.5 s on 1, 2 and 4 processes |

## Gates

Windows, 12 threads on 6 cores, Python 3.11, kernels built. Four unrelated
calculations kept a third of the machine busy, so the times are upper bounds.

| Gate | Limit | Measured |
|---|---|---|
| `ruff check srxnkit tests examples` | 0 | 0 |
| layers, API contract, guardrails, examples | all, no warning | 170 passed with warnings as errors, 17 s |
| `pytest -q -n auto -m "not slow"` | 42 s | **not met here**: 1415 passed; 46 to 52 s (the state before these changes, measured in between: 46 s) |
| `pytest -q -n auto` | 180 s | 1482 passed, 100 s |
| the quick loop without kernels and rdkit, as in the continuous integration | pass | 1298 passed, 117 skipped |
| examples 02 and 03 with `--quick` | 4.5 s | 3.7 and 3.9 s (5.1 before) |
| each example with `--quick` | 4.0 s | 01, 02, 03 and 05 2.9 to 3.9 s; **not met** by 04 (4.3 s) and 06 (4.7 s) |
| relaxed states that converged, example 06 | all | 36 of 36, largest force 0.049 eV/A; `--quick` 3 of 3 |
| `networks/from_structures.py` | 650 lines | 650 |
| overlapping labels in the figures of example 06 | 0 | 0 |

## Changed after the first version

- `relax_candidates` takes the arrangements of `coverage_candidates`; example 02 had
  relaxed and merged them itself.
- Example 02 relaxed CO and ethylene with EMT, which tore them. It now relaxes O with
  EMT, and formate and ethylene with a model that keeps them whole.
- Example 06 stopped its relaxations after 40 steps. It now relaxes 36 arrangements of O
  on Cu(100) until they converge.
- The continuous integration lints `examples/`. It ran the six examples before as well:
  ASE installs matplotlib. An earlier version of this page said that it did not.

- `relax_candidates` has `n_workers`, and example 06 uses it. No process is started for
  too little work or for a calculator that cannot be copied; example 06 shows both.
- `--quick` saves figures at 150 dpi, and lays each out once for both formats. Example 02
  leaves ethylene out there, and example 03 uses two layers for the hop.

## Known limits

- The continuous integration builds no kernels: example 06 times Python alone there.
- With `--quick`, example 06 relaxes three states, and two processes are slower than one.
- The model of formate and ethylene in example 02 is fitted to nothing: their sites and
  energies are not those on real copper.
- The Ti(CH3)4 energies of example 03 are those of a potential made from its bonds.
