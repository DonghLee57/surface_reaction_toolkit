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

Windows, 12 cores, Python 3.11, kernels built; other programs were running.

| Gate | Limit | Measured |
|---|---|---|
| `ruff check srxnkit tests examples` | 0 | 0 |
| `pytest -q -n auto -m "not slow"` | 45 s | 1394 passed; 44, 46 and 50 s (the state before these changes: 49 s, and 36 s the day it was written) |
| `pytest -q -n auto` | 180 s | 1461 passed, 101 s |
| the same without kernels and rdkit, as in the continuous integration | pass | 1343 passed, 118 skipped, none of the six examples among them |
| each example with `--quick` | 5 s | 3.4 to 5.1 s |
| relaxed states that converged, example 02 | all | 19 of 19, all minima, every adsorbate whole; `--quick` 5 of 5 |
| relaxed states that converged, example 06 | all | 36 of 36, largest force 0.049 eV/A; `--quick` 3 of 3 |
| `networks/from_structures.py` | 650 lines | 650 |
| overlapping labels in the figures | 0 | 0 |

## Changed after the first version

- `relax_candidates` takes the arrangements of `coverage_candidates`; example 02 had
  relaxed and merged them itself.
- Example 02 relaxed CO and ethylene with EMT, which tore them. It now relaxes O with
  EMT, and formate and ethylene with a model that keeps them whole.
- Example 06 stopped its relaxations after 40 steps. It now relaxes 36 arrangements of O
  on Cu(100) until they converge.
- The continuous integration lints `examples/`. It ran the six examples before as well:
  ASE installs matplotlib. An earlier version of this page said that it did not.

## Known limits

- The continuous integration builds no kernels: example 06 times Python alone there.
- With `--quick`, example 06 relaxes three states, and two processes are slower than one.
- The model of formate and ethylene in example 02 is fitted to nothing: their sites and
  energies are not those on real copper.
- The Ti(CH3)4 energies of example 03 are those of a potential made from its bonds.
