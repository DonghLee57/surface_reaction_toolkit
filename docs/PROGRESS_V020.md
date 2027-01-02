# Progress to 0.2.0

Measured on 2026-12-25 and 26: Windows 11, 12 cores, Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1,
ASE 3.29.0.  "0.1.0" is commit `db7bb12` on the same machine.  No machine-learned
potential was run; relaxations are with EMT or a toy potential.  What was
added to 0.2.0 after these dates is in `CHANGELOG.md`, and is not measured here.

## Checks

| Check | Asked | Measured |
|---|---|---|
| quick run (`-m "not slow"`), kernels on | no failure, no warning, 45 s | 1368 passed, 36.6 s |
| quick run, `SRXNKIT_NO_ACCEL=1` | the same | 1255 passed, 113 skipped, 39.7 s |
| all tests, kernels on | 180 s | 1435 passed, 93.5 s |
| all tests, `SRXNKIT_NO_ACCEL=1` | | 1322 passed, 113 skipped, 108.9 s |
| coverage | 97.5 % | 98.1 % (239 of 12579 statements not run) |
| least covered module | 90 % | 92 % (`atoms.band_start`) |
| ruff | clean | clean |
| public functions, classes and methods with a docstring | all | 100 % |
| arguments and results of public functions and methods with a type | all | 100 % |
| programs that import the library: 212 modules, 831 imported names | all | all found |

The 113 skipped tests compare the kernels with the Python beside them, which without
kernels there is nothing to do for.  With the coverage tool the full run takes 147 s.
Three tests were marked slow to keep the quick run within its limit: a network in
several processes, and two of the three precursors beside an inhibitor.  Documentation
and types are held by `tests/test_api_contract.py`.  925 arguments had no type: theirs
were chosen by name and compared with what the tests pass; no type checker has been run.

## Roles of atoms

States of a network one step from the start, template-free:

| Surface and precursor | Without roles | With roles | Steps that touch the inhibitor |
|---|---|---|---|
| four-atom ring, two O-H, two methylsilyl ethers; TiCl4 | 171 | 31 | over 50, then 0 |
| the same; Al(CH3)3 | 176 | 26 | over 50, then 0 |
| Pt(111) 2x2 with three O-H and a methoxy; TiCl4 | 376 | 58 | 118, then 0 |

Every step that touches neither inhibitor nor substrate is kept: the two sets are
compared in `tests/networks/test_role_guided_networks.py`.  Two steps deep on the ring
with TiCl4: over 3000 states, cut off, in 64.6 s without roles; 278 in 1.3 s with.

The builders that start from a slab let only the chosen group and the metal atoms react
in 0.1.0 too, so there the roles keep the substrate out, not the inhibitor.

## Compiled kernels

Best times in microseconds; the number after C++ is of threads.

| Work | 0.1.0 | Python | C++ 1 | 2 | 4 | 8 | Python / C++ 1 |
|---|---|---|---|---|---|---|---|
| `neighbors_within`, 576 atoms, 3 Å | 7413 | 5131 | 291 | 247 | 242 | 247 | 17.6 |
| the same, 6 Å | | 14732 | 920 | 551 | 455 | 411 | 16.0 |
| `neighbors_within`, 2304 atoms, 3 Å | | 20041 | 970 | 691 | 623 | 589 | 20.7 |
| the same, 6 Å | | 63401 | 3008 | 1893 | 1387 | 1178 | 21.1 |
| energy and gradient of an embedding, 349 atoms, 790 springs | 44.2 | 46.0 | 8.0 | 8.0 | 8.0 | 8.0 | 5.8 |
| `minimum_image`, 100 000 vectors | 20685 | 20966 | 3018 | 1536 | 1001 | 652 | 6.9 |
| contacts of a molecule turned over a surface | | 24900 | 4192 | 2752 | 2351 | 1932 | 5.9 |
| `image_report`, 9 images | | 42871 | 20546 | 18856 | 18342 | 16553 | 2.1 |
| `embed_graph`, whole | | 47187 | 22212 | 22248 | 23390 | 21505 | 2.1 |

- The energy of an embedding runs on one thread below 4000 springs.  On made-up
  systems of 20 000 and 100 000 springs, 1, 2, 4 and 8 threads take 121, 109, 100, 100
  and 635, 488, 416, 405 microseconds: more threads gain little there, since the forces
  are summed in one order to be the same on any number of them.
- A whole embedding gains 2.1, not 5.8: the minimizer itself is SciPy's.
- Kernels and Python agree to 1e-11 and list the same neighbors in the same order
  (`tests/test_accel_parity.py`).

Cutoff searches moved to `neighbors_within`, same results on 29 structures, exact for
bonds and neighbors:

| Work | 0.1.0, ms | Python, ms | With kernels, ms |
|---|---|---|---|
| `coordination_numbers`, 256 atoms | 48 | 5.8 | 2.1 |
| `coordination_numbers`, 100 atoms | 7.5 | 3.9 | 1.1 |
| `coordination_numbers`, 12 atoms | 0.4 to 0.6 | 1.0 | 0.6 |
| `bond_pairs`, 576 atoms | 36 | 8.3 | 2.0 |
| `bond_pairs`, 256 atoms | 8.8 | 4.4 | 1.1 |

Below 36 atoms `coordination_numbers` is slower than it was, by up to 0.4 ms.  The 0.1.0
column is the same algorithm timed before the change, without kernels.

## Processes

Seconds, each process on one thread of NumPy; results identical.

| Work | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| relax 33 states of a network, EMT | 15.5 | 9.8 | 6.8 | 6.1 |
| build 92 structures of a network | 2.75 | 2.72 | 2.13 | 2.53 |
| starts of benzene on Pt(111) 4x4x4 | 1.95 | 2.53 | 2.34 | 2.28 |

Starting processes takes about a second, and a state waits for its parent: what takes
a few seconds gains nothing.  A costly calculator gains more; that was not measured.

## Import

Milliseconds, median of five; NumPy alone is 88.

| Import | 0.1.0 | Asked | Now |
|---|---|---|---|
| `srxnkit` | 0.4 | 5 | 0.4 |
| `srxnkit.atoms` | 466 | 220 | 5.7 |
| `srxnkit.networks` | 542 | 250 | 5.8 |
| `srxnkit.surfaces` | | | 5.9 |
| `srxnkit.atoms.search` and `.connect`, loaded for a first path | | | 221 |
| `srxnkit.networks.compute_surface`, loaded for a first network | | | 261 |
| `numerics`, `validation`, `symmetry`, `graphs` | | | 100, 142, 106, 143 |
| `reactions`, `geometry`, `saddles`, `paths` | | | 179, 186, 123, 177 |

`atoms`, `surfaces` and `networks` load a module when one of its names is first asked
for, so the cost moves to the first use; the two rows below them are that cost, about
what was asked of the import itself.

## Faults found

F99 and F100 of `docs/CASE_LOG.md`, both in the new processes, both fixed before a release.
