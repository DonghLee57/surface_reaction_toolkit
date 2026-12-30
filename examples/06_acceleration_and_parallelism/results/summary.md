# Compiled loops and several processes

All checks passed: **yes**.

## Compiled loops

| function | python_ms | cpp_1_threads_ms | speedup_1_threads | cpp_2_threads_ms | speedup_2_threads | cpp_4_threads_ms | speedup_4_threads | largest_difference |
|---|---|---|---|---|---|---|---|---|
| neighbors_within, 1024 atoms, skewed cell | 17.715 | 2.106 | 8.410 | 1.621 | 10.925 | 1.275 | 13.900 | 0.000 |
| neighbors_within, 1024 atoms, orthogonal | 15.660 | 2.327 | 6.731 | 1.523 | 10.284 | 1.127 | 13.895 | 0.000 |
| minimum_image, 100,000 vectors, skewed | 19.907 | 3.484 | 5.715 | 1.780 | 11.182 | 0.961 | 20.707 | 0.000 |
| bond_pairs, 349 atoms | 4.417 | 3.324 | 1.329 | 2.816 | 1.569 | 2.649 | 1.667 | 0.000 |
| coordination_numbers, 1024 atoms | 11.552 | 5.673 | 2.036 | 5.421 | 2.131 | 4.981 | 2.319 | 0.000 |
| embed_graph, 349 atoms, 49 move | 58.521 | 104.762 | 0.559 | 77.495 | 0.755 | 97.104 | 0.603 | 0.000 |



## Processes

| n_workers | states | seconds | speedup | converged | distinct | largest_energy_difference_eV |
|---|---|---|---|---|---|---|
| 1 | 36 | 36.609 | 1.000 | 36 | 6 | 0.000 |
| 2 | 36 | 18.639 | 1.964 | 36 | 6 | 0.000 |
| 4 | 36 | 12.453 | 2.940 | 36 | 6 | 0.000 |

`relax_candidates` relaxes each state with EMT until no force is above 0.05 eV/A; the largest left is 0.049 eV/A.

A worker uses 1 thread: with 4 workers 4 cores are busy, not 16.

## When no process is started

| way | items | seconds | processes |
|---|---|---|---|
| one process | 4 | 0.371 | 1 |
| four asked for, too little work | 4 | 0.364 | 1 |
| four started | 4 | 2.212 | 4 |

Of 1000 processes asked for, 12 would be started: one for each processor.

Four asked for with a calculator that is on a graphics card: 1, and the warning "one process instead of n_workers=4: it is on the device 'cuda:0', whose memory would hold a copy of the model for each process".

## Figures

![Left: how much faster the compiled loops are than Python, on one, two and four threads. Right: the largest difference of any number between the two.](figures/fig1_cpp_speedup.png)

*Left: how much faster the compiled loops are than Python, on one, two and four threads. Right: the largest difference of any number between the two.*

![Left and middle: the same states relaxed to their minima in one process and in several. Right: work that is done before four processes have started; with `min_items` none is, though four are asked for.](figures/fig2_parallel_scaling.png)

*Left and middle: the same states relaxed to their minima in one process and in several. Right: work that is done before four processes have started; with `min_items` none is, though four are asked for.*

## Checks

| check | result | what |
|---|---|---|
| parity neighbors_within | PASS | neighbors_within, 1024 atoms, skewed cell: compiled and Python agree on any number of threads |
| parity neighbors_within | PASS | neighbors_within, 1024 atoms, orthogonal: compiled and Python agree on any number of threads |
| parity minimum_image | PASS | minimum_image, 100,000 vectors, skewed: compiled and Python agree on any number of threads |
| parity bond_pairs | PASS | bond_pairs, 349 atoms: compiled and Python agree on any number of threads |
| parity coordination_numbers | PASS | coordination_numbers, 1024 atoms: compiled and Python agree on any number of threads |
| parity embed_graph | PASS | embed_graph, 349 atoms, 49 move: compiled and Python agree on any number of threads |
| processes.one_thread_each | PASS | a worker calculates on one thread and starts no process of its own, though the program that started it allows four threads |
| processes.converged 1 | PASS | n_workers=1: every state converged to a minimum |
| processes.same_result 1 | PASS | n_workers=1 gives the energies of one process, and the same states merged |
| processes.converged 2 | PASS | n_workers=2: every state converged to a minimum |
| processes.same_result 2 | PASS | n_workers=2 gives the energies of one process, and the same states merged |
| processes.converged 4 | PASS | n_workers=4: every state converged to a minimum |
| processes.same_result 4 | PASS | n_workers=4 gives the energies of one process, and the same states merged |
| processes.forces | PASS | forces calculated anew are below the limit in every state |
| guard.small_work | PASS | too little work stays in one process, with the same result |
| guard.processors | PASS | no more processes than processors |
| guard.graphics_card | PASS | a calculator on a graphics card stays in one process, and a warning says so |
