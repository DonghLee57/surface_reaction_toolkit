# Split molecules, and the size of a slab

Where the two H of H2 can go on Cu(111) once the molecule has split, and how many layers and how
wide a cell an adsorption energy needs. EMT, which is quick and only rough for H.

<!-- results: fig1_slab_size; Size of the slab -->
## Result

![Adsorption energy of Cu on Cu(100) by EMT against the size of the slab. Circle: the size taken; band: the tolerance around it.](results/figures/fig1_slab_size.png)

*Adsorption energy of Cu on Cu(100) by EMT against the size of the slab. Circle: the size taken; band: the tolerance around it.*

**Size of the slab**

| scan | slab | atoms | adsorption_eV | taken |
|---|---|---|---|---|
| layers | 2x2x2 | 9 | -3.003 | yes |
| layers | 2x2x3 | 13 | -3.002 | no |
| layers | 2x2x4 | 17 | -3.002 | no |
| layers | 2x2x5 | 21 | -3.003 | no |
| layers | 2x2x6 | 25 | -3.004 | no |
| cell | 1x1x3 | 4 | -3.517 | no |
| cell | 2x2x3 | 13 | -3.002 | yes |
| cell | 3x3x3 | 28 | -3.002 | no |
| cell | 4x4x3 | 49 | -3.003 | no |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Every placement once.** `dissociated_candidates` puts one atom on each of two sites and keeps
   one of those that the symmetry of the slab makes alike. The numbers of ways of all of them add
   up to every choice of two sites, which is checked.
2. **Near enough to be from one molecule.** `min_distance_A` leaves out a molecule not split,
   `max_distance_A` pieces too far apart.
3. **Relaxed.** `relax_candidates` takes each to a minimum and says on which sites it ended: the
   many starts end in a few minima.
4. **Size.** `scan_slab_size` builds a slab of each size, with and without the adsorbate, and
   relaxes both. `smallest_converged` takes the smallest size whose energy is within the
   tolerance of **every** larger one, not only of the next.

## What to look out for

- With fewer than three sizes `smallest_converged` returns `None`: two that agree prove little.
- The size is that for this adsorbate and potential. One further across needs a wider cell
  (`wide_enough`).
- With the default force threshold one placement stopped on a point with a soft imaginary mode of
  3 meV; `fmax=0.005` takes it to the minimum.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1, 2 | `srxnkit.surfaces.dissociated_candidates` | `min_distance_A`, `max_distance_A` |
| 3 | `srxnkit.surfaces.relax_candidates` | `srxnkit.saddles.FollowingSettings` |
| 4 | `srxnkit.surfaces.scan_slab_size`, `srxnkit.surfaces.smallest_converged` | `layers`, `sizes`, tolerance |

## Run

```
python examples/surfaces/split_molecules_and_slab_size/run.py [--out DIR] [--quick]
```

`--quick` relaxes three placements and tries fewer sizes.
