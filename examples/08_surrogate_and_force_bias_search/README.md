# 08 — Surrogate-accelerated saddles and force-biased discovery

Two ways to spend fewer evaluations of a potential when searching a surface:

1. **Learn the surface around the band** (`srxnkit.surrogate`,
   `srxnkit.atoms.surrogate_transition_state`). Each round fits a derivative
   Gaussian process (`srxnkit.surrogate.SurrogateSurface`) to the energies and
   forces already computed, relaxes a climbing-image band or walks to a saddle
   on that surrogate (`srxnkit.surrogate.surrogate_saddle_search`), and
   evaluates **one** new geometry on the true potential (the *oracle*). What is
   returned is never the surrogate's guess alone: the saddle must have small
   oracle forces and an oracle finite-difference Hessian with exactly one
   imaginary mode.
2. **Walk without reaction templates** (`srxnkit.atoms.tfmc.force_bias_walk`,
   `srxnkit.atoms.tfmc.collect_rearrangements`). Every coordinate moves at once
   with a displacement biased along the force (`srxnkit.atoms.tfmc.ForceBiasSettings`),
   light atoms moving farther by $(m_{\min} / m_i)^{1/2}$. Periodic quenching
   collects pairs of relaxed minima whose bond graphs differ, which can then be
   handed straight to a saddle search.

<!-- results: fig1_surrogate_efficiency; Saddle search comparison -->
## Result

![Cu(100) adatom hop. Left: the images of each band, their energies computed with EMT. A surrogate search ends at the saddle, not with a relaxed band, so its other images lie off the path; the barriers are those of the checked saddles. Right: evaluations of the search, the Hessian check not counted.](results/figures/fig1_surrogate_efficiency.png)

*Cu(100) adatom hop. Left: the images of each band, their energies computed with EMT. A surrogate search ends at the saddle, not with a relaxed band, so its other images lie off the path; the barriers are those of the checked saddles. Right: evaluations of the search, the Hessian check not counted.*

**Saddle search comparison**

| method | coordinates | search_calls | hessian_calls | barrier_eV | fmax_eV_A | imaginary_modes | trusted |
|---|---|---|---|---|---|---|---|
| direct CI-NEB + P-RFO | cartesian | 147 | 61 | 0.423 | 0.009 | 1 | yes |
| GP surrogate (cartesian) | cartesian | 18 | 60 | 0.423 | 0.010 | 1 | yes |
| GP surrogate (inverse_distances) | inverse_distances | 11 | 60 | 0.423 | 0.015 | 1 | yes |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## What runs

* **Copper adatom hop on Cu(100)** (ASE EMT): compares direct climbing-image NEB
  + P-RFO (`srxnkit.atoms.minimum_energy_path`) against
  `srxnkit.atoms.surrogate_transition_state` in Cartesian and inverse-distance
  coordinates (`srxnkit.atoms.surrogate_features.COORDINATES`). Checks that all three reach the
  same barrier within 5 meV with one imaginary mode while the surrogate search
  uses fewer oracle evaluations before the Hessian check.
* **Proton transfer discovered by a force-biased walk**: runs `force_bias_walk`
  on a symmetric double-well `O-H...O` complex, extracts the bond-changing
  minimum pair with `collect_rearrangements`, and locates its first-order
  saddle with `surrogate_transition_state`.

## Run

```sh
python examples/08_surrogate_and_force_bias_search/run.py --quick
python examples/08_surrogate_and_force_bias_search/run.py --out runs/surrogate_tfmc
```
