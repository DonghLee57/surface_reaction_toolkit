# Surrogate-accelerated saddles and force-biased discovery

All checks passed: **yes**.

## Saddle search comparison

| method | coordinates | search_calls | hessian_calls | barrier_eV | fmax_eV_A | imaginary_modes | trusted |
|---|---|---|---|---|---|---|---|
| direct CI-NEB + P-RFO | cartesian | 147 | 61 | 0.423 | 0.009 | 1 | yes |
| GP surrogate (cartesian) | cartesian | 18 | 60 | 0.423 | 0.010 | 1 | yes |
| GP surrogate (inverse_distances) | inverse_distances | 11 | 60 | 0.423 | 0.015 | 1 | yes |

## Force-biased rearrangement discovery

A 120-step tent-distributed tfMC walk found 5 bond-changing transition(s) and converged the saddle at 0.180 eV in 6 surrogate oracle calls.

## Figures

![Cu(100) adatom hop. Left: the images of each band, their energies computed with EMT. A surrogate search ends at the saddle, not with a relaxed band, so its other images lie off the path; the barriers are those of the checked saddles. Right: evaluations of the search, the Hessian check not counted.](figures/fig1_surrogate_efficiency.png)

*Cu(100) adatom hop. Left: the images of each band, their energies computed with EMT. A surrogate search ends at the saddle, not with a relaxed band, so its other images lie off the path; the barriers are those of the checked saddles. Right: evaluations of the search, the Hessian check not counted.*

![Force-biased walk discovering proton transfer and its verified saddle.](figures/fig2_tfmc_rearrangement.png)

*Force-biased walk discovering proton transfer and its verified saddle.*

## Checks

| check | result | what |
|---|---|---|
| surrogate.barrier_parity | PASS | GP surrogates match direct CI-NEB + P-RFO barrier within 5 meV |
| surrogate.fewer_calls | PASS | GP surrogate reaches the saddle in fewer oracle search evaluations |
| surrogate.first_order | PASS | all three searches pass oracle Hessian order-1 and two-way descent checks |
| tfmc.found_rearrangement | PASS | force-biased walk uncovers the O-H bond transfer without templates |
| tfmc.saddle_exact | PASS | surrogate search on the tfMC candidate hits the exact 0.180 eV saddle |
