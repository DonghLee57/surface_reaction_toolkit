# Surface sterics, site spacing, and verified kinetics handoff

All checks passed: **yes**.

## Species steric primitives

| name | n_atoms | formula | R_eff_A | V_bur_pct | footprint_nm2 | open_solid_angle_sr |
|---|---|---|---|---|---|---|
| H | 1 | H | 0.960 | 0.000 | 0.029 | 6.283 |
| CH3 | 4 | CH3 | 1.781 | 11.272 | 0.092 | 6.283 |
| SiMe3 | 13 | C3H9Si | 2.820 | 39.396 | 0.234 | 1.374 |
| Me3SiNMe2 | 22 | C5H15NSi | 2.902 | 59.672 | 0.258 | 1.473 |

## Site spacing & precursor blocking

Disordered slab carries 5.63 OH/nm² (nearest neighbor 3.71 Å). Six `-SiMe3` inhibitors raise `TiCl4` blocking efficiency from 0.0% to 87.5%.

## Figures

![Pairwise steric clearance f(r) and disordered silanol pair correlation g(r).](figures/fig1_sterics_and_spacing.png)

*Pairwise steric clearance f(r) and disordered silanol pair correlation g(r).*

![Spatial TiCl4 blocking map and msdep handoff convergence audit.](figures/fig2_blocking_and_handoff.png)

*Spatial TiCl4 blocking map and msdep handoff convergence audit.*

## Checks

| check | result | what |
|---|---|---|
| sterics.monotonic_radius | PASS | effective B2 exclusion radius grows strictly from H to intact Me3SiNMe2 |
| blocking.inhibitor_reduces_access | PASS | adsorbed -SiMe3 inhibitors increase TiCl4 steric blocking efficiency |
| handoff.schema_and_audit | PASS | handoff schema validates and accepts only the true 1st-order saddle |
