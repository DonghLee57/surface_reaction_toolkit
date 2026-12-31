# 09 — Surface sterics, site spacing, and verified kinetics handoff

Before a kinetics or deposition simulator such as `msdep` introduces temperature,
pressure, and time, it needs three purely geometric and potential-energy inputs
from `srxnkit`:

1. **How much room each species takes and leaves** (`srxnkit.surfaces.sterics`):
   - `srxnkit.surfaces.sterics.adsorption_footprint`: projected shadow area on
     the surface.
   - `srxnkit.surfaces.sterics.pairwise_exclusion_radius`: two-dimensional
     second-virial radius $R_{\text{eff}} = \sqrt{B_2 / 2\pi}$ from the
     orientational clearance fraction $f(r)$.
   - `srxnkit.surfaces.sterics.buried_volume` ($\%V_{\text{bur}}$) and
     `srxnkit.surfaces.sterics.approach_solid_angle` ($\Omega_{\text{open}}$).
2. **How reactive sites are distributed and blocked**
   (`srxnkit.surfaces.site_statistics.site_spacing`,
   `srxnkit.surfaces.evaluate_precursor_blocking`): areal density, nearest-site
   distances, pair correlation $g(r)$ on disordered surfaces, and the fraction
   of remaining sites an incoming precursor can still reach past adsorbed
   inhibitors (`srxnkit.graphs.StructureRoles`).
3. **One checked handoff record** (`srxnkit.export.build_handoff`,
   `srxnkit.export.validate_handoff`,
   `srxnkit.export.msdep_handoff.path_fields`,
   `srxnkit.export.msdep_handoff.species_room`): bundles energies, vibrational
   wavenumbers, path degeneracies, and steric primitives while marking any
   second-order or incomplete step `converged=False` with its exact failed
   checks.

<!-- results: fig2_blocking_and_handoff; Species steric primitives -->
## Result

![Spatial TiCl4 blocking map and msdep handoff convergence audit.](results/figures/fig2_blocking_and_handoff.png)

*Spatial TiCl4 blocking map and msdep handoff convergence audit.*

**Species steric primitives**

| name | n_atoms | formula | R_eff_A | V_bur_pct | footprint_nm2 | open_solid_angle_sr |
|---|---|---|---|---|---|---|
| H | 1 | H | 0.960 | 0.000 | 0.029 | 6.283 |
| CH3 | 4 | CH3 | 1.781 | 11.272 | 0.092 | 6.283 |
| SiMe3 | 13 | C3H9Si | 2.820 | 39.396 | 0.234 | 1.374 |
| Me3SiNMe2 | 22 | C5H15NSi | 2.902 | 59.672 | 0.258 | 1.473 |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Run

```sh
python examples/surfaces/sterics_and_blocking/run.py --quick
python examples/surfaces/sterics_and_blocking/run.py --out runs/sterics_handoff
```
