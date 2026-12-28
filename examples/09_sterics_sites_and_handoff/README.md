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

## Run

```sh
python examples/09_sterics_sites_and_handoff/run.py --quick
python examples/09_sterics_sites_and_handoff/run.py --out runs/sterics_handoff
```
