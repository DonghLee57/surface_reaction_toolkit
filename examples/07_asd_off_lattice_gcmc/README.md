# Inhibitor coverage and precursor blocking

Two inhibitors on silanols without order, DMATMS, (CH3)3Si-N(CH3)2, and HMDS,
(CH3)3Si-NH-Si(CH3)3. Both leave Si(CH3)3 on the oxygen. How much of the surface
does each cover, and which of the silanols left do TiCl4 and Al(CH3)3 still reach?
Rigid molecules, one reaction energy for all sites, no potential.

The method, and the two inhibitors, are those of G. Kim, S. Han and Y. Kang, *From
Surface Reactions to Inhibitor Coverage*, [arXiv:2610.22911](https://arxiv.org/abs/2610.22911)
(2026). They relax every step with a machine-learned potential on a real amorphous
SiO2. Here surface and energies are a sketch: the trends can be compared, not the
numbers.

## How it works

1. **State.** $N$ of the silanols hold a fragment in place of their H, $M$ are free.
   The fragments stand at any angle, tilted by up to 15 degrees; no lattice is assumed.
2. **Insertion.** A free silanol is picked, and a number of orientations. In each the
   *whole molecule* must be clear of everything there, then the *fragment*. Two atoms
   that are not bonded are clear at 0.8 times the sum of their van der Waals radii.
   With $W$ the fraction of the orientations that are,
   $$P(N \to N+1) = \min\left(1, \frac{M}{N+1}\, W\, e^{-(\Delta E - \Delta\mu)/kT}\right).$$
3. **Removal** is the reverse, and the whole molecule must have room for it too:
   $$P(N \to N-1) = \min\left(1, \frac{N}{M+1}\, \frac{1}{W}\, e^{-(\Delta E + \Delta\mu)/kT}\right).$$
   Here $\Delta E$ is that of the removal. Without $W$, or with the filter on the way in
   only, detailed balance is lost and the mean coverage is wrong.
4. **Turning** a fragment: $\min(1, W'/W\, e^{-\Delta E/kT})$.
5. **Known limit.** With nothing in the way $W = 1$ and the coverage is Langmuir's,
   $\theta = 1/(1 + e^{(\Delta E - \Delta\mu)/kT})$. The example checks it.
6. **Why the molecule matters.** While fragments come and go, the mean coverage is that
   of the fragments, whatever they came as. Far above the reaction energy nothing
   leaves any more, and the layer stops where no whole molecule fits: earlier for the
   larger one.
7. **Blocking.** The precursor is put on every silanol left, metal down, in 24
   orientations. If none is clear the silanol is blocked;
   $\eta = 1 - N_\mathrm{open}/N_\mathrm{all}$.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1-5 | `srxnkit.surfaces.run_off_lattice_gcmc`, `srxnkit.surfaces.GCMCSpecies` | `srxnkit.surfaces.GCMCSettings` |
| 1 | `srxnkit.surfaces.find_groups` | |
| 7 | `srxnkit.surfaces.evaluate_precursor_blocking` | `orientation_tries`, `contact_scale` |
| roles | `srxnkit.graphs.read_roles` | |

## With a potential

Any ASE calculator goes in as `energy`; each trial is then relaxed for up to
`relax_steps` steps:

    from sevenn.calculator import SevenNetCalculator      # or mace.calculators.mace_mp

    species = GCMCSpecies("DMATMS", fragment, whole, reaction_energy_eV=gas_side)
    settings = GCMCSettings(423.0, delta_mu, n_steps=1500, relax_steps=200)
    result = run_off_lattice_gcmc(slab, species, settings, energy=SevenNetCalculator())

`gas_side` is then only what the surface energies leave out: $E$ of the byproduct
less $E$ of the inhibitor, from the same potential. `delta_mu` is the chemical
potential of the inhibitor less that of the byproduct, relative to those energies, at
their pressures and temperature; srxnkit does not calculate it. Every step that finds
room costs one relaxation. Hold the lower part of the slab with `FixAtoms`.

## Does the inhibitor survive the precursor

`result.atoms` carries the roles of its atoms, so the networks take it as it is:

    network = half_reaction_network(result.atoms, precursor, max_depth=2)
    states = realize_network(network, result.atoms, {"Cl4Ti": precursor, "ClH": byproduct},
                             calculator)

The precursor then reacts with the silanols left and not with the inhibitor.
`network.role_integrity`, in the report of `realize_network`, fails when a relaxation
takes the inhibitor apart all the same. To list the steps that attack it, use
`enumerate_network` with `BondChange` and no roles, as example 04 does.

## Run

    python examples/07_asd_off_lattice_gcmc/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/07_asd_off_lattice_gcmc/output`),
`--quick` uses a smaller surface and shorter runs. It takes about 45 s, or 5 s. The exit
code is 0 when every check passed. The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/bare`, `covered_*`: the surfaces, with roles (`srxnkit_roles`).
* `fig1_gcmc_isotherm_and_sterics`: coverage over the driving force beside the Langmuir
  isotherm; one run; why insertions were refused.
* `fig2_surface_blocking_map`: silanols held, blocked, and open to TiCl4.
* `data/table.csv`: every saturated run. Compare means and mind the scatter:
  over five runs DMATMS holds 0.39 of the silanols (standard deviation 0.05) and HMDS
  0.33 (0.02). What they keep TiCl4 from, 0.88 (0.08) and 0.85 (0.05), does not differ.
* `gcmc.reversible` says INFO when molecules only came. The coverage is then where the
  layer stopped, not an average over arrangements.
