# How precursors on a surface fall apart

Zr(NEtMe)3, Al(CH3)2 and Ti(OiPr)3, each on an oxygen of a small silica cluster,
(HO)3Si-O-. First which steps there are and what they lead to, without an energy;
then, with a potential you have installed, their barriers.

<!-- results: fig1_decomposition_mechanisms; First images -->
## Result

![Left: distinct first steps of each precursor by mechanism; like ligands and hydrogens are counted once. Right: the network of the zirconium amide; red steps make radicals.](results/figures/fig1_decomposition_mechanisms.png)

*Left: distinct first steps of each precursor by mechanism; like ligands and hydrogens are counted once. Right: the network of the zirconium amide; red steps make radicals.*

**First images**

Of 37 steps, 37 have sound first images when the ligands go around, 34 by IDPP.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Start.** Each precursor is built from its bonds alone (`embed_graph`). Roles say
   which atoms are substrate, precursor and ligand; the cluster is held.
2. **Steps.** One rule for each mechanism, applied to every place it fits. For a center
   M, a ligand atom X and the atoms A and B behind it:
   $$\mathrm{M{-}X{-}A{-}H \to M{-}H + X{=}A} \quad (\beta\text{-H}), \qquad
     \mathrm{M(X{-}C{-}H)(L) \to M(\eta^2\text{-}X{-}C) + L{-}H} \quad (\text{ring of three}).$$
   Products that differ by which like ligand or hydrogen reacted are one state.
3. **Checks.** Every step without radicals must be among those that valence allows
   (`compare_with_bond_changes`); none may touch a bond of the surface. Al(CH3)2 has no
   second carbon, so no β-hydrogen step may appear.
4. **Structures.** `step_ends` builds the product with the leaving molecule beside the
   center: from far away the first images tear a ligand out before the molecule forms.
5. **First images.** Between the two ends, ligands go around the metal (`ligand_images`)
   or follow interpolated distances (IDPP). `start_report` measures the closest contact
   and the most a kept bond is stretched. At least one of the two must be sound.
6. **Barriers** (`--stage compute`). `connected_path` with the fast potential: bands,
   and where the highest image has bonds that neither end has and keeps them when
   relaxed, an intermediate and a band on each side of it. Then, for each part,
   `refine_barrier_with_calculator` relaxes both minima with the accurate one,
   follows the saddle from where it was, starting with the Hessian of the fast one, counts
   its imaginary modes and goes down both sides.

The cluster stands for one isolated site: no neighbors, no strain, no second bond to
the surface. Radical steps are listed, but a potential without spin gives them no
meaningful energy, and the verdict `mlip.spin_coverage` says so.

## Functions

| Step | Function |
|---|---|
| 1 | `srxnkit.geometry.embed_graph`, `srxnkit.graphs.StructureRoles` |
| 2 | `srxnkit.networks.decomposition_network`, `srxnkit.reactions.decomposition_families` |
| 3 | `srxnkit.networks.compare_with_bond_changes`, `srxnkit.validation.role_checks.role_integrity` |
| 4 | `srxnkit.networks.step_ends` |
| 5 | `srxnkit.paths.ligand_images`, `srxnkit.atoms.band_start.start_report` |
| 6 | `srxnkit.atoms.load_umlip`, `srxnkit.atoms.connected_path`, `srxnkit.atoms.refine_barrier_with_calculator` |

## Run

    python examples/networks/ligand_decomposition/run.py [--out DIR] [--quick]
    python examples/networks/ligand_decomposition/run.py --stage compute \
        --calculator sevennet:7net-nano --refine-calculator sevennet:7net-mf-ompa

`--quick` builds one step of each kind, about 5 s. The figures need the `plot` extra
(matplotlib). For the second command the package of the potential must be installed, and it
downloads a model that is not on the machine yet. `--precursor` (`TEMAZ`, `TMA`, `TTIP`,
`all`), `--state` (`S1`, `S2`, ... of the table, or `all`), `--mechanism` and `--device`
choose what is computed. The default is one step, the hydrogen shift of Al(CH3)2 (17 atoms),
about ten minutes on a processor; the larger precursors want a graphics card.

| Al-CH3 to H-Al=CH2, eV | 7net-nano-6.0 | 7net-mf-ompa, `mpa` |
|---|---|---|
| barrier | 3.21 | 3.26 |
| barrier back | 0.09 | 2.60 |

Both saddles have one imaginary mode and lead down to the two minima. The barriers agree and
the energies of the product do not, by 2.5 eV: a fast potential alone would not do.

A step can have more than one part. The loss of methane from Al(CH3)2 (`S2`), with
7net-nano-6.0 alone: first the hydrogen goes to the metal, 3.21 eV, and 0.08 eV below that
saddle lies H-Al(=CH2)CH3; from there methane leaves over 0.29 eV. The highest point is
3.41 eV over the start. One band shows a single top, and no saddle search converges on it.

The exit code is 0 when every check passed. Not every step gives a barrier: the loss of
propene from Ti(OiPr)3 (`S5`) with 7net-nano-6.0 leads over a point with two imaginary
modes, whose number is no barrier, and an intermediate that 7net-mf-ompa does not have. The
run then says so and exits with 1. A search by hand with 7net-mf-ompa found one step over
2.24 eV (`docs/CASE_LOG.md`, F114).

## Reading the output

* `structures/*_start`, `*_S1` ...: starting guesses with their mechanism, not minima.
* `fig1_decomposition_mechanisms`: distinct steps of each precursor by mechanism, and the
  network of the zirconium amide.
* `fig2_embedded_channels`: four products, and their first images made two ways.
* `barriers` in `data/results.json`, `structures/*_path`: with `--stage compute`.
