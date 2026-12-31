# Deposition steps on oxides and on Si(100) beside published barriers

Al(CH3)3 on Al-OH and water on Al-CH3, the two ways out of diisopropylaminosilane on Si-OH,
and SiH4 and Si2H6 on the dimers of Si(100): the ends and first images without an energy, then
the saddles with a potential you have installed.

<!-- results: fig1_oxide_steps; Computed barriers; what, potential, barrier_eV, over_separated_eV, reaction_eV, imaginary_modes, reached, trusted -->
## Result

![Left: published ranges over both half reactions. Right: the two ways out of the aminosilane; no published H2 barrier was found.](results/figures/fig1_oxide_steps.png)

*Left: published ranges over both half reactions. Right: the two ways out of the aminosilane; no published H2 barrier was found.*

**Computed barriers**

| what | potential | barrier_eV | over_separated_eV | reaction_eV | imaginary_modes | reached | trusted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TMA + Al-OH -> adduct | sevennet:7net-omni | - | - | -0.523 | - | - | yes |
| adduct -> Al-O-AlMe2 + CH4 | sevennet:7net-omni | 0.230 | - | -1.191 | 1 | final and initial | yes |
| H2O + Al-CH3 -> adduct | sevennet:7net-omni | - | - | -0.670 | - | - | yes |
| adduct -> Al-OH + CH4 | sevennet:7net-omni | 0.413 | - | -0.792 | 1 | final and initial | yes |
| DIPAS + Si-OH -> amine | sevennet:7net-omni | 0.374 | 0.185 | -0.460 | 1 | None and initial | no |
| DIPAS + Si-OH -> H2 | sevennet:7net-omni | 1.357 | 1.300 | -0.920 | 1 | final and initial | yes |
| SiH4 on one dimer | sevennet:7net-nano | 0.302 | 0.103 | -1.036 | 1 | final and initial | yes |
| SiH4 across two dimers | sevennet:7net-nano | 0.253 | 0.065 | -0.977 | 1 | final and initial | yes |
| Si2H6 on one dimer | sevennet:7net-nano | 0.170 | -0.285 | -0.914 | 1 | final and final | no |

Computed before with `--stage compute` and kept in `computed.json`; not run now.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Where the expected values come from

| Quantity | eV | Source |
|---|---|---|
| Al(CH3)3 and H2O, adduct | 0.57 to 0.74 | Widjaja and Musgrave, Appl. Phys. Lett. 80, 3304 (2002), abstract; one range for both halves of the cycle |
| the same, barrier to CH4 | 0.52 to 0.91 | the same |
| the same, energy released | 1.30 to 1.70 | the same |
| aminosilane on OH-terminated Si(001): adsorption, barrier to the amine | 0.67, 0.38 | J. Nanosci. Nanotechnol. (2014), 10.1166/jnn.2014.9474, abstract |
| SiH4 on one dimer, across two | 0.32, 0.62 | Kang and Musgrave, Phys. Rev. B 64, 245330 (2001), abstract |
| SiH4 from desorption experiments | 0.14 to 0.17 | quoted there |
| SiH4 from the physisorbed state | 0.92 | Lin and Lee, Int. J. Quantum Chem. (2003), read |

No published barrier was found for the loss of H2 from the aminosilane, nor for Si2H6: Smardon
and Srivastava (2005) say in their abstract which fragments form, but no energy. The article
of Huang et al., RSC Adv. 7, 22672 (2017), could not be opened, and no number of it is used.
The published values for SiH4 differ by up to 0.8 eV among themselves.

## How it works

1. **Ends** (`--stage build`). The oxides are clusters with one site, (HO)2Al-O- and
   (HO)3Si-O-; Si(100) is a slab with buckled dimers, hydrogen below. `reaction_pairs`
   puts the molecule so that the bonds about to form are near and builds both ends.
2. **Checks.** Each product has its bonds (`placement_verdict`). The atoms that react are in a
   ring of four where the published saddle has one: O-H...C-Al, O-H...N-Si, or Si-H over a
   dimer. First images tear no bond and bring no atoms together.
3. **Saddles** (`--stage compute`). A band with the first potential, its top followed to a
   saddle, then `refine_barrier_with_calculator`. An adduct forms without a barrier: only
   its energy is computed.

## Computed

Oxides: band with 7net-nano, saddle with 7net-omni. Silicon: 7net-nano alone, since the slab
is large (`computed.json`).

| Step | Barrier from the complex, eV | Over surface + gas, eV | Reaction, eV | Published, eV |
|---|---|---|---|---|
| Al(CH3)3 + Al-OH, adduct | none looked for | | -0.52 | -0.57 to -0.74 |
| its loss of CH4 | 0.23 | | -1.19 | barrier 0.52 to 0.91 |
| H2O + Al-CH3, adduct | none looked for | | -0.67 | -0.57 to -0.74 |
| its loss of CH4 | 0.41 | | -0.79 | barrier 0.52 to 0.91 |
| aminosilane + Si-OH, loss of the amine | 0.37 | 0.18 | -0.46 | barrier 0.38, adsorption 0.67 |
| the same, loss of H2 | 1.36 | 1.30 | -0.92 | none |
| SiH4 on one dimer | 0.30 | 0.10 | -1.04 | 0.32; experiments 0.14 to 0.17 |
| SiH4 across two dimers | 0.25 | 0.07 | -0.98 | 0.62 |

What agrees: the water adduct is in the published range, the other 0.05 eV short of it; the
amine leaves far more easily than H2, as in C01. The 0.37 eV beside the published 0.38 is not
proof of more: the complex binds by 0.19 eV here and 0.67 there, and one 0.08 eV lower, found
on the way down from the saddle, makes the barrier 0.45. What does not: both barriers to CH4 are below the range, by 0.29 and 0.11 eV, and the two ways of
SiH4 come out in the other order than published, 0.04 eV apart. A potential trained on
crystals near their minima tends to make barriers low; whether that is the reason here was
not tested. The order of the two SiH4 paths is therefore not a result to rely on.

The bands of both aminosilane steps were stopped at 300 steps, unconverged (0.47 and 0.19 eV/A);
their tops were good enough to find the saddles from. The descent from the amine saddle first
stopped on a shelf where silicon has five neighbors, so `reached` names one end only; followed on
to 0.02 eV/A it goes to the product. The other steps but Si2H6 reached both ends by themselves.

**`trusted` is false for the loss of the amine and for Si2H6.** `computed.json` had `true`, from a
time when a missed end was only a warning; the steps with a saddle were judged again from the
stored `reached`, and nothing was computed again (`trusted_basis`). `joins` of the amine step stays
`true`, which its `reached` does not say: it rests on the descent followed on afterwards.
The two adducts have no saddle and keep what was stored; other verdicts were not stored and
could not be judged again.

Si2H6 is not in the table. The saddle found (0.17 eV) leads to the product on both sides, so it
is not the barrier of the step, and the run reports the check as failed.

The slab results of 7net on silica are those of `docs/CASE_LOG.md`, C01. A cluster with one
site has no neighbors that pass the hydrogen on, and is not the cluster of a paper: compare
the order of the barriers, not the last digit.

## Functions

| What | Function |
|---|---|
| ends | `srxnkit.geometry.reaction_pairs`, `srxnkit.geometry.state_structures.placement_verdict` |
| first images | `srxnkit.paths.ligand_images`, `srxnkit.atoms.band_start.idpp_images`, `srxnkit.atoms.band_start.start_report` |
| saddles | `srxnkit.atoms.minimum_energy_path`, `srxnkit.atoms.refine_barrier_with_calculator`, `srxnkit.atoms.modes_from_calculator` |

## Run

    python examples/literature/deposition_barriers/run.py [--out DIR] [--quick]
    python examples/literature/deposition_barriers/run.py --stage compute \
        --calculator sevennet:7net-nano --refine-calculator sevennet:7net-omni --step all

`--step` is one of the steps in the table of `summary.md`, or `all`. The package of the potential
must be installed, and it downloads a model that is not on the machine yet. The first stage
shows the computed values of `computed.json`, made with the second.
