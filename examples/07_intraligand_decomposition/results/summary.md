# How precursors on a surface fall apart

All checks passed: **yes**.

## Steps

| precursor | state | mechanism | step | gas | ways |
|---|---|---|---|---|---|
| TEMAZ | S1 | beta_h_elimination | Zr-N-C-H -> Zr-H + N=C | C3H7N | 6 |
| TEMAZ | S2 | beta_h_elimination | Zr-N-C-H -> Zr-H + N=C, held | - | 6 |
| TEMAZ | S3 | beta_h_elimination | Zr-N-C-H -> Zr-H + N=C | C3H7N | 9 |
| TEMAZ | S4 | beta_h_elimination | Zr-N-C-H -> Zr-H + N=C, held | - | 9 |
| TEMAZ | S5 | beta_alkyl_elimination | Zr-N-C-C -> Zr-C + N=C | C2H5N | 3 |
| TEMAZ | S6 | beta_alkyl_elimination | Zr-N-C-C -> Zr-C + N=C, held | - | 3 |
| TEMAZ | S7 | metallaziridine | Zr(N-C-H)(N) -> Zr(eta2-N-C) + N-H | C3H9N | 12 |
| TEMAZ | S8 | metallaziridine | Zr(N-C-H)(N) -> Zr(eta2-N-C) + N-H | C3H9N | 18 |
| TEMAZ | S9 | six_center_elimination | Zr-N-C-C-H -> N-H + C=C | C2H4 | 9 |
| TEMAZ | S10 | six_center_elimination | Zr-N-C-C-H -> N-H of a neighbor + C=C | C2H4 | 18 |
| TEMAZ | S11 | six_center_elimination | Zr(N-C-C-H)(N) -> Zr(N-C-C) + N-H | C3H9N | 18 |
| TEMAZ | S12 | intraligand_cleavage | Zr-N-C -> C-Zr=N | - | 3 |
| TEMAZ | S13 | intraligand_cleavage | Zr-N-C -> Zr=N + N-C | C5H13N | 6 |
| TEMAZ | S14 | intraligand_cleavage | Zr-N-C -> H-Zr=N + C=C | C2H4 | 9 |
| TEMAZ | S15 | intraligand_cleavage | Zr-N-C -> C-Zr=N | - | 3 |
| TEMAZ | S16 | intraligand_cleavage | Zr-N-C -> Zr=N + N-C | C4H11N | 6 |
| TEMAZ | S17 | homolysis | Zr-N -> Zr. + C3H8N. | C3H8N | 3 |
| TEMAZ | S18 | homolysis | N-C -> N. + C2H5. | C2H5 | 3 |
| TEMAZ | S19 | homolysis | N-C -> N. + CH3. | CH3 | 3 |
| TEMAZ | S20 | homolysis | C-C -> C. + CH3. | CH3 | 3 |
| TMA | S1 | alpha_abstraction | Al-C-H -> H-Al=C | - | 6 |
| TMA | S2 | alpha_abstraction | Al(C-H)(C) -> Al=C + C-H | CH4 | 6 |
| TMA | S3 | reductive_elimination | C-Al-C -> Al + C-C | C2H6 | 1 |
| TMA | S4 | homolysis | Al-C -> Al. + CH3. | CH3 | 2 |
| TTIP | S1 | beta_h_elimination | Ti-O-C-H -> Ti-H + O=C | C3H6O | 3 |
| TTIP | S2 | beta_h_elimination | Ti-O-C-H -> Ti-H + O=C, held | - | 3 |
| TTIP | S3 | beta_alkyl_elimination | Ti-O-C-C -> Ti-C + O=C | C2H4O | 6 |
| TTIP | S4 | beta_alkyl_elimination | Ti-O-C-C -> Ti-C + O=C, held | - | 6 |
| TTIP | S5 | six_center_elimination | Ti-O-C-C-H -> O-H + C=C | C3H6 | 18 |
| TTIP | S6 | six_center_elimination | Ti-O-C-C-H -> O-H of a neighbor + C=C | C3H6 | 36 |
| TTIP | S7 | six_center_elimination | Ti(O-C-C-H)(O) -> Ti(O-C-C) + O-H | C3H8O | 36 |
| TTIP | S8 | intraligand_cleavage | Ti-O-C -> C-Ti=O | - | 3 |
| TTIP | S9 | intraligand_cleavage | Ti-O-C -> Ti=O + O-C | C6H14O | 6 |
| TTIP | S10 | intraligand_cleavage | Ti-O-C -> H-Ti=O + C=C | C3H6 | 18 |
| TTIP | S11 | homolysis | Ti-O -> Ti. + C3H7O. | C3H7O | 3 |
| TTIP | S12 | homolysis | O-C -> O. + C3H7. | C3H7 | 3 |
| TTIP | S13 | homolysis | C-C -> C. + CH3. | CH3 | 6 |

`ways` counts the like ligands and hydrogens that give the same product. The structures are starting guesses, not minima; no energy is computed.

## First images

Of 37 steps, 37 have sound first images when the ligands go around, 34 by IDPP.

## Figures

![Left: distinct first steps of each precursor by mechanism; like ligands and hydrogens are counted once. Right: the network of the zirconium amide; red steps make radicals.](figures/fig1_decomposition_mechanisms.png)

*Left: distinct first steps of each precursor by mechanism; like ligands and hydrogens are counted once. Right: the network of the zirconium amide; red steps make radicals.*

![Above: four products as built from their bonds, not relaxed; the bonds the step made in blue, only the Si-O of the surface drawn. Below: the first 7 images of a band to each, made two ways.](figures/fig2_embedded_channels.png)

*Above: four products as built from their bonds, not relaxed; the bonds the step made in blue, only the Si-O of the surface drawn. Below: the first 7 images of a band to each, made two ways.*

## Checks

| check | result | what |
|---|---|---|
| roles.substrate_intact TEMAZ | PASS | TEMAZ: no step touches a bond of the surface |
| network.atom_balance TEMAZ | PASS | TEMAZ: no step makes or loses an atom |
| decomposition.closed_shell_steps TEMAZ | PASS | TEMAZ: every closed-shell step is one of 16 + 280 that valence allows |
| roles.substrate_intact TMA | PASS | TMA: no step touches a bond of the surface |
| network.atom_balance TMA | PASS | TMA: no step makes or loses an atom |
| decomposition.closed_shell_steps TMA | PASS | TMA: every closed-shell step is one of 3 + 6 that valence allows |
| roles.substrate_intact TTIP | PASS | TTIP: no step touches a bond of the surface |
| network.atom_balance TTIP | PASS | TTIP: no step makes or loses an atom |
| decomposition.closed_shell_steps TTIP | PASS | TTIP: every closed-shell step is one of 10 + 157 that valence allows |
| mechanisms.amide | PASS | TEMAZ loses an imine and closes a metallaziridine |
| mechanisms.methyl | PASS | TMA, without a second carbon, has alpha but no beta-H steps |
| mechanisms.alkoxide | PASS | Ti(OiPr)3 loses propene and breaks its C-O bond |
| structures.bonds | PASS | every product is built with its own bonds |
| band_start.sound | PASS | every step has first images that keep atoms apart and bonds whole |
