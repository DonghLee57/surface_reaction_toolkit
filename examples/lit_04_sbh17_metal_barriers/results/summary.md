# Dissociation on metals beside SBH17

All checks passed: **yes**.

## Published saddles

| system | site | sbh17_eV | published_bond_A | published_height_A | published_angle_deg | first_images_height_A | closest | start |
|---|---|---|---|---|---|---|---|---|
| H2 + Cu(111) | bridge | 0.628 | 1.030 | 1.160 | 90.000 | 2.313 | 0.967 | - |
| CH4 + Pt(111) | top | 0.815 | 1.560 | 2.280 | 133.400 | 3.254 | 0.967 | - |
| CH4 + Ni(111) | top | 1.015 | 1.606 | 2.176 | 135.700 | 3.159 | 0.991 | - |
| N2 + Ru(0001) | bridge | 1.840 | 1.741 | 1.318 | 84.000 | 2.351 | 0.773 | - |

`first_images_height_A`: how high the molecule is in the first images, before any force, where the bond is as long as in the published saddle. For H2 + Cu(111) table 2 of the paper has 0.628 eV and its text 0.636.

## Computed barriers

| name | system | potential | lattice_A | barrier_eV | from_physisorbed_eV | sbh17_eV | bond_A | height_A | angle_deg | imaginary_modes | reached | trusted | trusted_basis | difference_eV | downhill | breaks_bond |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2_Cu111 | H2 + Cu(111) | sevennet:7net-omni | 3.622 | 0.443 | 0.460 | 0.628 | 0.888 | 1.344 | 89.973 | 1 | final and initial | yes | judged again from reached | -0.185 | broken and whole | yes |
| CH4_Pt111 | CH4 + Pt(111) | sevennet:7net-omni | 3.973 | 0.900 | 0.944 | 0.815 | 1.506 | 2.250 | 132.498 | 1 | final and initial | yes | judged again from reached | 0.086 | broken and whole | yes |
| CH4_Ni111 | CH4 + Ni(111) | sevennet:7net-omni | 3.518 | 1.083 | 1.075 | 1.015 | 1.594 | 2.126 | 134.290 | 1 | None and initial | no | judged again from reached | 0.068 | broken and whole | yes |
| N2_Ru0001 | N2 + Ru(0001) | sevennet:7net-omni | 2.731 | 1.497 | 1.500 | 1.840 | 1.737 | 1.327 | 86.783 | 1 | None and None | no | judged again from reached | -0.343 | broken and whole | yes |

Computed before with `--stage compute` and kept in `computed.json`; not run now.

## Sources

- T. Tchakoua, N. Gerrits, E. W. F. Smeets, G. J. Kroes, J. Chem. Theory Comput. 19, 245 (2023), <https://doi.org/10.1021/acs.jctc.2c00824>. Read: the paper, table 2 and the text on each system.
- S. Mallikarjun Sharada, T. Bligaard, A. C. Luntz, G. J. Kroes, J. K. Norskov, J. Phys. Chem. C 121, 19807 (2017), <https://doi.org/10.1021/acs.jpcc.7b05677>. Read: title only; no number used.

## Figures

![Left: the published reference barriers. Right: barriers found with a machine learned potential beside them; the band is the accuracy claimed for SBH17.](figures/fig1_sbh17_barriers.png)

*Left: the published reference barriers. Right: barriers found with a machine learned potential beside them; the band is the accuracy claimed for SBH17.*

![The saddles: published, and found with a machine learned potential.](figures/fig2_saddle_geometry.png)

*The saddles: published, and found with a machine learned potential.*

## Checks

| check | result | what |
|---|---|---|
| saddle.as_published H2_Cu111 | PASS | H2 + Cu(111): the saddle is built with its published lengths |
| product.bonds H2_Cu111 | PASS | H2 + Cu(111): the pieces are bonded to their sites and to nothing else |
| band_start.sound H2_Cu111 | PASS | H2 + Cu(111): first images without torn bonds or clashes |
| saddle.sound H2_Cu111 | PASS | H2 + Cu(111): the published saddle fits between the ends |
| saddle.as_published CH4_Pt111 | PASS | CH4 + Pt(111): the saddle is built with its published lengths |
| product.bonds CH4_Pt111 | PASS | CH4 + Pt(111): the pieces are bonded to their sites and to nothing else |
| band_start.sound CH4_Pt111 | PASS | CH4 + Pt(111): first images without torn bonds or clashes |
| saddle.sound CH4_Pt111 | PASS | CH4 + Pt(111): the published saddle fits between the ends |
| saddle.as_published CH4_Ni111 | PASS | CH4 + Ni(111): the saddle is built with its published lengths |
| product.bonds CH4_Ni111 | PASS | CH4 + Ni(111): the pieces are bonded to their sites and to nothing else |
| band_start.sound CH4_Ni111 | PASS | CH4 + Ni(111): first images without torn bonds or clashes |
| saddle.sound CH4_Ni111 | PASS | CH4 + Ni(111): the published saddle fits between the ends |
| saddle.as_published N2_Ru0001 | PASS | N2 + Ru(0001): the saddle is built with its published lengths |
| product.bonds N2_Ru0001 | PASS | N2 + Ru(0001): the pieces are bonded to their sites and to nothing else |
| band_start.sound N2_Ru0001 | PASS | N2 + Ru(0001): first images without torn bonds or clashes |
| saddle.sound N2_Ru0001 | PASS | N2 + Ru(0001): the published saddle fits between the ends |
