# Deposition steps on oxides and Si(100)

All checks passed: **yes**.

## Steps built

| step | what | atoms | surface_atoms | ring | first_images | closest | stretch |
|---|---|---|---|---|---|---|---|
| TMA_OH_adduct | TMA + Al-OH -> adduct | 20 | 7 | 0 | ligands | 0.958 | 1.000 |
| TMA_OH_methane | adduct -> Al-O-AlMe2 + CH4 | 20 | 7 | 4 | ligands | 0.991 | 1.000 |
| H2O_AlMe_adduct | H2O + Al-CH3 -> adduct | 18 | 15 | 0 | ligands | 0.978 | 1.000 |
| H2O_AlMe_methane | adduct -> Al-OH + CH4 | 18 | 15 | 4 | ligands | 0.990 | 1.000 |
| DIPAS_OH_amine | DIPAS + Si-OH -> amine | 34 | 9 | 4 | ligands | 0.988 | 1.000 |
| DIPAS_OH_H2 | DIPAS + Si-OH -> H2 | 34 | 9 | 4 | ligands | 0.999 | 1.000 |
| SiH4_one_dimer | SiH4 on one dimer | 69 | 64 | 4 | idpp | 0.932 | 1.001 |
| SiH4_two_dimers | SiH4 across two dimers | 69 | 64 | 0 | idpp | 0.957 | 1.001 |
| Si2H6_one_dimer | Si2H6 on one dimer | 72 | 64 | 4 | idpp | 0.951 | 1.001 |

## Published energies

| quantity | low_eV | high_eV | source |
|---|---|---|---|
| TMA cycle, adduct formation | 0.570 | 0.740 | widjaja2002 |
| TMA cycle, barrier to CH4 | 0.520 | 0.910 | widjaja2002 |
| TMA cycle, energy released | 1.300 | 1.700 | widjaja2002 |
| DIPAS, adsorption | 0.670 | 0.670 | dipas2014 |
| DIPAS, barrier to amine | 0.380 | 0.380 | dipas2014 |
| SiH4, one dimer | 0.321 | 0.321 | kang2001 |
| SiH4, two dimers | 0.620 | 0.620 | kang2001 |
| SiH4, desorption experiments | 0.143 | 0.173 | kang2001 |
| SiH4, from physisorbed | 0.919 | 0.919 | lin2003 |

The cluster and slab of a paper are not the ones here: compare trends.

## Computed barriers

| step | what | potential | barrier_eV | over_separated_eV | reaction_eV | imaginary_modes | reached | trusted | trusted_basis | joins |
|---|---|---|---|---|---|---|---|---|---|---|
| TMA_OH_adduct | TMA + Al-OH -> adduct | sevennet:7net-omni | - | - | -0.523 | - | - | yes | as stored: no saddle | - |
| TMA_OH_methane | adduct -> Al-O-AlMe2 + CH4 | sevennet:7net-omni | 0.230 | - | -1.191 | 1 | final and initial | yes | judged again from reached | yes |
| H2O_AlMe_adduct | H2O + Al-CH3 -> adduct | sevennet:7net-omni | - | - | -0.670 | - | - | yes | as stored: no saddle | - |
| H2O_AlMe_methane | adduct -> Al-OH + CH4 | sevennet:7net-omni | 0.413 | - | -0.792 | 1 | final and initial | yes | judged again from reached | yes |
| DIPAS_OH_amine | DIPAS + Si-OH -> amine | sevennet:7net-omni | 0.374 | 0.185 | -0.460 | 1 | None and initial | no | judged again from reached | yes |
| DIPAS_OH_H2 | DIPAS + Si-OH -> H2 | sevennet:7net-omni | 1.357 | 1.300 | -0.920 | 1 | final and initial | yes | judged again from reached | yes |
| SiH4_one_dimer | SiH4 on one dimer | sevennet:7net-nano | 0.302 | 0.103 | -1.036 | 1 | final and initial | yes | judged again from reached | yes |
| SiH4_two_dimers | SiH4 across two dimers | sevennet:7net-nano | 0.253 | 0.065 | -0.977 | 1 | final and initial | yes | judged again from reached | yes |
| Si2H6_one_dimer | Si2H6 on one dimer | sevennet:7net-nano | 0.170 | -0.285 | -0.914 | 1 | final and final | no | judged again from reached | no |

Computed before with `--stage compute` and kept in `computed.json`; not run now.

## Sources

- Y. Widjaja, C. B. Musgrave, Appl. Phys. Lett. 80, 3304 (2002), <https://doi.org/10.1063/1.1473237>. Read: abstract.
- Initial surface reaction of di-isopropylaminosilane on a fully hydroxyl-terminated Si (001) surface, J. Nanosci. Nanotechnol. (2014), <https://doi.org/10.1166/jnn.2014.9474>. Read: abstract.
- L. Huang, B. Han, M. Fan, H. Cheng, RSC Adv. 7, 22672 (2017), <https://doi.org/10.1039/C7RA02301D>. Read: abstract; no number used.
- J. K. Kang, C. B. Musgrave, Phys. Rev. B 64, 245330 (2001), <https://doi.org/10.1103/PhysRevB.64.245330>. Read: abstract.
- Lin and Lee, Int. J. Quantum Chem. (2003), on XH4 (X = Si, Ge) on Si(100), <https://doi.org/10.1002/qua.10780>. Read: the paper.
- R. D. Smardon, G. P. Srivastava, J. Chem. Phys. 123, 174703 (2005), <https://doi.org/10.1063/1.2087347>. Read: abstract; it gives no energies.

## Figures

![Left: published ranges over both half reactions. Right: the two ways out of the aminosilane; no published H2 barrier was found.](figures/fig1_oxide_steps.png)

*Left: published ranges over both half reactions. Right: the two ways out of the aminosilane; no published H2 barrier was found.*

![Left: published barriers of SiH4 on Si(100), which disagree by more than 0.5 eV. Right: the bonds that change along the first images, before any force.](figures/fig2_silicon_steps.png)

*Left: published barriers of SiH4 on Si(100), which disagree by more than 0.5 eV. Right: the bonds that change along the first images, before any force.*

## Checks

| check | result | what |
|---|---|---|
| product.bonds TMA_OH_adduct | PASS | TMA + Al-OH -> adduct: the product has its bonds |
| saddle.ring TMA_OH_adduct | PASS | TMA + Al-OH -> adduct: no ring |
| band_start.sound TMA_OH_adduct | PASS | TMA + Al-OH -> adduct: first images without torn bonds or clashes |
| product.bonds TMA_OH_methane | PASS | adduct -> Al-O-AlMe2 + CH4: the product has its bonds |
| saddle.ring TMA_OH_methane | PASS | adduct -> Al-O-AlMe2 + CH4: the atoms that react are in the ring of the published saddle |
| band_start.sound TMA_OH_methane | PASS | adduct -> Al-O-AlMe2 + CH4: first images without torn bonds or clashes |
| product.bonds H2O_AlMe_adduct | PASS | H2O + Al-CH3 -> adduct: the product has its bonds |
| saddle.ring H2O_AlMe_adduct | PASS | H2O + Al-CH3 -> adduct: no ring |
| band_start.sound H2O_AlMe_adduct | PASS | H2O + Al-CH3 -> adduct: first images without torn bonds or clashes |
| product.bonds H2O_AlMe_methane | PASS | adduct -> Al-OH + CH4: the product has its bonds |
| saddle.ring H2O_AlMe_methane | PASS | adduct -> Al-OH + CH4: the atoms that react are in the ring of the published saddle |
| band_start.sound H2O_AlMe_methane | PASS | adduct -> Al-OH + CH4: first images without torn bonds or clashes |
| product.bonds DIPAS_OH_amine | PASS | DIPAS + Si-OH -> amine: the product has its bonds |
| saddle.ring DIPAS_OH_amine | PASS | DIPAS + Si-OH -> amine: the atoms that react are in the ring of the published saddle |
| band_start.sound DIPAS_OH_amine | PASS | DIPAS + Si-OH -> amine: first images without torn bonds or clashes |
| product.bonds DIPAS_OH_H2 | PASS | DIPAS + Si-OH -> H2: the product has its bonds |
| saddle.ring DIPAS_OH_H2 | PASS | DIPAS + Si-OH -> H2: the atoms that react are in the ring of the published saddle |
| band_start.sound DIPAS_OH_H2 | PASS | DIPAS + Si-OH -> H2: first images without torn bonds or clashes |
| product.bonds SiH4_one_dimer | PASS | SiH4 on one dimer: the product has its bonds |
| saddle.ring SiH4_one_dimer | PASS | SiH4 on one dimer: the atoms that react are in the ring of the published saddle |
| band_start.sound SiH4_one_dimer | PASS | SiH4 on one dimer: first images without torn bonds or clashes |
| product.bonds SiH4_two_dimers | PASS | SiH4 across two dimers: the product has its bonds |
| saddle.ring SiH4_two_dimers | PASS | SiH4 across two dimers: no ring |
| band_start.sound SiH4_two_dimers | PASS | SiH4 across two dimers: first images without torn bonds or clashes |
| product.bonds Si2H6_one_dimer | PASS | Si2H6 on one dimer: the product has its bonds |
| saddle.ring Si2H6_one_dimer | PASS | Si2H6 on one dimer: the atoms that react are in the ring of the published saddle |
| band_start.sound Si2H6_one_dimer | PASS | Si2H6 on one dimer: first images without torn bonds or clashes |
| selectivity 7net-nano, slab (C01) | PASS | 7net-nano, slab (C01): the amine leaves over the lower barrier |
| selectivity 7net-omni, slab (C01) | PASS | 7net-omni, slab (C01): the amine leaves over the lower barrier |
| selectivity cluster | PASS | cluster: the amine leaves over the lower barrier |
