# Published deposition and decomposition mechanisms, found again

All checks passed: **yes**.

## Trimethylaluminum and ozone, step by step

| before | after | found | ways | others | transition_state | published_barrier_eV |
|---|---|---|---|---|---|---|
| CH3 CH3 CH3 + O3 | CH3 CH3 O3CH3 | yes | 6 | 8 | 1a1 | 0.082 |
| CH3 CH3 O3CH3 | CH3 CH3 OCH3 O2 | yes | 1 | 7 | 2a1 | 0.230 |
| CH3 CH3 OCH3 O2 | CH3 CH3 OCH3 + O2 | yes | 1 | 0 | none | - |
| CH3 CH3 OCH3 O2 | CH3 CH3 OCH2 O2H | yes | 3 | 13 | 3c1 | 0.156 |
| CH3 CH3 OCH2 O2H | CH3 CH3 OCH2OOH | yes | 1 | 16 | 4c1 | 0.403 |
| CH3 CH3 OCH2OOH | CH3 CH3 OCH2OOH* | yes | 1 | 1 | 5c1 | 0.069 |
| CH3 CH3 OCH2OOH* | CH3 CH3 OCHOH OH | yes | 2 | 47 | 6c1 | 0.507 |
| CH3 CH3 OCHOH OH | CH3 CH3 OCHO OH2 | yes | 1 | 16 | 8c1 | 0.234 |
| CH3 CH3 OCHO OH2 | CH3 OCHO OH + CH4 | yes | 4 | 38 | 9c1 | 1.171 |
| CH3 OCHO OH | CH3 OCHO* OH | yes | 1 | 2 | 10c1 | 0.048 |
| OCHO OCHO OH + O3 | OCHO OH O3H + CO2 | yes | 4 | 361 | 2a4 | - |
| OCHO OH O3H + CO2 | OCHO OH OCO4H | yes | 4 | 291 | 3a4 | 0.694 |
| OCHO OH OCO4H | OCHO OH OCO2H + O2 | yes | 3 | 72 | 4a4 | 0.360 |
| OCHO OH OCO2H | OCHO OH OH + CO2 | yes | 2 | 67 | none | - |
| OCHO OH OCO2H | OH OH OCO2H + CO | yes | 1 | 67 | 6e4 | 3.391 |

`others` counts the other states as many bond changes give. `*`: held by two atoms. The barriers are the published activation free energies on molecules.

## Groups and gases seen

| group | ozone_needed |
|---|---|
| -OCH3 | 1 |
| -OH | 2 |
| -OCHO | 3 |
| -OCO2H | 4 |

| gas | found | source |
|---|---|---|
| CH4 | families | goldstein2008 |
| CO | bond changes | goldstein2008 |
| CO2 | families | goldstein2008 |
| H2O | families | rose2010 |
| C2H4 | not found | goldstein2008 |

CO comes from no family for oxidants, only from the search over all bond changes; its published barrier, 3.39 eV, says why it is little. Ethylene, seen in small amounts, needs a C-C bond between two methyls, which neither search is given.

## Two amides

| precursor | beta_h_elimination | metallaziridine | intraligand_cleavage | beta_alkyl_elimination | six_center_elimination |
|---|---|---|---|---|---|
| TDMAT | 2 | 1 | 2 | 0 | 0 |
| TEMAZ | 4 | 2 | 5 | 2 | 3 |

Both have hydrogens on the carbon next to N, so both can lose an imine: CH2=NMe from a dimethylamide. Only the ethyl group gives MeN=CHMe, a shift of an alkyl, and ethylene. The infrared study of the Ti ethylmethylamide writes CH2=NEt, from the N-methyl, as the likely imine, and names M-N-C rings; that of the dimethylamide on Si(100) sees C-H and C-N bonds break.

## Hand-off

| b_clean | a_exchange | decomp |
|---|---|---|
| 15 | 2 | 21 |

`data/handoff.json`, format `srxnkit-msdep-handoff/1.0`; no step has energies.

## Sources

- M. Kayanuma et al., ACS Omega 6, 26282 (2021), <https://doi.org/10.1021/acsomega.1c03326>. Read: the paper.
- D. N. Goldstein, J. A. McCormick, S. M. George, J. Phys. Chem. C 112, 19530 (2008), <https://doi.org/10.1021/jp804296a>. Read: abstract.
- M. Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010), <https://doi.org/10.1021/am900807a>. Read: abstract.
- J. C. F. Rodriguez-Reyes, A. V. Teplyakov, J. Phys. Chem. C 112, 9695 (2008), <https://doi.org/10.1021/jp800436w>. Read: abstract.
- S. J. Kim et al., Bull. Korean Chem. Soc. 27, 219 (2006), <https://doi.org/10.5012/bkcs.2006.27.2.219>. Read: the paper.

## Figures

![Left: the published steps of trimethylaluminum and ozone, all found, with the published activation free energies. Right: what experiments saw and what finds it; ethylene, seen in small amounts, is not found.](figures/fig1_literature_mechanism_recall.png)

*Left: the published steps of trimethylaluminum and ozone, all found, with the published activation free energies. Right: what experiments saw and what finds it; ethylene, seen in small amounts, is not found.*

![Left: distinct first steps of the two bound amides. Right: the imines of β-hydrogen elimination and the hydrogens that make them.](figures/fig2_tdmat_vs_temaz_decomposition.png)

*Left: distinct first steps of the two bound amides. Right: the imines of β-hydrogen elimination and the hydrogens that make them.*

## Checks

| check | result | what |
|---|---|---|
| recall.steps | PASS | published steps of trimethylaluminum and ozone that are found |
| recall.groups | PASS | groups of the infrared spectra that are found |
| recall.gas CH4 | PASS | CH4 is found by families |
| recall.gas CO | PASS | CO is found by bond changes |
| recall.gas CO2 | PASS | CO2 is found by families |
| recall.gas H2O | PASS | H2O is found by families |
| recall.gas O2 | PASS | O2 leaves with every oxygen used |
| mechanism.metallaziridine TDMAT | PASS | TDMAT closes an M-N-C ring and loses C2H7N |
| mechanism.metallaziridine TEMAZ | PASS | TEMAZ closes an M-N-C ring and loses C3H9N |
| mechanism.imine TDMAT | PASS | TDMAT can only lose CH2=NMe |
| mechanism.imine TEMAZ | PASS | TEMAZ loses MeN=CHMe from its ethyl and CH2=NEt from its methyl |
| mechanism.ethylene | PASS | only the amide with an ethyl group loses ethylene |
| handoff.valid | PASS | the hand-off file is sound |
| handoff.channels | PASS | every step without a second molecule is in the channel of decomposition |
| handoff.not_computed | PASS | no step claims a barrier |
