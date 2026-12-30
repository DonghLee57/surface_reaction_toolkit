# Published mechanisms found again without being told

Which steps of the literature the general rules for bonds find: trimethylaluminum with
ozone, and the thermal decomposition of two amides, -Ti(NMe2)3 and -Zr(NEtMe)3.

<!-- results: fig1_literature_mechanism_recall; Groups and gases seen -->
## Result

![Left: the published steps of trimethylaluminum and ozone, all found, with the published activation free energies. Right: what experiments saw and what finds it; ethylene, seen in small amounts, is not found.](results/figures/fig1_literature_mechanism_recall.png)

*Left: the published steps of trimethylaluminum and ozone, all found, with the published activation free energies. Right: what experiments saw and what finds it; ethylene, seen in small amounts, is not found.*

**Groups and gases seen**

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

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Where the expected values come from

| Quantity | Source |
|---|---|
| 15 steps of Al(CH3)3 with O3, and their activation free energies | Kayanuma et al., ACS Omega 6, 26282 (2021) |
| groups -OCH3, -OCHO, -OCO2H, -OH; gases CH4, CO, CO2, C2H4 | Goldstein, McCormick, George, J. Phys. Chem. C 112, 19530 (2008), abstract |
| H2O | Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010) |
| rings M-N-C and loss of an imine | Rodriguez-Reyes and Teplyakov (2008); study of TEMAT, Bull. Korean Chem. Soc. (2006) |
| hydrogens each imine can lose | counted on the formula |

Every published step is looked for among all that break and form as many bonds, so none is
written into a rule. The barriers are the published ones; nothing is computed here.

## What differs

- **CO** is found by plain bond changes, not by the families for a co-reactant.
- **C2H4**, seen in small amounts, is not found: it needs two methyls to couple.
- **Both amides can lose an imine by a β-hydrogen.** The methyl on nitrogen has
  hydrogens in that place too: -Ti(NMe2)3 gives CH2=NMe. Only MeN=CHMe, from the ethyl
  group, belongs to -Zr(NEtMe)3 alone, and so does ethylene.

## Hand-off

`data/handoff.json` has every step in its channel (`b_clean`, `a_exchange`, `decomp`) in
the format of [docs/MSDEP_HANDOFF.md](../../docs/MSDEP_HANDOFF.md). No energies are in it,
and it says so.

## Functions

| What | Function |
|---|---|
| steps in the gas | `srxnkit.networks.enumerate_gas_network`, `srxnkit.reactions.BondChange` |
| steps on a surface | `srxnkit.networks.enumerate_network` |
| decomposition | `srxnkit.networks.decomposition_network` |
| hand-off | `srxnkit.export.msdep_handoff.write_handoff` |

## Run

    python examples/lit_03_ald_and_decomposition_mechanisms/run.py [--out DIR] [--quick]
