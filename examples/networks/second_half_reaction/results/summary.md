# The second half of a cycle

All checks passed: **yes**.

## Water

| state | steps | gas | reached_by | closest_apart_A |
|---|---|---|---|---|
| * | 0 | - | - | 1.488 |
| S1 | 1 | -1 H2O | molecular_adsorption | 1.449 |
| S2 | 2 | -2 H2O | molecular_adsorption | 1.450 |
| S3 | 2 | +1 CH4, -1 H2O | ligand_exchange | 1.449 |
| S4 | 3 | +1 CH4, -2 H2O | ligand_exchange; molecular_adsorption | 1.450 |
| S5 | 3 | +2 CH4, -1 H2O | ligand_exchange | 3.068 |
| S6 | 4 | +2 CH4, -2 H2O | ligand_exchange; molecular_adsorption | 1.520 |
| S7 | 4 | +2 CH4, -2 H2O | ligand_exchange | 1.918 |

In S7 both methyls are exchanged: 1 hydroxyl became 2, and Al(CH3)3 reacts on them again.

## Without templates

| depth | states_known_kinds | states_without_templates |
|---|---|---|
| 2 | 3 | 146 |

## Ozone

| steps | states | new_gases |
|---|---|---|
| 1 | 3 | O2 |
| 2 | 10 | CH2O CH4 |
| 3 | 24 | CH2O2 CH4O H2O |
| 4 | 48 | CH2O3 CH4O2 H2 |
| 5 | 73 | CO2 |
| 6 | 90 | - |

Which gases can leave, not which do: that takes barriers.

## Both gases at once

| gas | states | most_CH4 |
|---|---|---|
| Al(CH3)3 alone | 5 | 1 |
| water alone | 2 | 0 |
| both at once | 50 | 3 |

## Figures

![One cycle from the side, as built from the bonds, not relaxed: a hydroxyl; Al(CH3)2 on its oxygen after one methane left; one methyl exchanged by water; both exchanged, hydroxyls again.](figures/fig1_one_cycle.png)

*One cycle from the side, as built from the bonds, not relaxed: a hydroxyl; Al(CH3)2 on its oxygen after one methane left; one methyl exchanged by water; both exchanged, hydroxyls again.*

![Left: the states of up to two waters on Al(CH3)2; in the gray one the surface is hydroxyl again. Right: the most methane that can leave by one hydroxyl with each gas alone and with both at once.](figures/fig2_water_network_and_both_gases.png)

*Left: the states of up to two waters on Al(CH3)2; in the gray one the surface is hydroxyl again. Right: the most methane that can leave by one hydroxyl with each gas alone and with both at once.*

## Checks

| check | result | what |
|---|---|---|
| structures.bonds | PASS | every state is built, with its own bonds |
| cycle.closed | PASS | water leaves hydroxyls and no carbon, and the precursor reacts on them again |
| families.contained | PASS | what the known kinds of step reach is reached without them too |
| together.more | PASS | both at once release more methane than each alone |
| gases.closed_shell | PASS | no radical leaves: every gas has an even number of electrons |
| network.atom_balance | PASS | no step makes or loses an atom |
