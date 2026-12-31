# The second half of a cycle

Al(CH3)3 leaves methyls on the surface; water or ozone takes them off again. Which steps there are
from there, until the surface is what it was, and what is new when both gases are there at once.
No energy is computed.

<!-- results: fig2_water_network_and_both_gases; Water -->
## Result

![Left: the states of up to two waters on Al(CH3)2; in the gray one the surface is hydroxyl again. Right: the most methane that can leave by one hydroxyl with each gas alone and with both at once.](results/figures/fig2_water_network_and_both_gases.png)

*Left: the states of up to two waters on Al(CH3)2; in the gray one the surface is hydroxyl again. Right: the most methane that can leave by one hydroxyl with each gas alone and with both at once.*

**Water**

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

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **First half.** `half_reaction_network` puts Al(CH3)3 on a hydroxyl; one methane leaves and
   Al(CH3)2 stays on the oxygen. The structure of that state is the start of the second half.
2. **Roles.** `attach_roles` says which atoms are the ligands, and so what may be exchanged.
3. **Second half.** `coreactant_network` lists what the other gas can do: water binds to the
   aluminum and gives its hydrogen to a methyl. `max_doses` is how many molecules may be used.
4. **Closed.** After two waters both methyls are hydroxyls, and the first half runs on them again.
   The example checks this, and that every state can be built with its own bonds.
5. **Without templates.** `families="bond_change"` tries every way to break and form up to two
   bonds. All states of the known kinds of step are among those it finds.
6. **Ozone** has no hydrogen to give. It puts oxygen into the Al-C and C-H bonds, and the pieces
   leave as other gases.
7. **Both at once.** `coadsorbed_network` takes several molecules. Alone, Al(CH3)3 stops at one
   methane for one hydroxyl; with water beside it all three can leave.

## What to look out for

- **Possible is not likely.** The networks say which gases can leave by the bonds alone. Which do
  takes barriers: [networks/network_barriers](../network_barriers/README.md).
- `coadsorbed_network` also lists decomposition and reactions of the two adsorbates with each
  other, many more states. They are switched off here.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.networks.half_reaction_network`, `srxnkit.geometry.network_structures` | `max_depth` |
| 2 | `srxnkit.graphs.attach_roles`, `srxnkit.graphs.StructureRoles` | |
| 3-6 | `srxnkit.networks.coreactant_network` | `srxnkit.networks.CoreactantSettings` |
| 7 | `srxnkit.networks.coadsorbed_network` | `srxnkit.networks.CoadsorptionSettings` |

## Run

```
python examples/networks/second_half_reaction/run.py [--out DIR] [--quick]
```

`--quick` goes fewer steps deep with ozone.
