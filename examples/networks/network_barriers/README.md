# The barriers of a whole network

From molecules and a surface to a verified barrier on each step, in one call: LiCl on a
hydroxyl of Al(111), and HBr + Cl in the gas. A run is stopped and taken up again, and its
barriers are refined with a second potential.

The energies come from a formula, [valence_bond.py](valence_bond.py), so that all is computed
here in seconds. **The barriers are right for the formula and say nothing about the real
materials.** Give your own calculator in its place.

<!-- results: fig1_levels_and_barriers; Steps -->
## Result

![Black: the relaxed states, against the start. Color: the saddle between two states, where a band was asked for; its barrier is from the state it leaves.](results/figures/fig1_levels_and_barriers.png)

*Black: the relaxed states, against the start. Color: the saddle between two states, where a band was asked for; its barrier is from the state it leaves.*

**Steps**

| system | step | what | barrier_eV | reaction_energy_eV | result | trusted |
|---|---|---|---|---|---|---|
| surface | * to S1 | ClLi(g) + O* to adduct | - | - | adsorption, no band asked for | - |
| surface | * to S2 | ClLi(g) to M-O* + Cl-Al* | - | - | an end is no minimum | - |
| surface | S1 to S3 | Li-Cl + O-H to Li-O + ClH | 1.597 | 0.897 | one step, saddle verified | yes |
| gas | * to S1 | b1f0: Br-H to none | - | - | too far uphill, no band | - |
| gas | * to S2 | b1f1: Br-H to Cl-H | 0.178 | -0.700 | one step, saddle verified | yes |
| gas | * to S3 | b1f1: Br-H to Br-Cl | 1.676 | 1.661 | one step, saddle verified | yes |

Energies are of the formula in `valence_bond.py`, not of the real materials.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Network.** `half_reaction_network` and `gas_phase_network` list the states and the steps
   between them, from the bonds alone. The gas one is made without templates
   (`families="bond_change"`).
2. **States.** Each state is built and relaxed. Its level is its energy against the start, with
   the molecules taken from the gas and given to it. One that relaxes into other bonds is no
   minimum and has no level: here S2 on the surface, whose chlorine finds no bond.
3. **Pruning.** A step uphill by more than `max_step_eV` gets no band, nor does one to a state
   that is no minimum: the energy of the end is already a lower bound of the barrier.
4. **Bands.** Each step left gets a band and its highest image a saddle search. The barrier
   counts only if there is one imaginary mode and the ways down lead to the two states of the
   step. Adsorption is not in the default `families` that get a band.
5. **Stopped and taken up again.** With `workdir` each molecule, state and band is kept once it is done.
   The same call with `resume=True` reads them and computes what is missing; the band it was
   stopped in begins anew.
6. **Refined.** `read_bands` reads the bands of the folder, on another machine if need be, and
   `refine_network_bands` takes each to its saddle on a more accurate potential.

The example checks that the barrier of HBr + Cl is the lowest pass of a map of the energy of
the three atoms on a line, made without any search, and that the run taken up again gives the
barriers of the one never stopped.

## What to look out for

- **Read `guards.trusted`, not only the barrier.** The pass to BrCl + H is so flat that a search
  with the default `fmax` stops where it began: it calls itself converged, and only the ways
  down show that this is no saddle of the step (`transition.connects_endpoints`: FAIL). With
  `fmax=0.003` it is one.
- **By-products need a structure.** `released_molecules` makes them from the network.
- **A step that releases a molecule** ends with it `lift_A` above the surface, not infinitely
  far, so the reaction energy of the band is not the difference of the two levels.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.networks.half_reaction_network`, `srxnkit.networks.gas_phase_network` | `max_depth`, `families` |
| 2-5 | `srxnkit.networks.explore_network`, `srxnkit.networks.explore_gas_network` | `max_step_eV`, `refine`, `srxnkit.paths.NEBSettings`, `srxnkit.saddles.FollowingSettings`, `workdir`, `resume` |
| 2 | `srxnkit.networks.released_molecules` | |
| 6 | `srxnkit.networks.read_bands`, `srxnkit.networks.refine_network_bands` | `srxnkit.saddles.EigenvectorFollowingSettings` |

## Run

```
python examples/networks/network_barriers/run.py [--out DIR] [--quick]
```

`--quick` leaves out the step to BrCl + H.

## Reference

S. Sato, *J. Chem. Phys.* **23**, 592 (1955): the formula of the potential.
