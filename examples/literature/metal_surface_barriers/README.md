# Dissociation on metals beside the SBH17 barriers

H2 on Cu(111), CH4 on Pt(111) and Ni(111), N2 on Ru(0001): first the structures, without an
energy; then, with a potential you have installed, the saddles.

<!-- results: fig1_sbh17_barriers; Computed barriers; system, potential, barrier_eV, sbh17_eV, difference_eV, bond_A, imaginary_modes, reached, trusted -->
## Result

![Left: the published reference barriers. Right: barriers found with a machine learned potential beside them; the band is the accuracy claimed for SBH17.](results/figures/fig1_sbh17_barriers.png)

*Left: the published reference barriers. Right: barriers found with a machine learned potential beside them; the band is the accuracy claimed for SBH17.*

**Computed barriers**

| system | potential | barrier_eV | sbh17_eV | difference_eV | bond_A | imaginary_modes | reached | trusted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2 + Cu(111) | sevennet:7net-omni | 0.443 | 0.628 | -0.185 | 0.888 | 1 | final and initial | yes |
| CH4 + Pt(111) | sevennet:7net-omni | 0.900 | 0.815 | 0.086 | 1.506 | 1 | final and initial | yes |
| CH4 + Ni(111) | sevennet:7net-omni | 1.083 | 1.015 | 0.068 | 1.594 | 1 | None and initial | no |
| N2 + Ru(0001) | sevennet:7net-omni | 1.497 | 1.840 | -0.343 | 1.737 | 1 | None and None | no |

Computed before with `--stage compute` and kept in `computed.json`; not run now.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Where the expected values come from

Tchakoua, Gerrits, Smeets, Kroes, J. Chem. Theory Comput. 19, 245 (2023), read in full. Its
table 2 has 17 barriers and saddle geometries. Fourteen come from density functionals
fitted until dynamics on them reproduce molecular beam experiments, to about 1 kcal/mol (43 meV);
three from experiments with other models. They are classical barriers, without zero-point
energy, over the molecule far from a surface held at its relaxed geometry. For H2 on
Cu(111) the table has 0.628 eV and the text 0.636.

| System | Barrier, eV | Site | Breaking bond, A | Height, A |
|---|---|---|---|---|
| H2 + Cu(111) | 0.628 | bridge | 1.03 | 1.16 |
| CH4 + Pt(111) | 0.815 | top | 1.56 | 2.28 |
| CH4 + Ni(111) | 1.015 | top | 1.606 | 2.176 |
| N2 + Ru(0001) | 1.840 | bridge | 1.741 | 1.318 |

## How it works

1. **Ends** (`--stage build`). The molecule 3 A over the published site, and its pieces on
   the sites beside it. `placement_verdict`: each piece is bonded to its site only.
2. **Published saddle.** Built from the numbers above, it must fit between the ends
   without a clash.
3. **First images.** `band_start_images`; `start_report` finds no torn bond and no clash.
4. **Saddle** (`--stage compute`). Lattice, slab and ends are relaxed with the potential, a
   climbing band runs, and its top is followed to a saddle. `modes_from_calculator` counts
   the imaginary modes and downhill the bond must be whole on one side and broken on the
   other. The barrier is over the molecule 6 A away.

## Computed

Band and saddle with 7net-nano, then the saddle with 7net-omni (`computed.json`), over surface
+ gas:

| System | 7net-omni, eV | SBH17, eV | Difference | Bond, A (published) | Descents end at the built ends |
|---|---|---|---|---|---|
| H2 + Cu(111) | 0.44 | 0.63 | -0.19 | 0.89 (1.03) | both |
| CH4 + Pt(111) | 0.90 | 0.82 | +0.09 | 1.51 (1.56) | both |
| CH4 + Ni(111) | 1.08 | 1.02 | +0.07 | 1.59 (1.606) | the molecule only |
| N2 + Ru(0001) | 1.50 | 1.84 | -0.34 | 1.74 (1.741) | neither |

Each saddle has one imaginary mode, and downhill of it the bond is whole on one side and
broken on the other: that is the check. At first both descents had to reach the ends built
in the first stage. CH4 + Ni(111) and N2 + Ru(0001) failed this, and the descents were
followed: CH3 and H settle in other hollows, N2 stands upright on a ruthenium atom, and one
of two N atoms stops on top of a metal atom. These are other minima of the same reaction, so
the check was changed, and the last column keeps the first one.

**`trusted` is false for these two.** The barrier is quoted between the built ends and the saddle
does not join them, though it breaks the bond. `computed.json` had `true`, from a time when a
missed end was only a warning; the four were judged again from the stored `reached`, and
nothing was computed again (`trusted_basis`). Only this check could be judged again: the other
verdicts were not stored. Comparing by bonds does not help here, the runs did so already
(`identity="bond_graph"`): molecule and atoms are bonded to other surface atoms than at the ends.
A new `--stage compute` of these two ends with a failed check for the same reason.

None of the four is within the 1 kcal/mol (0.04 eV) called chemical accuracy. The potential is
trained on another functional than the ones fitted for SBH17; how much of the difference comes
from that, and how much from the cell, was not separated. The cells are small (2 x 2 for H2 and N2, 3 x 3 for CH4), and the
published ones are not the same.

EMT is not used. With it H2 on Cu(111) has no molecular state: the molecule put over the
surface falls apart while it is relaxed, so there is no barrier to find.

## Functions

| What | Function |
|---|---|
| bonds of the ends | `srxnkit.geometry.state_structures.placement_verdict` |
| first images | `srxnkit.atoms.band_start.band_start_images`, `srxnkit.atoms.band_start.start_report` |
| saddle | `srxnkit.atoms.load_umlip`, `srxnkit.atoms.minimum_energy_path`, `srxnkit.atoms.refine_barrier_with_calculator` |
| modes | `srxnkit.atoms.modes_from_calculator` |

## Run

    python examples/literature/metal_surface_barriers/run.py [--out DIR] [--quick]
    python examples/literature/metal_surface_barriers/run.py --stage compute \
        --calculator sevennet:7net-nano --refine-calculator sevennet:7net-omni --system all

`--system` is one of `H2_Cu111`, `CH4_Pt111`, `CH4_Ni111`, `N2_Ru0001` or `all`. The package of
the potential must be installed, and it downloads a model that is not on the machine yet.
The first stage shows the computed values of `computed.json`, made with the second.
