# Slabs, sites and coordination numbers against published counts

Terminations and polarity of five ionic surfaces, adsorption sites of metals, and
generalized coordination numbers of platinum, each beside a number that was not made
with this library.

<!-- results: fig1_catkit_site_parity; Platinum atoms -->
## Result

![Left: tops, bridges, hollows and pairs of tops in one cell, larger dots where several surfaces share a point. Right: the sites of one cell of Pd3Cu(111).](results/figures/fig1_catkit_site_parity.png)

*Left: tops, bridges, hollows and pairs of tops in one cell, larger dots where several surfaces share a point. Right: the sites of one cell of Pd3Cu(111).*

**Platinum atoms**

| surface | what | expected | srxnkit | agree |
|---|---|---|---|---|
| Pt | terrace (111) | 7.500 | 7.500 | yes |
| Pt | beside a vacancy | 6.500 | 6.500 | yes |
| Pt | terrace (100) | 6.667 | 6.667 | yes |
| Pt | ridge (110) | 5.833 | 5.833 | yes |
| Pt | step edge (211) | 5.500 | 5.500 | yes |
| Pt | kink (321) | 4.833 | 4.833 | yes |

Expected: counted on the fcc lattice in integers.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Where the expected values come from

| Quantity | Source |
|---|---|
| Tasker type of MgO(100), TiO2(110), ZnO(10-10), MgO(111), GaAs(111) | the charges of the atomic planes, counted by hand; the classes as in Goniakowski, Finocchi, Noguera, Rep. Prog. Phys. 71, 016501 (2008) |
| tops, bridges, hollows and pairs of tops on ideal fcc, bcc and hcp faces | multiplicities counted on a drawing of the smallest cell |
| sites of the whole cell | Euler's relation: tops - bridges + hollows = 0 on a torus |
| sites of Pd3Cu(111), (211), (321) | the numbers that the tests of CatKit assert |
| generalized coordination: terrace 7.5, beside a vacancy, edges, kink | the definition of Calle-Vallejo et al., Science 350, 185 (2015): neighbors counted by hand, over 12 |

The article on CatKit (Boes et al., J. Phys. Chem. A 123, 2281, 2019) was read as its
abstract only; its counts are taken from the tests of the code.

## What differs

On Pd3Cu(321) CatKit has 10 tops, 28 bridges and 18 hollows, `srxnkit` 8, 18 and 14. The
two do not define the surface alike: CatKit takes every atom that lacks a neighbor, also
those under the step that nothing can reach from above. Both numbers are in the table, and
no check asks them to be equal. On (111) and (211) the two agree.

## Functions

| What | Function |
|---|---|
| slabs, terminations, dipole | `srxnkit.surfaces.generate_slabs` |
| sites | `srxnkit.surfaces.find_adsorption_sites`, `srxnkit.surfaces.bidentate_candidates` |
| coordination | `srxnkit.surfaces.coordination_numbers` |

## Run

    python examples/literature/slab_and_site_counts/run.py [--out DIR] [--quick]
