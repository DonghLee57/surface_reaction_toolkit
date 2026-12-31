# Slabs, adsorption sites, coordination numbers and polarity

All checks passed: **yes**.

## Method

`generate_slabs` cuts each crystal along the plane with integer lattice vectors, `find_adsorption_sites` tiles the outer atoms and sorts the sites into orbits of the slab's own symmetry, `coordination_numbers` counts neighbors, `find_dangling_bonds` compares the bonds of each atom with those it has in the crystal.

## Copper facets

| facet | atoms | top | bridge | hollow | orbits | CN | GCN | exact |
|---|---|---|---|---|---|---|---|---|
| Cu(111) | 5 | 1 | 3 | 2 | 4 | 9 | 7.500 | 7.500 |
| Cu(100) | 6 | 1 | 2 | 1 | 3 | 8 | 6.667 | 6.667 |
| Cu(110) | 8 | 1 | 2 | 1 | 4 | 7 | 5.833 | 5.833 |
| Cu(211) | 12 | 3 | 8 | 5 | 14 | 7 | 5.500 | 5.500 |

## Sites of Cu(111) and Cu(211)

| facet | site | kind | label | multiplicity | atoms | reach_A | generalized_coordination_number |
|---|---|---|---|---|---|---|---|
| Cu(111) | 1 | top | top1 | 1 | 1 | 0.000 | 7.500 |
| Cu(111) | 2 | bridge | bridge2 | 3 | 2 | 1.276 | 7.333 |
| Cu(111) | 3 | hollow | hollow3-L1 | 1 | 3 | 1.474 | 7.500 |
| Cu(111) | 4 | hollow | hollow3-L2 | 1 | 3 | 1.474 | 6.955 |
| Cu(211) | 1 | top | top1-r0.00A-1 | 1 | 1 | 0.000 | 5.500 |
| Cu(211) | 2 | top | top1-r0.00A-2 | 1 | 1 | 0.000 | 7.333 |
| Cu(211) | 3 | top | top1-r0.00A-3 | 1 | 1 | 0.000 | 8.750 |
| Cu(211) | 4 | bridge | bridge2-2.55A-2 | 1 | 2 | 1.276 | 5.389 |
| Cu(211) | 5 | bridge | bridge2-2.55A-5 | 2 | 2 | 1.276 | 6.111 |
| Cu(211) | 6 | bridge | bridge2-2.55A-6 | 1 | 2 | 1.276 | 7.167 |
| Cu(211) | 7 | bridge | bridge2-2.55A-1 | 2 | 2 | 1.276 | 7.944 |
| Cu(211) | 8 | bridge | bridge2-2.55A-3 | 1 | 2 | 1.276 | 8.722 |
| Cu(211) | 9 | bridge | bridge2-2.55A-4 | 1 | 2 | 1.276 | 7.222 |
| Cu(211) | 10 | hollow | hollow3-L1-r1.47A-2 | 1 | 3 | 1.474 | 6.000 |
| Cu(211) | 11 | hollow | hollow3-L1-r1.47A-1 | 1 | 3 | 1.474 | 7.909 |
| Cu(211) | 12 | hollow | hollow3-L2-r1.47A-1 | 1 | 3 | 1.474 | 7.909 |
| Cu(211) | 13 | hollow | hollow3-L2-r1.47A-2 | 1 | 3 | 1.474 | 6.000 |
| Cu(211) | 14 | hollow | hollow4-L1 | 1 | 4 | 1.805 | 7.077 |

## Polarity

| slab | type | polar | verdict | thickness_A | dipole_e_per_A |
|---|---|---|---|---|---|
| MgO(100) | 1 | no | PASS | 8.420 | 0.000 |
| MgO(111) | 3 | yes | WARN | 8.507 | 1.267 |
| TiO2(110) | 2 | no | PASS | 9.031 | 1.85e-16 |

The `WARN` of MgO(111) is the answer wanted: the library cuts the polar slab and says that it is one.

## Missing bonds of TiO2(110)

| atom | bonds | missing | per_cell | direction |
|---|---|---|---|---|
| O0 | 2 | 1 | 1 | 0.00 0.00 1.00 |
| Ti1 | 5 | 1 | 1 | 0.00 -0.00 1.00 |

## Figures

![Outer atoms of Cu(111) and Cu(211) from above, by generalized coordination number, and the sites of one cell. The numbers are those of the site table.](figures/fig1_sites_and_gcn.png)

*Outer atoms of Cu(111) and Cu(211) from above, by generalized coordination number, and the sites of one cell. The numbers are those of the site table.*

![Left: generalized coordination number of the outermost atom, exactly 90/12, 80/12, 70/12 and 66/12. Right: a polar slab (Tasker type 3) has a dipole that grows with its thickness; types 1 and 2 have none.](figures/fig2_gcn_and_polarity.png)

*Left: generalized coordination number of the outermost atom, exactly 90/12, 80/12, 70/12 and 66/12. Right: a polar slab (Tasker type 3) has a dipole that grows with its thickness; types 1 and 2 have none.*

![TiO2(110) seen along its rows, O red and Ti gray-blue. Arrows: the missing bond of the bridging O and of the five-fold Ti.](figures/fig3_dangling_bonds.png)

*TiO2(110) seen along its rows, O red and Ti gray-blue. Arrows: the missing bond of the bridging O and of the five-fold Ti.*

## Checks

| check | result | what |
|---|---|---|
| sites.euler Cu(111) | PASS | Cu(111): top - bridge + hollow sites of a cell is 0 |
| gcn.outermost Cu(111) | PASS | Cu(111): generalized coordination number of the outermost atom |
| sites.euler Cu(100) | PASS | Cu(100): top - bridge + hollow sites of a cell is 0 |
| gcn.outermost Cu(100) | PASS | Cu(100): generalized coordination number of the outermost atom |
| sites.euler Cu(110) | PASS | Cu(110): top - bridge + hollow sites of a cell is 0 |
| gcn.outermost Cu(110) | PASS | Cu(110): generalized coordination number of the outermost atom |
| sites.euler Cu(211) | PASS | Cu(211): top - bridge + hollow sites of a cell is 0 |
| gcn.outermost Cu(211) | PASS | Cu(211): generalized coordination number of the outermost atom |
| slab.tasker MgO(100) | PASS | MgO(100) is of Tasker type 1 |
| slab.tasker MgO(111) | PASS | MgO(111) is of Tasker type 3 |
| slab.tasker TiO2(110) | PASS | TiO2(110) is of Tasker type 2 |
| dangling.tio2_110 | PASS | TiO2(110): one bond missing at the bridging O, one at the five-fold Ti |
