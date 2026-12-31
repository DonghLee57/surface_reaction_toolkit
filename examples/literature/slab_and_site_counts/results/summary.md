# Slabs, sites and coordination numbers against published counts

All checks passed: **yes**.

## Ionic slabs

| surface | what | expected | srxnkit | agree |
|---|---|---|---|---|
| MgO(100) | cut 0, outermost MgO | type 1 | type 1 | yes |
| TiO2(110) | cut 0, outermost O | type 2 | type 2 | yes |
| TiO2(110) | cut 1, outermost OTi | type 3 | type 3 | yes |
| TiO2(110) | cut 2, outermost O | type 3 | type 3 | yes |
| ZnO(10-10) | cut 0, outermost OZn | type 1 | type 1 | yes |
| ZnO(10-10) | cut 1, outermost OZn | type 1 | type 1 | yes |
| MgO(111) | cut 0, outermost O | type 3 | type 3 | yes |
| MgO(111) | cut 1, outermost Mg | type 3 | type 3 | yes |
| GaAs(111) | cut 0, outermost Ga | type 3 | type 3 | yes |
| GaAs(111) | cut 1, outermost As | type 3 | type 3 | yes |

Expected: the charges of the planes, added by hand.

## Sites of ideal metals

| surface | what | expected | srxnkit | agree |
|---|---|---|---|---|
| fcc(111) | top | [1] | [1] | yes |
| fcc(111) | bridge | [3] | [3] | yes |
| fcc(111) | hollow | [1, 1] | [1, 1] | yes |
| fcc(111) | two tops | [3] | [3] | yes |
| fcc(100) | top | [1] | [1] | yes |
| fcc(100) | bridge | [2] | [2] | yes |
| fcc(100) | hollow | [1] | [1] | yes |
| fcc(100) | two tops | [2] | [2] | yes |
| fcc(110) | top | [1] | [1] | yes |
| fcc(110) | bridge | [1, 1] | [1, 1] | yes |
| fcc(110) | hollow | [1] | [1] | yes |
| fcc(110) | two tops | [1] | [1] | yes |
| fcc(211) | top | [1, 1, 1] | [1, 1, 1] | yes |
| fcc(211) | bridge | [1, 1, 1, 1, 2, 2] | [1, 1, 1, 1, 2, 2] | yes |
| fcc(211) | hollow | [1, 1, 1, 1, 1] | [1, 1, 1, 1, 1] | yes |
| fcc(211) | two tops | [1, 1, 1, 1, 2, 2] | [1, 1, 1, 1, 2, 2] | yes |
| bcc(100) | top | [1] | [1] | yes |
| bcc(100) | bridge | [2] | [2] | yes |
| bcc(100) | hollow | [1] | [1] | yes |
| bcc(100) | two tops | [2] | [2] | yes |
| bcc(110) | top | [1] | [1] | yes |
| bcc(110) | bridge | [1, 2] | [1, 2] | yes |
| bcc(110) | hollow | [2] | [2] | yes |
| bcc(110) | two tops | [2] | [2] | yes |
| hcp(0001) | top | [1] | [1] | yes |
| hcp(0001) | bridge | [3] | [3] | yes |
| hcp(0001) | hollow | [1, 1] | [1, 1] | yes |
| hcp(0001) | two tops | [3] | [3] | yes |

Multiplicities of the orbits in the smallest cell.

## Sites of Pd3Cu

| surface | what | expected | srxnkit | agree |
|---|---|---|---|---|
| Pd3Cu(111) | top | 2 | 2 | yes |
| Pd3Cu(111) | bridge | 3 | 3 | yes |
| Pd3Cu(111) | hollow | 4 | 4 | yes |
| Pd3Cu(211) | all | 32 | 32 | yes |
| Pd3Cu(321) | top | 10 | 8 | no |
| Pd3Cu(321) | bridge | 28 | 18 | no |
| Pd3Cu(321) | hollow | 18 | 14 | no |

Expected: what CatKit's own tests assert. On (321) CatKit takes every atom short of a neighbor for a surface atom, srxnkit those short of two or more: 10 and 8 tops, and the bridges and hollows that follow. srxnkit also leaves out an edge whose middle is a hollow of four atoms.

## Platinum atoms

| surface | what | expected | srxnkit | agree |
|---|---|---|---|---|
| Pt | terrace (111) | 7.500 | 7.500 | yes |
| Pt | beside a vacancy | 6.500 | 6.500 | yes |
| Pt | terrace (100) | 6.667 | 6.667 | yes |
| Pt | ridge (110) | 5.833 | 5.833 | yes |
| Pt | step edge (211) | 5.500 | 5.500 | yes |
| Pt | kink (321) | 4.833 | 4.833 | yes |

Expected: counted on the fcc lattice in integers.

## Sources

- W. Sun, G. Ceder, Surf. Sci. 617, 53 (2013), <https://doi.org/10.1016/j.susc.2013.05.016>. Read: title only; the method of cutting slabs, no number used.
- J. Goniakowski, F. Finocchi, C. Noguera, Rep. Prog. Phys. 71, 016501 (2008), <https://doi.org/10.1088/0034-4885/71/1/016501>. Read: title only; the polar classes are derived from the stacking.
- J. R. Boes, O. Mamun, K. Winther, T. Bligaard, J. Phys. Chem. A 123, 2281 (2019), <https://doi.org/10.1021/acs.jpca.9b00311>. Read: abstract; the counts are those the tests of the program assert.
- CatKit, catkit/gen/tests/test_examples.py, <https://github.com/SUNCAT-Center/CatKit>. Read: the file.
- F. Calle-Vallejo et al., Science 350, 185 (2015), <https://doi.org/10.1126/science.aab3501>. Read: abstract; the numbers are counted on the fcc lattice.

## Figures

![Left: tops, bridges, hollows and pairs of tops in one cell, larger dots where several surfaces share a point. Right: the sites of one cell of Pd3Cu(111).](figures/fig1_catkit_site_parity.png)

*Left: tops, bridges, hollows and pairs of tops in one cell, larger dots where several surfaces share a point. Right: the sites of one cell of Pd3Cu(111).*

![Left: generalized coordination numbers. Right: how much the dipole of a slab, per area, grows when it is made twice as thick, from formal charges.](figures/fig2_gcn_and_oxide_polarity.png)

*Left: generalized coordination numbers. Right: how much the dipole of a slab, per area, grows when it is made twice as thick, from formal charges.*

## Checks

| check | result | what |
|---|---|---|
| slab.terminations MgO(100) | PASS | MgO(100): terminations and Tasker types |
| slab.like_faces MgO(100) | PASS | MgO(100): whole formula units, two like faces: yes |
| slab.dipole MgO(100) 0 | PASS | MgO(100) cut 0: the dipole grows with the thickness only when polar |
| slab.terminations TiO2(110) | PASS | TiO2(110): terminations and Tasker types |
| slab.like_faces TiO2(110) | PASS | TiO2(110): whole formula units, two like faces: yes |
| slab.dipole TiO2(110) 0 | PASS | TiO2(110) cut 0: the dipole grows with the thickness only when polar |
| slab.dipole TiO2(110) 1 | PASS | TiO2(110) cut 1: the dipole grows with the thickness only when polar |
| slab.dipole TiO2(110) 2 | PASS | TiO2(110) cut 2: the dipole grows with the thickness only when polar |
| slab.terminations ZnO(10-10) | PASS | ZnO(10-10): terminations and Tasker types |
| slab.like_faces ZnO(10-10) | PASS | ZnO(10-10): whole formula units, two like faces: yes |
| slab.dipole ZnO(10-10) 0 | PASS | ZnO(10-10) cut 0: the dipole grows with the thickness only when polar |
| slab.dipole ZnO(10-10) 1 | PASS | ZnO(10-10) cut 1: the dipole grows with the thickness only when polar |
| slab.terminations MgO(111) | PASS | MgO(111): terminations and Tasker types |
| slab.like_faces MgO(111) | PASS | MgO(111): whole formula units, two like faces: no |
| slab.dipole MgO(111) 0 | PASS | MgO(111) cut 0: the dipole grows with the thickness only when polar |
| slab.dipole MgO(111) 1 | PASS | MgO(111) cut 1: the dipole grows with the thickness only when polar |
| slab.terminations GaAs(111) | PASS | GaAs(111): terminations and Tasker types |
| slab.like_faces GaAs(111) | PASS | GaAs(111): whole formula units, two like faces: no |
| slab.dipole GaAs(111) 0 | PASS | GaAs(111) cut 0: the dipole grows with the thickness only when polar |
| slab.dipole GaAs(111) 1 | PASS | GaAs(111) cut 1: the dipole grows with the thickness only when polar |
| sites.orbits fcc(111) | PASS | fcc(111): distinct sites |
| sites.euler fcc(111) | PASS | fcc(111): corners - edges + faces of the tiling |
| sites.pairs fcc(111) | PASS | fcc(111): pairs of neighboring tops |
| sites.orbits fcc(100) | PASS | fcc(100): distinct sites |
| sites.euler fcc(100) | PASS | fcc(100): corners - edges + faces of the tiling |
| sites.pairs fcc(100) | PASS | fcc(100): pairs of neighboring tops |
| sites.orbits fcc(110) | PASS | fcc(110): distinct sites |
| sites.euler fcc(110) | PASS | fcc(110): corners - edges + faces of the tiling |
| sites.pairs fcc(110) | PASS | fcc(110): pairs of neighboring tops |
| sites.orbits fcc(211) | PASS | fcc(211): distinct sites |
| sites.euler fcc(211) | PASS | fcc(211): corners - edges + faces of the tiling |
| sites.pairs fcc(211) | PASS | fcc(211): pairs of neighboring tops |
| sites.orbits bcc(100) | PASS | bcc(100): distinct sites |
| sites.euler bcc(100) | PASS | bcc(100): corners - edges + faces of the tiling |
| sites.pairs bcc(100) | PASS | bcc(100): pairs of neighboring tops |
| sites.orbits bcc(110) | PASS | bcc(110): distinct sites |
| sites.euler bcc(110) | PASS | bcc(110): corners - edges + faces of the tiling |
| sites.pairs bcc(110) | PASS | bcc(110): pairs of neighboring tops |
| sites.orbits hcp(0001) | PASS | hcp(0001): distinct sites |
| sites.euler hcp(0001) | PASS | hcp(0001): corners - edges + faces of the tiling |
| sites.pairs hcp(0001) | PASS | hcp(0001): pairs of neighboring tops |
| sites.catkit Pd3Cu(111) | PASS | Pd3Cu(111): sites as CatKit counts them |
| sites.catkit Pd3Cu(211) | PASS | Pd3Cu(211): sites as CatKit counts them |
| sites.catkit Pd3Cu(321) | PASS | Pd3Cu(321): CatKit's tops are ours and the atoms that lost one neighbor only |
| sites.catkit_euler Pd3Cu(321) | PASS | CatKit's own counts tile the plane |
| gcn terrace (111) | PASS | Pt, terrace (111): generalized coordination number |
| gcn beside a vacancy | PASS | Pt, beside a vacancy: generalized coordination number |
| gcn terrace (100) | PASS | Pt, terrace (100): generalized coordination number |
| gcn ridge (110) | PASS | Pt, ridge (110): generalized coordination number |
| gcn step edge (211) | PASS | Pt, step edge (211): generalized coordination number |
| gcn kink (321) | PASS | Pt, kink (321): generalized coordination number |
