# Benchmark systems

Systems whose right answer is known before the code runs, in three tiers by
where that answer comes from.  An expected value is derived or taken from a
source, never copied from the output of the code.

| Tier | Answer from | Run |
|---|---|---|
| 1 | symmetry and counting | every test run |
| 2 | an analytic potential, or an exhaustive search | every test run |
| 3 | the same potential converged further, then DFT or experiment | by hand, recorded in `CASE_LOG.md` |

## Tier 1: distinct sites of a surface

`tests/surfaces/surface_cases.py` holds the table, with the reason for each
number; `tests/surfaces/test_surface_benchmark.py` runs it.

Counts per smallest surface cell, one number per symmetry orbit:

| Metal surface | Tops | Bridges | Hollows |
|---|---|---|---|
| fcc(111), hcp(0001), bcc(111) | 1 | 3 | 1, 1 |
| fcc(100), bcc(100) | 1 | 2 | 1 |
| fcc(110) | 1 | 1, 1 | 1 |
| fcc(211) | 1, 1, 1 | 1, 1, 1, 1, 2, 2 | 1, 1, 1, 1, 1 |
| fcc(311) | 1, 1 | 1, 1, 1, 2 | 1, 1, 1 |
| fcc(531) | 1 x 3 | 1 x 6 (2) | 1 x 5 |
| fcc(321) | 1 x 4 | 1 x 9 (2) | 1 x 7 |
| fcc(111) p(3x3), one atom missing | 1, 1, 6 | 3, 3, 3, 6, 6 | 1, 3, 3, 3, 3 |
| bcc(110) | 1 | 1, 2 | 2 |
| Cu3Au(111) | 1, 3 | 3, 3, 6 | 1, 1, 3, 3 |

Tops, bridges and hollows are the corners, edges and faces of a tiling that
repeats in the plane, so tops - bridges + hollows = 0.  The test checks the
table itself by this.  In brackets: edges whose middle is a hollow, counted
in the sum; half a square of (100) beside a rectangle of (110) has its center
there.

| Covalent surface | Dangling bonds |
|---|---|
| Si(100) 1x1 | Si 2 |
| Si(100) p(2x1), symmetric dimers | Si 2 |
| Si(100) p(2x1), buckled | Si 1, 1 |
| Si(100) p(2x2) | Si 2, 2 |
| Si(100) c(4x2), cell of four dimers | Si 4, 4 |
| Si(111) 1x1 | Si 1 |
| InAs(110), ideal and relaxed | In 1, As 1 |
| GaAs(111)A, (111)B | Ga 1; As 1 |
| ZnO(10-10) | Zn 1, O 1 |
| rutile TiO2(110) | Ti 1 (five of six O), O 1 (bridging) |
| MgO(100) | Mg 1, O 1 |
| Al2O3(0001), Al outermost | Al 3, O 3 |

The oxides are given the numbers of neighbors of their crystals (Ti 6, O 3; Mg
6, O 6; Al 6, O 4).  TiO2(110) with one water split per cell has two O-H, one
on a single Ti and one bridging two, told apart by symmetry.

Every surface is run again in a 2x2 cell, with its atoms renumbered, turned,
moved in its cell, on long skewed cell vectors and with coordinates rounded to
1e-4 A.  A 2x1 cell is not in
the list: it lowers the symmetry of a (111) surface itself, and its bridges
are rightly two orbits.

An atom placed on each metal site is no closer to any slab atom than a bond.

Not covered yet: Si(111)-7x7, reconstructed oxides.

### Terminations of a slab

`tests/surfaces/test_slabs.py`.  Expected from the stacking of the crystal: its
planes, their formal charges, and where cutting costs the fewest bonds.  The area
of the surface cell is compared with its formula, *a*²/4 √(h²+k²+l²) for fcc with
all indices odd and twice that otherwise.  "Type" is Tasker's: 1 neutral planes, 2
charged planes without a dipole, 3 with one.

| Crystal | Plane | Terminations: outermost plane, type |
|---|---|---|
| Cu | (111), (100), (110), (211), (531) | 1 each |
| Fe | (110) | 1 |
| Ru | (0001) | 1 |
| Si | (111) | 2: one bond cut per atom, or three |
| Si | (100) | 1 |
| GaAs | (110) | GaAs, 1 |
| GaAs | (111), (100) | Ga, 3; As, 3 |
| MgO | (100) | MgO, 1 |
| MgO | (111) | Mg, 3; O, 3 |
| TiO2 | (110) | O, 2; O, 3; TiO, 3 |
| Al2O3 | (0001) | Al, 2; Al, 3; O, 3 |

The same slabs come out of a supercell on other vectors, turned, renumbered and
with its origin moved.

### Several adsorbates in one cell

`tests/surfaces/test_coverage.py`, tops only; the multiplicities add up to the
number of ways to choose the sites.

| Cell | Adsorbates | Multiplicities | Sum |
|---|---|---|---|
| fcc(100) 2x2 | 2 | 2, 4 | 6 |
| fcc(111) 2x2 | 2 | 6 | 6 |
| fcc(100) 2x2 | 3; 4 | 4; 1 | 4; 1 |
| fcc(100) 3x3 | 2 | 18, 18 | 36 |
| fcc(111) 3x3 | 2 | 9, 27 | 36 |
| fcc(100) 2x2 | 1 + 1 unlike | 4, 8 | 12 |
| fcc(111) 2x2 | 1 + 1 unlike | 12 | 12 |

With bridges and hollows the orbits are compared with those of a list of every
arrangement.  A molecule held by two atoms is compared with every pair of sites
tried in turn (`tests/surfaces/test_bidentate.py`).

### Coordination numbers

`tests/surfaces/test_coordination.py`.  GCN(i) is the sum of CN(j) over the
neighbors j of i, divided by 12 (doi:10.1126/science.aab3501); for a bridge or a
hollow over the union of their neighbors, divided by 18, 22 or 26.  Expected
values are counted on the fcc lattice cut by a plane, in integers.

| Outermost atom of | CN | GCN |
|---|---|---|
| fcc(111) | 9 | 7.500 |
| fcc(100) | 8 | 6.667 |
| fcc(110) | 7 | 5.833 |
| fcc(211) | 7 | 5.500 |
| fcc(311) | 7 | 5.667 |
| fcc(531) | 6 | 4.917 |
| fcc(321) | 6 | 4.833 |

fcc(111): bridge 7.333, fcc hollow 6.955, hcp hollow 7.500.  Every exposed atom of
(311), (321), (531) and (210) is compared, not only the outermost.

### Metal-metal bonds

`tests/graphs/test_metal_bonds.py`: none in Zr2(mu-Cl)2, Al2(mu-OCH3)2, Ti-O-Ti,
TiO2(110), MgO(100), Al2O3(0001); one in Cu2, Pt2, Mn2(CO)10, Re2Cl8 and
Fe2(CO)9; and on the 13 metal surfaces above, all of the clean slab's, with O on
one or on every bridge or hollow of an orbit.  The complexes are the metals and
the atoms bonded to them, at the distances of their crystals.

### One structure or two

`tests/surfaces/test_structure_matcher.py`: a slab with a molecule renumbered,
wrapped, moved, turned and on other cell vectors is itself to 1e-10 A; the four
sites of fcc(111) are four structures; faces of a slab are not exchanged; isomers,
rotamers and the two hands of CHFClBr are told apart.

## Tier 2: answers from a potential or an exhaustive search

**Adatoms on fcc(100), EMT** (`tests/atoms/test_adatom_benchmark.py`).  At
these saddles the structure has a mirror plane, and a plain minimizer started
on it cannot leave it: it ends at the saddle, without any saddle search.
Barriers in eV, on a 3x3 cell of three layers with the lowest held:

| Metal | Hop | Exchange |
|---|---|---|
| Al | 0.231 | 0.635 |
| Cu | 0.420 | 1.022 |
| Ag | 0.381 | 0.790 |
| Pt | 0.681 | 0.986 |

`minimum_energy_path` has to give each within 3 meV and every atom of the
saddle within 0.05 A.  These are properties of EMT and of this small cell, not
of the metals.

These and the stepped ones below, 17 in all, are also within the limits with
`refine="surrogate"` after a band of `NEBSettings(n_images=5, fmax=0.3, climb=False,
optimizer="lbfgs")`: 40 to 78 force calls for band and refinement, against a median of 225 for
a FIRE band as loose and `refine="eigenvector"`.  The order check and the descents come on top
of both.  How the refinement grows with the atoms that move, for the exchange on Cu(100) in a
4x4 cell of five layers:

| Atoms that move | `"eigenvector"` | `"surrogate"` |
|---|---|---|
| 17 | 111 | 31 |
| 33 | 204 | 37 |
| 49 | 300 | 34 |

**Adatoms on stepped surfaces, EMT** (`tests/atoms/test_stepped_adatom_benchmark.py`).
Hops as above, at the symmetric structure, unless that is a minimum: the two
atoms side by side in the exchange on (110), and the adatom half way along the
step of Ag and Pt(211).  The saddle before it is then that of ASE's own
climbing band, run to 0.003 eV/A.  Barriers in eV:

| Process | Metal | Reference | `minimum_energy_path` |
|---|---|---|---|
| fcc(211), hop along the foot of the step | Al | 0.114 | 0.115 |
| | Cu | 0.2305 | 0.2309 |
| | Ag, to the rest half way (0.2306) | 0.2318 | 0.2319 |
| | Pt, to the rest half way (0.4446) | 0.4494 | 0.4493 |
| fcc(110), hop along the rows | Cu | 0.8326 | 0.8327 |
| | Pt | 0.9665 | 0.9665 |
| fcc(110), exchange, to the pair | Cu | 0.4038 | 0.4039 |
| | Ag | 0.7453 | 0.7454 |
| | Al, refined to 0.001 eV/A | 0.1812 | 0.1812 |

The same limits, 3 meV and 0.05 A.  The Hessians of the last three saddles have
one negative eigenvalue, and steepest descents from them end at the minimum and
at the rest.  At the step the search between the outer minima gives one of two
mirror images and reports the rest between them.  On Al(110) the mode next to
the unstable one is very soft, 0.02 eV/A^2: at the usual convergence the energy
is right to 1 meV and the saddle 0.16 A off.

**Pyrolysis of silanes** (`tests/networks/test_silane_benchmark.py`).  The steps
found from the reactants alone, with `divalent=("Si",)`, against the reaction
types of M. T. Swihart and S. L. Girshick, J. Phys. Chem. B 103, 64 (1999),
table 3, which build on P. Ho, M. E. Coltrin and W. G. Breiland, J. Phys. Chem.
98, 10138 (1994).  Equivalent ways are counted by hand:

| Step | Ways forward | Ways back |
|---|---|---|
| SiH4 = SiH2 + H2 | 6 | 1 |
| Si2H6 = H3SiSiH + H2 | 6 | 1 |
| Si2H6 = SiH4 + SiH2 | 6 | 4 |
| Si3H8 = H3SiSiH + SiH4 | 4 | 4 |
| Si3H8 = Si2H6 + SiH2 | 7 | 6; 7 with the Si-Si bond |
| H3SiSiH = H2SiSiH2 | 3 | 4 |
| H3SiSiHSiH2 = H2SiSiH2 + SiH2 | found | found |
| cyclo-Si3H6 = H3SiSiH2SiH | 12 | 3 |

The families and `BondChange` both find all of them.  `BondChange` on Si2H6
reaches the 8 closed-shell states that two silicon and six hydrogen atoms can
have, counted by a search of its own, and no other; every step has its reverse.
Rates are not compared: that is tier 3, and needs barriers.

**Oxides by atomic layer deposition** (`tests/networks/test_oxide_ald_benchmark.py`).

| Half | Compared with | Found |
|---|---|---|
| Al(CH3)3, ozone, step by step | 17 steps from the calculations of M. Kayanuma et al., ACS Omega 6, 26282 (2021): O3 into Al-CH3, loss of O2, OCH3 to formate, bicarbonate, CO2, CO | all by `BondChange`, with the ways counted by hand |
| the same, overall | groups and gases seen by D. N. Goldstein et al., J. Phys. Chem. C 112, 19530 (2008) | OCH3, OCHO, OCO2H and OH after 1, 3, 4 and 2 O3; CH4, CO2 |
| Zr ethylmethylamide, ozone | gases seen with the Hf amide by M. Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010) | H2O, CO2, HN(CH3)C2H5; CH2O and CH3NO2 as well |
| both precursors on hydroxyls | R. Xu et al., Front. Chem. 10, 1035902 (2022), for Zr(N(CH3)2)4 | adduct, one by-product, a second with the metal on two O |
| water | the same | two amines for two H2O; Zr-O-Zr from amide and OH, or from two OH |

The metal halves are also built as structures on hydroxylated Al2O3(0001).

**Gas networks** (`tests/networks/test_network_benchmark.py`).  Sigma-bond
metathesis with water, against a search written for the test that shares no
code with the library; states and directed steps have to be the same, one to one:

| Start | Steps deep | States | Steps |
|---|---|---|---|
| TiCl4 + H2O | 4 | 3 | 3 |
| TiCl4 + 2 H2O | 4 | 6 | 10 |
| 2 TiCl4 + H2O | 3 | 4 | 5 |
| Al(CH3)3 + H2O | 4 | 6 | 10 |
| Al(CH3)3 + 2 H2O | 3 | 8 | 16 |
| CpZrCl3 + H2O | 3 | 22 | 61 |
| allyl-PdCl + H2O | 3 | 35 | 94 |

Elementary steps from valence alone have their own exhaustive search
(`tests/reactions/test_bond_changes.py`).

**Atom numbering** (`tests/paths/test_numbering_benchmark.py`).  Seven pairs of
structures of five complexes with amides, imides, a cyclopentadienyl,
amidinates and acetylacetonates, renumbered at random: only the bonds of the
step change, no atom goes through a metal or another ligand, and a molecule
that only turned moves no farther than the turn.

**Ligands that bridge two metals** (`tests/paths/test_bridging_ligands.py`).
[Al(CH3)2(OCH3)]2, renumbered at random and turned by 60 and 150 degrees about
three axes: every bond keeps its length to 1 %, and every distance from either
metal to 0.02 A.

**First images of a band** (`tests/paths/start_cases.py`, which prints this
table).  Bands of seven images to 0.05 eV/A.  The molecules have a force field
made from their graph, 4 eV deep for each bond; the adatom is EMT.  Contacts
and bonds of the start are relative, 1 being untouched:

| Path | Start | Closest contact | Shortest bond | Force calls | Bonds torn | Highest, eV |
|---|---|---|---|---|---|---|
| Ti(CH3)4 turned by 150 degrees | straight | 0.38 | 0.26 | 870 | 0 of 16 | 0.00 |
| Ti(CH3)4 turned by 150 degrees | IDPP | 1.26 | 0.96 | 555 | 0 of 16 | 0.00 |
| Ti(CH3)4 turned by 150 degrees | graph | 1.44 | 0.99 | 9 | 0 of 16 | 0.00 |
| two methyls of it turned by 120 | straight | 1.46 | 0.58 | 394 | 0 of 16 | 0.00 |
| two methyls of it turned by 120 | IDPP | 1.43 | 0.96 | 149 | 0 of 16 | 0.00 |
| two methyls of it turned by 120 | graph | 1.43 | 0.99 | 9 | 0 of 16 | 0.00 |
| two methyls of it exchanged | straight | 0.13 | 0.51 | 2613 | 0 of 16 | 3.04 |
| two methyls of it exchanged | IDPP | no images: atoms coincide | | | | |
| two methyls of it exchanged | graph | 0.84 | 0.99 | 989 | 0 of 16 | 3.04 |
| [Al(CH3)2(OCH3)]2 turned by 150 | straight | 0.38 | 0.26 | 1178 | 0 of 28 | 0.01 |
| [Al(CH3)2(OCH3)]2 turned by 150 | IDPP | 1.27 | 0.97 | 632 | 0 of 28 | 0.00 |
| [Al(CH3)2(OCH3)]2 turned by 150 | graph | 1.27 | 0.99 | 9 | 0 of 28 | 0.00 |
| Cu adatom on Cu(100), hop | straight | 0.85 | 1.00 | 72 | 0 of 0 | 0.43 |
| Cu adatom on Cu(100), hop | IDPP | 0.85 | 1.00 | 72 | 0 of 0 | 0.43 |
| Cu adatom on Cu(100), hop | graph | 0.85 | 1.00 | 72 | 0 of 0 | 0.43 |

Where ligands only turn, the start from the graph is the path: each image is
evaluated once.  The highest energy of an exchange is the same from both starts
that give one.  No band that was relaxed ended with a bond torn, whatever its
start; that is a property of this force field, whose bonds pull back.

## The same answer in another description

`tests/test_invariance.py` describes one system in another way, at random (six
seeds each), and asks for the same answer: other cell vectors of the same
lattice, atoms moved by lattice vectors, atoms renumbered, everything turned
and shifted.  Asked of the shortest image, superposition, the sites and
symmetry of a slab, a molecule made whole across the boundary, a network
and its state keys, and the first images of a band.

## Hessians, saddles and chains

| Question | Systems | Test |
|---|---|---|
| does a Hessian reduced by symmetry equal the full one | Morse clusters of T_d, O_h and D_3h symmetry; Cu on Cu(111) and (100), EMT | `tests/atoms/test_reduced_hessians.py`: 1e-4 meV |
| the rotational symmetry number | 13 point groups, linear ones among them | `tests/symmetry/test_molecules.py` |
| is it a first-order saddle | potentials of one atom, with the order read off the formula | `tests/atoms/test_saddle_order.py` |
| the lowest chain of saddles | random networks, against every chain | `tests/paths/test_connection.py` |
| a path over two and three intermediates | a tilted cosine: wells and saddles where sin(pi x) = -tilt / (pi h) | `tests/atoms/test_connected_path.py`: 1 meV |
| bonds and keys in any cell | six complexes, three cells | `tests/graphs/test_complexes_in_cells.py` |

## Tier 3: against the literature

`examples/literature`. The expected values are of papers, of the tests of another
program, or exact; none was made with srxnkit. `examples/_common/literature.py` says of
every source what was read of it: the paper, its abstract, or a document that quotes it.

### Without a potential, in the tests

| Question | Expected from | Agreement |
|---|---|---|
| polarity of ten terminations of MgO, TiO2, ZnO, GaAs | charges of the planes | all |
| tops, bridges, hollows on seven metal faces | multiplicities counted by hand; Euler's relation | all |
| unique sites of Pd3Cu(111), (211) | tests of CatKit | 2, 3, 4 and 32, all |
| unique sites of Pd3Cu(321) | tests of CatKit | 10, 28, 18 there, 8, 18, 14 here: CatKit counts atoms below the step as surface |
| generalized coordination of Pt | neighbors counted by hand | all |
| buried volume of PH3 without hydrogen | volume of a lens | 0.1 % or better |
| buried volume of PMe3, PEt3, PPh3, PtBu3 at 2.00 and 2.28 A, IMes, IPr | Clavier and Nolan 2010; review of 2017 | ten values, largest difference 1.3, mean 0.6, in percent of the sphere |
| 15 steps of Al(CH3)3 with O3 | Kayanuma et al. 2021 | 15 found |
| groups and gases of the same | infrared and mass spectra | all but C2H4, seen in small amounts |
| decomposition of -Ti(NMe2)3 and -Zr(NEtMe)3 | Rodriguez-Reyes and Teplyakov 2008; study of TEMAT 2006 | both close the ring; both can lose an imine, only the second MeN=CHMe |

### Steps without templates

Published structures of CH3SiCl3 and NH3 on silicon nitride (Zenodo record 25610231), asked of
`families="bond_change"` with `touching` and `displace_groups`, one step from each; a step
counts when it is made with the atoms of the record.  Bonds only, no energy.

| Rules | Steps made |
|---|---|
| as they were before this system was looked at | 6 of 12 |
| after `touching` was mended on this system | 9 of 12 |

The first number says what to expect of a system the rules have not seen; the second is no
test, since the rule was changed with the answers known.  What is missing and why:
[CASE_LOG.md](CASE_LOG.md), C33.

### Barriers

| Set | Published | Example |
|---|---|---|
| H2 + Cu(111), CH4 + Pt(111), CH4 + Ni(111), N2 + Ru(0001) | SBH17, 2023 | `literature/metal_surface_barriers` |
| Al(CH3)3 + OH, H2O + AlCH3, aminosilane + Si-OH, SiH4 and Si2H6 + Si(100) | seven values or ranges of five sources; none for Si2H6 or for H2 from the aminosilane | `literature/deposition_barriers` |

Computed on a workstation with 7net (`computed.json` of each example), in eV:

| Step | Potential | Computed | Published | Difference |
|---|---|---|---|---|
| H2 + Cu(111) | omni | 0.44 | 0.63 | -0.19 |
| CH4 + Pt(111) | omni | 0.90 | 0.82 | +0.09 |
| CH4 + Ni(111) | omni | 1.08 | 1.02 | +0.07 |
| N2 + Ru(0001) | omni | 1.50 | 1.84 | -0.34 |
| Al(CH3)3 + Al-OH, loss of CH4 | omni | 0.23 | 0.52 to 0.91 | 0.29 below |
| H2O + Al-CH3, loss of CH4 | omni | 0.41 | 0.52 to 0.91 | 0.11 below |
| aminosilane + Si-OH, loss of the amine | omni | 0.37 (0.45 from a lower complex) | 0.38 | -0.01 (+0.07) |
| the same, loss of H2 | omni | 1.36 | none | |
| SiH4 on one dimer of Si(100) | nano | 0.10 | 0.32 | -0.22 |
| SiH4 across two dimers | nano | 0.07 | 0.62 | -0.55 |

Every saddle here has one imaginary mode and leads to the whole molecule on one side and to
the broken bond on the other. The differences measure the potential and the model together,
not the search. The saddle found for Si2H6 leads to the product both ways and is left out.

**Three barriers of this table are not trusted** by the rule that both descents reach the two
ends given: CH4 + Ni(111) and the loss of the amine reach one, N2 + Ru(0001) none. They were
stored as `trusted: true`, when a missed end was only a warning; `computed.json` now has what
the `reached` stored with them says, and its energies are as they were. The READMEs of `literature/metal_surface_barriers`
and `literature/deposition_barriers` say where the descents went.

The tests run only the first stage of these two: the ends, the first images and the
published saddles as structures. The barriers need a potential that CI does not have.

## Still planned

| Phase | System |
|---|---|
| gas | HCN to HNC, SiH4 to SiH2 + H2, TMA + H2O to CH4 |
| surface | H2O and NH3 on Si(100), CpZr(NMe2)3 on SiO2 (C09) |
