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
| bcc(110) | 1 | 1, 2 | 2 |
| Cu3Au(111) | 1, 3 | 3, 3, 6 | 1, 1, 3, 3 |

Tops, bridges and hollows are the corners, edges and faces of a tiling that
repeats in the plane, so tops - bridges + hollows = 0.  The test checks the
table itself by this.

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

Every surface is run again in a 2x2 cell, with its atoms renumbered, turned,
moved in its cell and with coordinates rounded to 1e-4 A.  A 2x1 cell is not in
the list: it lowers the symmetry of a (111) surface itself, and its bridges
are rightly two orbits.

An atom placed on each metal site is no closer to any slab atom than a bond.

Not covered yet: TiO2(110) and other oxides with a transition metal,
hydroxylated oxides with more than one kind of O-H, Si(111)-7x7, kinked steps.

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

Elementary steps from valence alone have their own exhaustive search
(`tests/networks/test_bond_changes.py`).

**Atom numbering** (`tests/paths/test_numbering_benchmark.py`).  Seven pairs of
structures of five complexes with amides, imides, a cyclopentadienyl,
amidinates and acetylacetonates, renumbered at random: only the bonds of the
step change, no atom goes through a metal or another ligand, and a molecule
that only turned moves no farther than the turn.

Not covered yet: adatoms on stepped surfaces, networks with a pi-bound ligand
against a second search, ligands that bridge two metals.

## Tier 3: planned

| Phase | System |
|---|---|
| gas | HCN to HNC, SiH4 to SiH2 + H2, TMA + H2O to CH4 |
| surface | H2O and NH3 on Si(100), CH4 on Pt(111) (C02), DIPAS on SiO2 (C01), CpZr(NMe2)3 on SiO2 (C09) |
