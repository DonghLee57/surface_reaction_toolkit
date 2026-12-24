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

## Tier 2: planned

| What | System |
|---|---|
| saddles and paths | Mueller-Brown (in use), a proton between two atoms (in use), adatom hop and exchange on Cu(100) and Al(100) with EMT |
| reaction networks | AlH3 + H2O against an exhaustive search (in use), TMA, TiCl4 and CpZrCl3 with H2O |
| atom numbering | acetylacetonates, amidinates, cyclopentadienyls (`examples/ligand_images`) |

## Tier 3: planned

| Phase | System |
|---|---|
| gas | HCN to HNC, SiH4 to SiH2 + H2, TMA + H2O to CH4 |
| surface | H2O and NH3 on Si(100), CH4 on Pt(111) (C02), DIPAS on SiO2 (C01), CpZr(NMe2)3 on SiO2 (C09) |
