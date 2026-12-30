# Buried volumes of known ligands, and silanes whole and as fragments

The percentage of a sphere about a metal that a ligand fills, for five phosphines and two
carbenes, beside the published numbers; and how much room three silanes need whole and as
the silyl group they leave on a surface.

<!-- results: fig1_sambvca_parity_and_quadrants; Buried volume, %; ligand, distance_A, percent_buried, published, difference -->
## Result

![Sphere of 3.5 Å, radii of Bondi times 1.17, no hydrogen. The band is the spread of published numbers for one ligand in different structures.](results/figures/fig1_sambvca_parity_and_quadrants.png)

*Sphere of 3.5 Å, radii of Bondi times 1.17, no hydrogen. The band is the spread of published numbers for one ligand in different structures.*

**Buried volume, %**

| ligand | distance_A | percent_buried | published | difference |
| --- | --- | --- | --- | --- |
| PH3 | 2.000 | 19.539 | - | - |
| PH3 | 2.280 | 17.637 | - | - |
| PMe3 | 2.000 | 27.096 | 27.300 | -0.204 |
| PMe3 | 2.280 | 23.092 | 23.300 | -0.208 |
| PEt3 | 2.000 | 32.530 | 31.700 | 0.830 |
| PEt3 | 2.280 | 27.838 | 27.100 | 0.738 |
| PPh3 | 2.000 | 36.168 | 34.800 | 1.368 |
| PPh3 | 2.280 | 31.101 | 29.900 | 1.201 |
| PtBu3 | 2.000 | 44.282 | 43.900 | 0.382 |
| PtBu3 | 2.280 | 38.495 | 38.100 | 0.395 |
| IMes | 2.000 | 36.783 | 36.500 | 0.283 |
| IMes | 2.280 | 31.704 | - | - |
| IPr | 2.000 | 45.227 | 45.400 | -0.173 |
| IPr | 2.280 | 39.703 | - | - |

No published number was found for PH3, nor for the carbenes at 2.28 A.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## Where the expected values come from

| Quantity | Source |
|---|---|
| PMe3, PEt3, PPh3, PtBu3 in [AuCl(L)], metal at 2.00 and 2.28 A | Clavier and Nolan, Chem. Commun. 46, 841 (2010), as quoted in course notes; the article itself was not read |
| IMes 36.5, IPr 45.4 at 2.00 A | feature article of the group of Nolan, Chem. Commun. (2017) |
| allowed difference, 1.4 | the spread that article gives for IPr between structures, fixed before the comparison |
| PH3 | exact: without hydrogen it is one sphere, and two spheres overlap in a lens |
| radius of one atom beside another | exact: its own radius |

Published numbers use a sphere of 3.5 A, the radii of Bondi times 1.17 and no hydrogen.
All ten agree within 1.35, on average 0.6. PPh3 differs most, by 1.3 and 1.2: its number
depends on how the rings are turned, and the published structure was not at hand to see
whether that is the reason. No published number was found for PH3, and none for the carbenes at 2.28 A.

## Structures

`ligands.extxyz` holds the gold complexes and the silanes. `make_ligands.py` made them:
eight conformers by distance geometry, relaxed with SevenNet (nano, then omni with its
molecular training set) to 0.05 eV/A; the lowest is used. A second conformer within reach
is kept where there is one, and the table shows its volume. The script needs `rdkit` and
SevenNet, the example does not.

## Silanes

DMATMS and HMDS leave the same -SiMe3, DIPAS leaves -SiH3. The effective radius is that of
the hard disk with the same second virial coefficient (`B2 = 2 pi R^2`). Kim, Han and Kang
(arXiv:2610.22911) state that inhibitors with the same fragment cover a surface differently
because whole molecules need different room; they give no radius. So only the statement is
checked: the fragments of DMATMS and HMDS are equal, the molecules are not. The whole
molecule stands on its nitrogen, the fragment on its silicon, both tilt by up to 15
degrees; these are choices, and the radii move with them.

## Functions

| What | Function |
|---|---|
| buried volume and its quarters | `srxnkit.surfaces.buried_volume` |
| effective radius, orientations with room | `srxnkit.surfaces.pairwise_exclusion_radius` |
| shadow on the surface | `srxnkit.surfaces.adsorption_footprint` |

## Run

    python examples/lit_02_sambvca_and_asd_sterics/run.py [--out DIR] [--quick]
