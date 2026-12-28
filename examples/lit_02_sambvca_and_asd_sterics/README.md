# Buried volumes of known ligands, and silanes whole and as fragments

The percentage of a sphere about a metal that a ligand fills, for five phosphines and two
carbenes, beside the published numbers; and how much room three silanes need whole and as
the silyl group they leave on a surface.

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
