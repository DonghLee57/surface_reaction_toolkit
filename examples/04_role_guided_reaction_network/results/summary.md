# A reaction network guided by the roles of atoms

All checks passed: **yes**.

## Without and with roles

| precursor | roles | states | inhibitor_changed | seconds |
|---|---|---|---|---|
| TiCl4 | without | 376 | 118 | 2.257 |
| TiCl4 | with | 58 | 0 | 0.063 |
| Al(CH3)3 | without | 459 | 107 | 2.096 |
| Al(CH3)3 | with | 74 | 0 | 0.211 |

Without roles the first such step gives the verdict `roles.inhibitor_intact`: **FAIL**, broken: O14-C15; formed: Pt4-C15.

## The network

| state | depth | gas | reached_by | ways |
|---|---|---|---|---|
| * | 0 | - | - | - |
| S1 | 1 | -1 Cl4Ti | molecular_adsorption | 3 |
| S2 | 2 | -1 Cl4Ti +1 ClH | ligand_exchange | 4 |
| S3 | 2 | -1 Cl4Ti +1 ClH | ligand_exchange | 4 |
| S4 | 2 | -1 Cl4Ti +1 ClH | ligand_exchange | 4 |
| S5 | 2 | -1 Cl4Ti | hydrogen_transfer | 1 |
| S6 | 2 | -1 Cl4Ti | hydrogen_transfer | 1 |
| S7 | 2 | -1 Cl4Ti | hydrogen_transfer | 1 |
| S8 | 2 | -1 Cl4Ti | hydrogen_transfer | 1 |

`*` is the start; `ways` counts the equivalent moves from one representative of the state before.

The routes as structural formulas: `routes.html`.

## Figures

![Every way to break and form up to two bonds, one step from the blocked surface, listed without and with the roles of its atoms.](figures/fig1_role_pruning.png)

*Every way to break and form up to two bonds, one step from the blocked surface, listed without and with the roles of its atoms.*

![Left: the surface from above, by role. Right: the network of TiCl4 on it, states that the symmetry of the surface makes alike drawn once; steps backward are not drawn.](figures/fig2_reaction_network.png)

*Left: the surface from above, by role. Right: the network of TiCl4 on it, states that the symmetry of the surface makes alike drawn once; steps backward are not drawn.*

## Checks

| check | result | what |
|---|---|---|
| roles.pruned TiCl4 | PASS | TiCl4: steps that change a bond of the inhibitor, none with roles |
| roles.nothing_lost TiCl4 | PASS | TiCl4: with roles every other step is still there |
| roles.pruned Al(CH3)3 | PASS | Al(CH3)3: steps that change a bond of the inhibitor, none with roles |
| roles.nothing_lost Al(CH3)3 | PASS | Al(CH3)3: with roles every other step is still there |
| structures.bonds | PASS | every structure has the bonds of its state |
| structures.inhibitor_intact | PASS | the inhibitor is whole and in its place in every structure |
| network.atom_balance | PASS | no step makes or loses an atom |
