# Connected paths and structure matching

All checks passed: **yes**.

## The two chains

| search | bands | minima | saddles | steps | barrier_eV | force_calls |
|---|---|---|---|---|---|---|
| first chain | 1 | 3 | 2 | 2 | 0.907 | 1106 |
| lower_routes=True | 8 | 5 | 5 | 3 | 0.631 | 5945 |

Flooding a grid of the surface gives -0.5605 eV for the lowest pass; the highest saddle of the chain is at -0.5606 eV.

## Steps of the lowest chain

| step | initial | saddle | final | forward_barrier_eV | reverse_barrier_eV | reaction_energy_eV |
|---|---|---|---|---|---|---|
| 0 | 0 | 4 | 3 | 0.516 | 0.236 | 0.280 |
| 1 | 3 | 2 | 4 | 0.351 | 0.251 | 0.100 |
| 2 | 4 | 3 | 1 | 0.205 | 0.484 | -0.279 |

## One structure or two

| pair | matched | rmsd_A | largest_displacement_A | reason |
|---|---|---|---|---|
| moved by a surface vector | yes | 1.71e-15 | 2.97e-15 | - |
| turned by 120° | yes | 2.14e-15 | 4.45e-15 | - |
| shifted and wrapped | yes | 1.53e-15 | 2.65e-15 | - |
| renumbered and moved | yes | 8.40e-16 | 1.60e-15 | - |
| CHFClBr, mirror admitted | yes | 5.87e-16 | 9.02e-16 | - |
| CHFClBr, its mirror image | no | 1.248 | 2.245 | the atoms do not lie on each other (rmsd 1.25 A, farthest atom 2.24 A: H 1 of the first) |
| the other hollow | no | 0.373 | 1.372 | the atoms do not lie on each other (rmsd 0.373 A, farthest atom 1.37 A: O 27 of the first) |
| CO upside down | no | 0.304 | 1.286 | not the same bonds (C-Cu 3 and 0, Cu-O 0 and 3); the atoms do not lie on each other (rmsd 0.304 A, farthest atom 1.29 A: O 27 of the first) |

## Figures

![Left: the five wells (dark is deep), the minima (numbered) and saddles found, joined as each saddle descends. Right: energies along the first chain found and along the one with the lowest highest saddle.](figures/fig1_landscape_and_chain.png)

*Left: the five wells (dark is deep), the minima (numbered) and saddles found, joined as each saddle descends. Right: energies along the first chain found and along the one with the lowest highest saddle.*

![CO in a hollow of Cu(111) and a chiral molecule, each against a moved copy or another structure. Both limits have to hold, and the bonds to agree.](figures/fig2_structure_matching.png)

*CO in a hollow of Cu(111) and a chiral molecule, each against a moved copy or another structure. Both limits have to hold, and the bonds to agree.*

## Checks

| check | result | what |
|---|---|---|
| connected_path.endpoints_connected | PASS | a chain of saddles joins the endpoints |
| connected_path.saddles_first_order | PASS | every saddle on the chain has exactly one imaginary mode |
| connected_path.intermediate_below_endpoints | INFO | intermediates lower than both endpoints are named |
| connected_path.lowest_not_guaranteed | INFO | the chain is the lowest among the minima found |
| chain.lowest_pass | PASS | the highest saddle of the chain is the lowest pass that flooding a grid finds |
| chain.lower_than_direct | PASS | asking for lower routes leaves the first one found |
| match.0 | PASS | moved by a surface vector: one structure |
| match.1 | PASS | turned by 120°: one structure |
| match.2 | PASS | shifted and wrapped: one structure |
| match.3 | PASS | renumbered and moved: one structure |
| match.4 | PASS | CHFClBr, mirror admitted: one structure |
| match.5 | PASS | CHFClBr, its mirror image: two structures |
| match.6 | PASS | the other hollow: two structures |
| match.7 | PASS | CO upside down: two structures |
