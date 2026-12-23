# Ligands and the metal they are on: images for a band

Two structures of one complex are to be joined by a band. Interpolated atom by
atom, a ligand that ends on the other side of its metal is drawn through it;
and whether it ends there depends on how the atoms of the two structures are
numbered. These examples put every numbering together with every way of making
images, so that the two causes can be told apart.

| Case | What it asks |
|---|---|
| Ti(NMe2)4, turned | four equal ligands: 24 ways to pair them |
| Mo(NtBu)2(NMe2)2, turned by 180 degrees | two kinds of ligand, one of them bulky |
| CpZr(NMe2)3, turned | a ring bound by five atoms, all of which stay bound |
| Co(amidinate)2, turned by 180 degrees | two chelates |
| Al(acac)3, turned | three chelates around a chiral center |
| Ti(NMe2)4, two ligands exchanged | asked for: two ligands trade places without meeting |
| Al(acac)3, to its mirror image | three chelates twist past each other |
| Ti(NMe2)4 on a silanol | an amine is released and leaves past the metal |

    python examples/ligand_images/compare.py              # table and review page
    python examples/ligand_images/compare.py --energies --band 40
    python examples/ligand_images/sweep.py zr_cp_nme2_3   # random turns

`runs/ligand_images/review.html` plays any two combinations side by side.

## What is measured

A start is *sound* when no atom comes nearer to the metal than 0.85 of a bond,
no two atoms come within 0.6 of the distance they should keep, every kept bond
stays between 0.75 and 1.25 of its length, and the numbering tears no bond.
Atoms are followed between the images too: a crossing may fall between two.

## Limits

* The images are geometry only. A sound start can still lie on a high path.
* The structures come from an interatomic potential and are shapes to test
  geometry with, not reference structures.
* A ligand that bridges two metals is moved as a free piece.
