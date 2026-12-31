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

    python examples/studies/ligand_images/compare.py              # table and review page
    python examples/studies/ligand_images/compare.py --energies --band 40
    python examples/studies/ligand_images/sweep.py zr_cp_nme2_3   # random turns

`runs/ligand_images/review.html` plays any two combinations side by side.

## Result

![Which starts are sound, for each complex, numbering and way of making images](results/figures/fig1_sound_starts.png)

*Green: a sound start. "torn": the bonds the numbering tears. "no": no bond torn, but an atom
comes too near to the metal or to another, or a bond is stretched or squeezed too far.*

| Sound starts, images made | numbered as given | by element | by fragment | by path |
|---|---|---|---|---|
| straight | 0 of 8 | 0 of 7 | 3 of 7 | 3 of 8 |
| IDPP | 0 of 8 | 0 of 7 | 3 of 7 | 6 of 8 |
| ligands | 0 of 8 | 1 of 7 | 4 of 7 | 8 of 8 |

Numbered by path and with ligands that go around the metal, 8 of 8 are sound. Not every
numbering applies where the atoms are asked for as they are. Run on 2026-12-30, without energies.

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
