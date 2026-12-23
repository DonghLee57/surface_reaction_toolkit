# A half-reaction network from a slab and a molecule

Diisopropylaminosilane (DIPAS), H3Si-N(iPr)2, on beta-cristobalite(111) with
every surface O capped by H: 16 silanols in a 2x2 cell of 20.3 A, the lower
half held. `half_reaction_network` finds the states two steps from the clean
surface, one per set of placements the slab's symmetry makes equivalent, and
`network_structures` builds each state's structure from its parent's. Nothing
is relaxed.

    python examples/half_reaction_network/run.py

Written to `runs/half_reaction_network/`: one structure per state
(`states/`, `states.extxyz`), the table of states (`states.md`), their
picture with the atoms whose bonds changed in color (`states.png`, the `plot`
extra), and `verification.md`.

## What is checked

* Every state conserves atoms.
* Every built structure has its state's bonds.
* The protonolysis product is reached: SiH3 on a surface O and
  diisopropylamine in the gas (on hydroxylated SiO2: RSC Adv. 7, 22672
  (2017)).

## Limits

* A hydrogen-bonded precursor, N...H-O, is not a state: the families of a
  precursor with a metal or metalloid center start from the Si-O adduct.
* The adduct's Si has five bonds; whether a relaxation keeps it is not asked
  here.
* The structures are starting guesses for a calculator, not minima.
  `structures/dipas.extxyz` is the lowest of three conformers, relaxed with
  SevenNet-Omni; the slab is not relaxed.
