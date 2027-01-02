# Case log: what failed, why, and what was changed

One section per system.  Every failure gets a number that is never reused, so
that code comments, tests and later cases can point to it.

How to add an entry:

- **Symptom**: what was seen, with the number that showed it.
- **Cause**: *found* (shown by a check) or *suspected* (say what would show it).
- **Change**: parameter `old -> new`, or the algorithm; and where.
- **Kept by**: the test or check that fails if it comes back, or "none".
- Values from a method that failed are marked *not a result* and never quoted
  as a barrier.

Status: `fixed`, `worked around` (not in the library), `open`.

## Rules learned so far

| Rule | From |
|---|---|
| A band's highest image is a barrier only if the breaking and the forming bond change gradually across it. Print both lengths for every image. | F09 |
| Do not start a saddle search from the top of a coarse band: resolve the jump first. | F08, F09 |
| A saddle counts when it has one negative curvature *and* its two descents reach the intended graphs. | F08 |
| Check bond lengths and handedness, not only the bond graph. | F04 |
| Before calling a bond broken, look at its length: a 1-3 pair can sit on the bond threshold. | F06 |
| Compare barriers of competing steps from one reference: the lowest reactant found, with the same potential. | F16 |
| When eigenvector following stalls with a flat energy, restart it with a fresh Hessian and the full trust radius. | F13 |
| A descent that ends at neither graph is relaxed further before it is called an intermediate. | F14 |
| A small potential may find the saddle; the barrier needs the saddle converged with the potential that is quoted. | F15 |
| On a metal, count an adsorbate's hold on the surface as one bond; choose its site afterwards. | F20 |
| Refine a band at its top. A bond that jumps elsewhere is an atom settling into its site. | F22 |
| Number the two ends by the shortest way around the metal, not by the least displacement, which can invert a methyl or a metal. | F26 |
| Judge a start between its images as well as at them, and by its worst moment. | F28 |

## C01. DIPAS on hydroxylated SiO2

Diisopropylaminosilane (25 atoms) on one isolated silanol of a 336-atom slab,
20.3 x 20.3 A.  Two steps compared: amine release
(`H-O + N-Si -> O-Si + H-N`) and H2 release (`H-O + H-Si -> O-Si + H-H`).

### Settings

| Item | Value |
|---|---|
| Potential | SevenNet nano 6.0 for searches; SevenNet omni (`mpa`) for the barriers |
| Free atoms | molecule, silanol H, slab atoms within 5 A of the reacting O (40 in all) |
| Ends | L-BFGS, step 0.1 A, fmax 0.04 eV/A |
| First band | 5 images, IDPP, k = 1 eV/A^2, climbing after 35 steps, up to 95 steps |
| Fine band | 5 images between the two images the H jumps across, k = 2 eV/A^2 |
| Saddle | eigenvector following from the full finite-difference Hessian, trust radius 0.06 A, fmax 0.03 eV/A |

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F01 | step enumeration | AlH3 + H2O: 22 steps found, 25 by exhaustive search | found: an O already bonded to a metal through a lone pair was refused a further covalent bond | valence counts bonds to non-metals and to metals separately | `test_every_step_of_an_exhaustive_search_is_found` | fixed |
| F02 | step enumeration | swapping like atoms between surface and molecule read as desorption | found: the held contact was dropped although the molecules were unchanged | such exchanges are skipped while a contact is held | `test_trading_like_atoms_does_not_undo_a_contact` | fixed |
| F03 | step enumeration | a molecule that isomerizes and leaves is recorded as plain desorption | found: gas species were told apart by formula only | gas species carry their bond graph (`reactions.gas_species`), which names them in states, ledgers and verdicts | `test_gas_species.py`: five pairs of isomers | fixed |
| F04 | reactant from product | Si-H 1.48 -> 1.66 A, Si-Cl 2.05 -> 2.23 A, yet accepted | found: started from the product, the Si settled with its neighbors on the wrong side; the check allowed 20 % on a bond | each molecule is laid over in its own shape before embedding; `sound()` also needs bond lengths within 5 % and no inverted center | `test_the_ends_differ_by_the_step_only` | fixed |
| F05 | product geometry | 6.9 eV/A on steps that make H2 | found: H-H set to twice the covalent radius, 0.62 A | H-H 0.62 -> 0.74 A; largest force over all 28 steps 6.9 -> 3.7 eV/A | `test_new_hydrogen_has_its_own_length` | fixed |
| F06 | product geometry | after relaxation the bond check reported a changed bond | found: Si-O-Si built at 104 deg put Si...Si (2.78 A) on the bond threshold; the Si-O bond itself was intact | smallest angle at O or N between heavy atoms 104 -> 125 deg (two neighbors), 110 deg (three) | `test_a_new_siloxane_bridge_is_open` | fixed |
| F07 | cost | embedding one pair took 1.5 s | found: minimum images computed pair by pair | one call per array; 3 times faster, positions equal to 1e-9 A | none | fixed |
| F08 | saddle search | the dimer converged for none of six bands; it ended 1.0 to 3.7 eV above the reactant (*not a result*) | suspected: the first direction came from images on either side of the H jump (F09), and soft modes took over; the same start was not retried with the dimer after F09 | dimer -> eigenvector following with the full Hessian, started from the fine band | descent both ways | worked around |
| F09 | first band | tops at 0.69 eV (amine) and 0.87 eV (H2) (*not a result*); O-H goes 0.98 -> 2.0 A between two neighboring images | found: 5 images over a path of which the H transfer is a small part | second band of 5 images between those two images | `paths.saddle_from_band.resolve_band`; `test_a_band_that_jumps_is_refined_until_it_does_not` | fixed |
| F10 | first band | one H2 path at 3.45 eV | found: O-H (2.27 A) and Si-H (2.20 A) both already broken while H-H is not formed | path dropped, other orientations used | none | worked around |
| F11 | cost | removing slab atoms far below the site to save time changed forces by 0.1 to 1.3 eV/A | found: the potential's reach exceeds the 5 to 11 A kept | full slab kept | none | not adopted |
| F12 | cost | a band step cost 7 force calls for 5 images | found: with one shared calculator, ASE recomputes both fixed ends at every step | `atoms.band_start.with_stored_ends` gives the ends stored energies: 7 -> 5 calls for 5 images; the library's own bands computed the ends once already, and take known ones as `ends` | `test_stored_ends_cost_no_force_calls_in_an_ase_band`, `test_a_band_step_costs_one_force_call_per_movable_image` | fixed |
| F13 | saddle search | 80 (all five), then 150 steps (H2) without reaching fmax: 0.06 to 0.23 eV/A left, a second small negative curvature | found: updates of an old Hessian went bad and the trust radius shrank to its minimum; a restart converged in 6 steps (amine) and 2 steps (H2) | restart with a fresh Hessian and trust radius 0.1 A; steps per restart 80 -> 20 | `paths.saddle_from_band.restarted_search`; `test_from_a_coarse_band_to_a_saddle_that_joins_the_ends` | fixed |
| F14 | descent | the amine saddle seemed to lead to an intermediate, Si-N 2.08 A with the H already on N | found: the descent stopped at fmax 0.05 eV/A on a shelf; relaxed to 0.08 eV/A after 200 more steps it is 0.83 eV lower, Si-N 3.58 A, with the product's graph | descent continued with target fmax 0.02 eV/A | `paths.saddle_from_band.descend_to_ends`; `test_a_shelf_is_not_taken_for_an_intermediate` | fixed |
| F15 | potential | omni forces on the nano saddles are 0.7 and 0.8 eV/A; single points there give 0.57 and 1.47 eV | found: the two potentials put the H elsewhere (amine O-H 1.24 -> 1.32 A, H2 O-H 1.21 -> 1.16 A) | saddles converged with omni, starting from the nano Hessian (7 and 51 force calls, where a new Hessian alone takes 240) | none | worked around |
| F16 | reference | the reactant lowest with nano is not the lowest with omni (0.04 eV) | found: the conformers are 0.01 to 0.1 eV apart and their order depends on the potential | three conformers relaxed with omni, the lowest taken | none | worked around |
| F17 | saddle search | the H2 saddle with omni stopped at fmax 0.068 eV/A, target 0.05 | suspected: as F13, the nano Hessian is not omni's | `eigenvector_following` computes the Hessian anew when it mispredicts the forces twice running, the trust radius has collapsed or the force no longer falls (`max_refreshes`); on EMT and analytic surfaces a wrong start Hessian that ended in no saddle, or in the wrong count of negative curvatures, now gives the saddle | `test_hessian_refresh.py` | fixed on EMT and analytic surfaces; the omni case itself not rerun |
| F18 | band refinement | on a toy potential the refined band rose toward one end and had no top | found: the bond jumped beside the highest image, not at it | the band is then run between the neighbors of the higher image | `test_a_band_that_jumps_is_refined_until_it_does_not` | fixed |
| F19 | band refinement | replaying amine path 2: a refined band with a clear top (1.12 eV) was read as having none | found: its held end (1.35 eV) came from a coarse band that had not settled, and was higher | a top is an image above both its neighbors, not the highest of all | `test_a_top_below_an_unsettled_end_is_still_the_top` | fixed |

### How the jump limit was set

The largest change of a Pauling bond order between two neighboring images,
over the four bonds that change, on the bands of this case:

| Bands | Largest change |
|---|---|
| six first bands, all of which missed the proton transfer | 0.95 to 0.98 |
| five refined bands, whose tops all led to the right saddle | 0.61 to 0.78 |

Limit: 0.8 (`MAX_ORDER_CHANGE`).  Held on C02, for the intervals beside the top.

### Results

Energies in eV over the lowest hydrogen-bonded reactant found with the same
potential; electronic energies, no zero-point energy, no entropy, no added
dispersion.

| | nano | omni on nano structures | omni, converged |
|---|---|---|---|
| Reactant over clean surface + gas | -0.96 | -0.68 | -0.70 |
| Barrier, amine release | 0.70 | 0.57 | **0.51** |
| Barrier, H2 release | 1.27 | 1.47 | **1.32** |
| Difference | 0.58 | 0.90 | **0.81** |

Saddles (nano): three amine orientations reached the same four-center
geometry within 0.03 eV, and two H2 orientations within 0.07 eV.

| Saddle | O-H | N-H or H-H | O-Si | Si-N | Imaginary | Descents |
|---|---|---|---|---|---|---|
| amine | 1.24 | 1.29 | 2.15 | 1.90 | one, 990i cm-1 | reactant, product (F14) |
| H2 | 1.21 | 1.12 | 1.85 | 1.72 | one, 1535i cm-1 | reactant, product |

Lengths in A.  The descents and vibrations were done with nano only.

### The same, unattended

`saddle_from_band` from the saved first bands, nano, no intervention:

| Reaction | Bands | Restarts | Force after each search, eV/A | Saddle over surface + gas, eV | By hand | Joins the ends |
|---|---|---|---|---|---|---|
| amine | 2 | 2 | 0.396, 0.149, 0.028 | -0.259 | -0.260 | yes |
| H2 | 2 | 3 | 0.148, 0.079, 0.035, 0.015 | +0.318 | +0.318 | yes |

The amine run started from another orientation than the one refined by hand.
No descent met a shelf this time (L-BFGS, where the first used FIRE), so that
answer is tested on the toy only.

Not covered: neighboring silanols that could pass the H on, other coverages,
dispersion, zero-point energy and entropy, comparison with DFT.

## C02. Methane and carbon monoxide on Pt(111)

A 3x3 slab of four layers (36 atoms, a = 3.97 A), the two lower layers held.
`CH4 -> CH3* + H*` (CH3 atop, H in a hollow) and `CO* + O* -> CO2` (CO atop,
O in a hollow), from step enumeration to saddle.

### Settings that differ from C01

| Item | Value |
|---|---|
| Ends | fmax 0.03 eV/A |
| Bands | 5 images, k = 2 eV/A^2, up to 40 steps, then 80 climbing, fmax 0.1 eV/A; the same for refined ones |
| Saddle | fmax 0.02 eV/A (omni 0.03), 25 steps (omni 20) per start, trust radius 0.1 A |
| States | compared on the graph with the metal contracted |

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F20 | step enumeration | CO + O on 7 Pt atoms: 1410 steps with two breaks and two forms, 2120 with four breaks, Pt-Pt formation among them | found: each metal atom an adsorbate touches was counted as a bond of its own, so moving between sites was chemistry | the metal is contracted to one partner, sites are chosen after (`reactions.metal_surfaces`): 8 steps; CH4: 2 | `test_an_oxygen_leaves_its_hollow_in_one_change` | fixed |
| F21 | reaction pairs | none for CO + O -> CO2 | found: as F20, the steps tried left O bound to two or three Pt while it bonded to C | as F20; the pair is then found | as F20 | fixed |
| F22 | band refinement | one CH4 path failed: the band was refined at images 5-6, while its top (1.3 eV) was image 3 | found: the H dropping into its hollow changed a bond order by 0.95, more than the step itself (0.90) | only jumps beside the top are entered; the others are reported in `ResolvedBand.jumps` | `test_the_jump_beside_the_top_is_entered_first` | fixed |
| F23 | band refinement | the same path: a ripple of a few meV was taken for a top | found: any image above both neighbors counted | a top must rise 0.01 eV above the lowest image on each side (`LEAST_RISE_EV`) | `test_a_ripple_is_not_a_top` | fixed |
| F24 | product geometry | 6.1 eV/A on the built CO2 | found: the new C=O was set to 1.24 A, CO2 has 1.16 A | new bonds, and those whose order changes, get double- and triple-bond radii (`reactions.multiple_bonds`): 1.17 A | `test_multiple_bonds.py` | fixed |
| F25 | potential | CO oxidation: reaction energy -0.32 eV with nano, -0.67 eV with omni; saddle C-O 1.80 and 1.95 A | found: the potentials differ | quoted from omni | none | not a code fault |

Not a failure: no pair is returned for CH3 atop one Pt with H in a hollow of the
same Pt.  The two are nearer than their contact distance.

### Results

Energies in eV over the reactant beside the surface (CH4) or adsorbed on it
(CO + O); electronic energies, no zero-point energy.

| | nano barrier | nano reaction | omni barrier | omni reaction |
|---|---|---|---|---|
| CH4 -> CH3* + H* | 0.86 | 0.15 | **0.85** | 0.16 |
| CO* + O* -> CO2 | 0.76 | -0.32 | **0.83** | -0.67 |

Over the clean surface and gas, the CH4 saddle is at 0.79 eV (omni).
Four CH4 paths (different sites and orientations) reached the same saddle
within 2 meV with nano.  All saddles, omni's included, have one negative curvature
from a fresh Hessian updated over the last steps, and their descents reach
both ends.

Order change beside the top: 0.81 to 0.97 in the first bands that were
refined, 0.72 in the one that was resolved at once.

Not covered: stepped surfaces, other coverages, four-fold hollows, a neighbor
O at higher coverage, spin, comparison with DFT.

## C03. Ligands crossing their metal

Eight pairs of structures of five complexes (37 to 55 atoms) in
`examples/studies/ligand_images`: Ti(NMe2)4, Mo(NtBu)2(NMe2)2, CpZr(NMe2)3,
Co(amidinate)2, Al(acac)3.  The question is geometric: is the start of a band
free of crossings?

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F26 | numbering | with every bond kept, least displacement still gives starts in which a methyl is flattened (C-H or H...H at 0.45 of its length) | found: two hydrogens exchanged invert the methyl, and a displacement does not tell | numberings are compared by the path they need, a crushed ligand included (`paths.match_ligands`) | `test_the_numbering_does_not_turn_a_methyl_inside_out` | fixed |
| F27 | images | two ligands that trade places meet halfway | found: both take the same great circle | several rotation axes for each ligand, and the set is chosen in which none meet; if none is free, ligands also turn edge on halfway | `test_two_ligands_that_trade_places_do_not_meet` | fixed |
| F28 | choice of path | after F27 a path was taken with two hydrogens at 0.16 of their contact | found: overlap was averaged over the path, so a short collision was cheap; and it was looked at only at the images | the worst moment counts, on at least 16 steps | as F27 | fixed |
| F29 | numbering | the numbers of a ligand that was asked to go somewhere were trusted down to its hydrogens | found: which ligand goes where has a meaning, which hydrogen does not | `exchange_ligands=False` renumbers inside ligands only | as F27 | fixed |
| F30 | leaving ligand | methane passing a crowded metal still touched it (0.62 of a bond) | found: the widest detour tried was 3 A | detours 1.5 and 3 -> 1.5, 3, 4.5 and 6 A | `test_a_leaving_ligand_passes_beside_the_metal` | fixed |
| F31 | numbering | with one of four equal ligands changed by the step, the other three were left as numbered, without a word | found: four pieces at one end and three at the other were skipped as unequal | the changed piece is set aside first; if its atoms differ at the two ends the call is refused | `test_the_ligands_a_step_leaves_alone_are_numbered_without_the_one_it_changes` | fixed |
| F32 | soundness check | Mo=N reported as an atom inside the metal | found: the imide bond is 0.77 of the sum of covalent radii at the ends already | distances to the metal are measured against the ends | none | fixed |
| F33 | cost | a trial took over 15 s | found: every pair of motions of every two pieces was computed | computed when asked for, and only until nothing overlaps | none | fixed |

### Results

Highest image over the higher end, eV, SevenNet nano, 9 images, numbered by
path: as started, and after 40 FIRE steps of a band (k = 1 eV/A^2, no climbing
image).  These are starts and unconverged bands, *not barriers*.

| Case | straight: start, band | IDPP: start, band | ligands: start, band |
|---|---|---|---|
| Ti(NMe2)4, turned | 34, 1.6 | 2.3, 0.13 | **0.27, 0.11** |
| Mo(NtBu)2(NMe2)2, turned | 182, 41 | 4.0, 0.31 | **0.93, 0.23** |
| CpZr(NMe2)3, turned | 22000, 9000 | 21, 13 | **1.8, 1.5** |
| Co(amidinate)2, turned | 7.3, 0.14 | **1.5**, 0.03 | 2.1, **0.01** |
| Al(acac)3, turned | 34, 2.9 | 4.3, 0.12 | **0.49, 0.00** |
| Ti(NMe2)4, two ligands exchanged | 7100, 151 | not a number | **2.3, 1.7** |
| Al(acac)3, to its mirror image | 86, 15 | 3.9, 0.89 | **1.3, 0.79** |
| Ti(NMe2)4 on a silanol, amine released | 221, 18 | 26, 16 | **5.2, 0.93** |

Sound starts over 100 random turns, 20 for each complex, that were not looked
at while the method was written (`sweep.py --count 20 --seed 200`; element by
element and unmatched numberings tear bonds and are left out):

| Numbering | straight | IDPP | ligands |
|---|---|---|---|
| least displacement, bonds kept | 41 | 62 | 37 |
| least path | 36 | 98 | **100** |

So the numbering is most of the matter when a molecule only turns: with it,
IDPP does nearly as well.  Where ligands move against each other, a ring turns
far, or a ligand leaves, IDPP fails with the right numbering too.

Not covered: ligands bridging two metals, crowded surfaces, neighbors in a
periodic layer; the random turns change no ligand's place in the complex.

## C04: ligand images as the start of a band in the atoms layer

`atoms.search.band_start_images` takes `paths.ligand_images` in place of its
own rigid rotation about one donor atom.  The eight cases of C03, 9 images,
numbered by path, and a precursor on a 361-atom slab.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F34 | choice of path | Mo(NtBu)2(NMe2)2 turned as a whole started at 0.93 eV, the replaced rotation at 0.00 | found: the shortest way of the atoms can turn ligands against each other, which strains the molecule | motion of a ligand within the molecule costs more (`STRAIN_PRICE`; 0.5, 1 and 2 tried on the eight cases) | `test_a_molecule_that_turns_as_a_whole_is_not_deformed` | fixed; Al(acac)3 to its mirror image got worse, 1.28 -> 1.97 eV |
| F35 | start check | bands with a methyl turned inside out, or atoms crossing between two images, passed | found: only stretched bonds and contacts at the images were looked at | `start_report` also gives the shortest a bond gets and the closest contact between images; below 0.75 of the bond is a warning | `test_a_methyl_turned_inside_out_is_a_warning`, `test_atoms_that_pass_through_each_other_between_images_are_seen` | fixed |
| F36 | cost | 25 s for one start on the 361-atom slab | found: every substrate atom was compared, and its periodic images searched each time | substrate out of reach is left out; one image search for a piece small in the cell: 2.5 s, same images | none | fixed |
| F37 | numbering | `relabel="auto"` gives starts of 5 to 31 eV after IDPP in four of the eight cases, by path 0 to 3 | found: it takes the least displacement among the numberings that keep every bond, and two hydrogens exchanged can be the least; a kept exchange of ligands kept its hydrogens too | `match_endpoint` goes on to the numbering of least path (`paths.match_ligands`); in a motion that is asked for, only inside each ligand | `test_an_endpoint_is_numbered_without_turning_a_methyl_inside_out`, `test_exchanged_ligands_stay_exchanged_and_their_hydrogens_are_matched`, `test_a_methyl_turned_with_its_numbers_keeps_its_turn` | fixed |
| F39 | cost | matching many equal molecules would list every assignment, 12! for twelve | found: the assignments were listed before they were cut off | at most 5040 are listed, the numbering as given first | `test_many_equal_molecules_are_matched_without_listing_every_assignment` | fixed |
| F38 | images | on the slab a C-H bond is shortened to 0.54 when the bond graph images are asked for | found: the ligand was turned as a whole, what changes inside it was moved in straight lines | each part beyond a single link turns about it, the axis carried with the part it hangs on; opposite turns of two methyls by 170 degrees: shortest C-H 0.35 -> 0.98 | `test_ligand_torsions.py` | fixed |

### Results

Highest image over the higher end, eV, SevenNet nano; starts, *not barriers*.

| Case | replaced rotation | ligand images |
|---|---|---|
| Ti(NMe2)4, turned | 0.28 | **0.00** |
| Mo(NtBu)2(NMe2)2, turned | **0.00** | 0.11 |
| CpZr(NMe2)3, turned | 6.1 | **0.00** |
| Co(amidinate)2, turned | 2.2 | **2.1** |
| Al(acac)3, turned | **0.26** | 0.44 |
| Al(acac)3, to its mirror image | **1.2** | 2.0 |
| Ti(NMe2)4, two ligands exchanged | 95 | **2.3** |
| Ti(NMe2)4 on a silanol, amine released | 179 | **5.2** |

60 new random turns (`sweep.py --count 12 --seed 400`), numbered by path:
ligand images sound in 60, IDPP in 57.  The table of C03 was measured before
F34.

With `relabel="auto"` numbered by path (F37), default start, 9 images, the
higher of the images over the higher end, eV: Ti(NMe2)4 turned 0.00,
Mo(NtBu)2(NMe2)2 0.00, CpZr(NMe2)3 0.00, Co(amidinate)2 0.00, Al(acac)3 0.29
and to its mirror image 4.2, two ligands of Ti(NMe2)4 exchanged 3.0, amine
released from a silanol 5.9.  All eight pass the start check.

## C05: one embedding for the structures of network states

The structures of a network's states were embedded by a second, older
routine: bonded pairs pulled to their covalent distance, pairs two bonds
apart to a tetrahedral angle, every other pair pushed to 1.4 times the
covalent distance.  `embed_graph` replaces it.  Two networks to depth 2,
eight states each, nothing relaxed: TiCl4 on two hydroxyls of a frozen
Al(111) slab, and DIPAS on hydroxylated SiO2 (`examples/studies/aminosilane_on_silica`).
A contact is measured over its van der Waals distance, bonded and 1-3 pairs
left out.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F40 | contacts | the older routine left DIPAS states at 0.52 of the van der Waals distance, six pairs under 0.8 | found: it pushes non-bonded pairs to 1.4 covalent distances, which for H...H and C...H is well inside van der Waals contact | none: the routine is replaced | none | fixed |
| F41 | bonds | `embed_graph` built 22 bonds the TiCl4 states do not have (Ti-H across Ti-O-H, O-Cl, Si-Si, O-N) | found: two atoms bonded to a third were held only by the angle, and the angle allowed them inside the distance at which a bond is read | every pair the graph does not bond, two bonds apart included, is kept beyond 1.3 covalent distances (`APART_SCALE`; the bond is read at 1.2); two metals are exempt | `test_atoms_two_bonds_apart_are_kept_beyond_a_bond` | fixed: 22 -> 12 |
| F42 | contacts | after F41 the median closest contact of the DIPAS states was 0.70 | found: the minimizer stops in a local minimum where two pieces lie across each other | `restarts`: an unsound result is embedded again with each moving piece turned at random about the held atoms it is bonded to; the best by wrong bonds, then closest contact, then stretch, is kept | `test_restarts_never_make_an_embedding_worse` | fixed: median 0.97, one pair under 0.8 |
| F43 | placement | four TiCl4 states bond a Cl to a surface O and Al with either routine | found: with the O of the hydroxyl frozen straight above its Al there is no point within a bond of that Al and beyond one of all else (searched on a grid): no placement can have these bonds | surface non-metals that are not frozen and hold a surface atom with a new partner may make room; with the O free 0 of 8 states are wrong, with it frozen still 4, reported as mismatched | `test_every_state_of_a_dissociating_chloride_has_its_bonds`, `test_under_a_frozen_hydroxyl_there_is_no_place_for_a_chlorine` | fixed where the O may move; impossible where it is frozen |
| F44 | gas band | the band from the TiCl4-water adduct ended 1.6 eV below it, 5.7 eV below the separated products | found: the older routine's product complex held HCl with its Cl just past the distance at which a bond to Ti is read: the graph was right, the energy that of a bond | none in the library: with `embed_graph` the product complex relaxes back onto Ti, and the products pushed apart end 0.4 eV below the separated products, 3.7 eV above the adduct, as the network's own levels say | `test_pruned_network_gets_bands_between_complexes` | fixed |
| F45 | free molecule | a molecule read from a file, with a zero cell, could not be embedded: the cell was inverted | found: the neighbor search inverts the cell | an axis that is not periodic and has no length is replaced by a unit vector off the others | `test_a_molecule_with_a_zero_cell_is_embedded` | fixed |

### Results

| Network | Embedding | States with wrong bonds | Wrong bonds | Closest contact | Median closest | Pairs under 0.8 | Time |
|---|---|---|---|---|---|---|---|
| TiCl4, 8 states | older routine | 4 | 12 | 0.79 | 0.87 | 2 | 0.5 s |
| | `embed_graph` before F41 | 8 | 22 | 0.73 | 0.92 | 1 | 0.2 s |
| | after F41 | 4 | 12 | 0.74 | 0.99 | 1 | 0.2 s |
| | after F41, F42 (8 restarts) | 4 | 10 | **0.94** | 0.99 | **0** | 1.4 s |
| DIPAS, 8 states | older routine | 0 | 0 | 0.52 | 0.61 | 6 | 45 s |
| | `embed_graph` before F41 | 5 | 5 | 0.69 | 0.81 | 3 | 33 s |
| | after F41 | 1 | 1 | 0.69 | 0.70 | 5 | 33 s |
| | after F41, F42 (8 restarts) | 1 | 1 | 0.71 | **0.97** | 1 | 35 s |

The one wrong DIPAS bond (O...N 1.63 A of 1.78, on the five-coordinate Si of
the Si-N split) is absent where the states are built one from another as the
example builds them: there every state has its bonds.  The four TiCl4 states
of F43 are the same with both routines.

## C06: the library read through for wrong results

Four defects found by reading the modules side by side and running each
suspicion, no calculator involved.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F46 | site directions | H2 on fcc(111): 27 arrangements per surface atom in a 1x1 cell, 36 from 3x3 on; hcp(0001) 30 of 36, bcc(110) 33 of 34; names with an `x` (no site there) in 1x1 cells of all five surfaces tried | found: `site_azimuths` and the candidate names took one image of each site, the rounded one; in a small cell several are equally near, in a skewed one the rounded one need not be nearest | all images up to two lattice vectors away (`in_plane_images`) | `test_the_candidates_do_not_depend_on_the_size_of_the_cell` | fixed: the same from 1x1 to 4x4 |
| F47 | ARTn descents | `explore_network` relaxed the descents with the default settings, whatever it was given | found: `settings` not passed on; the gas version does | passed on | `test_the_relaxation_settings_reach_the_descents_of_artn` | fixed |
| F48 | ligand exchange | AlCl3 beside an O-H across a cell edge was put on the O 11 degrees above the surface, 57 when both lie inside the cell | found: plain differences of positions in `product_structure` and `band_end_structure` | shortest periodic images; no atom is taken across the cell between the band's ends | `test_an_exchange_across_a_cell_edge_is_the_one_inside_the_cell` | fixed |
| F49 | example | `examples/studies/gas_ligand_exchange/run.py build` stopped with a `TypeError` | found: two functions named `_methyl`, the later replacing the first | the first renamed | `test_no_function_replaces_another_of_its_name` | fixed; later stages not run |

## C07: the answers to F09 and F13 in the search every caller uses

`resolve_band` and `restarted_search` answered both failures but nothing in the
package called them.  System: a hydrogen passed between two held oxygens 3.2 A
apart, coupled to an argon that moves 4 A, on an analytic potential; the saddle
is 1.018 eV above the start.  Not yet run on the systems of F09 and F13 with
their potential.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F50 | barrier of a step | `barrier_between` without refinement gave 0.42 eV (*not a result*) from 4 images, with or without a climbing image; `converged` was true | found: the O-H bond is whole in one image and gone in the next, as in F09; `minimum_energy_path` did not look | further bands between those two images, 5 in all at most (`max_bands`, 1 = off); the last one's top is refined, and is the barrier when the step is not refined | `test_a_barrier_is_not_read_from_a_band_that_jumps_over_the_saddle` | fixed: 1.02 eV, one more band of 86 force calls |
| F51 | refinement | eigenvector following stopped at its step limit and the step had no saddle | found: as F13, nothing started it again | a search out of steps starts again where it stopped, twice at most (`MAX_RESTARTS`); one that lost its curvature or ran up in energy does not | `test_a_refinement_that_runs_out_of_steps_starts_again` | fixed: 4 steps and 3 more, where one run without a limit takes 11 |

A band in which no bond jumps beside the top gives the same result at the same
cost as before.

## C08: a cyclopentadienyl precursor, CpZr(NMe2)3

An eta-5 ligand holds the metal by five bonds.  Bonds, ligand pieces, ring
rotation, renumbering and the embedding were right; the reaction networks were
not.  Precursor on two hydroxyls of an Al(111) slab, and with water in the gas.
Shaken with 7net-nano, 0.4 ps at each temperature.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F52 | ligand exchange | no state had released C5H6: none on the surface, none of 1299 for CpZrCl3 + H2O at depth 3 | found: ligands with more than one bond to the center were skipped as chelates, and every family broke one Zr-C bond at a time | the atoms by which a pi system holds a metal are one group (`haptic_donors`); it leaves whole when the piece left is closed shell, else only the reacting atom does; `BondChange` counts the group as one broken bond | `test_a_cyclopentadienyl_is_exchanged_for_a_surface_oxygen`, `test_a_proton_takes_the_ring_off_in_the_gas` | fixed: 279 states at depth 3, 11 with C5H6 |
| F53 | dissociative adsorption | 8 of 27 surface states said "C5H5-Al" with four Zr-C bonds left | found: as F52 | all bonds of the ligand break | `test_a_cyclopentadienyl_moves_to_the_surface_whole` | fixed |
| F54 | bonds | at 300 K 32 % and at 500 K 49 % of the frames read an amide's methyl carbon as bonded to Zr (3.11 A at rest, limit 3.02 A), another state each time | found: distance alone decided | a carbon with four bonds to non-metals is not bonded to a metal | `test_a_carbon_with_four_bonds_is_not_bonded_to_a_metal_beside_it` | fixed: none |
| F55 | ring slip | a ring that comes back through a C-H bond is bound by one carbon, and no template takes it to eta-5; `BondChange` moves one bond at a time | found: no family changes the hapticity | `HapticityChange`: a pi system lets go of, or takes, its atoms in pairs, the free ones paired in double bonds; in the default families of a precursor with a pi-bound ligand and of the gas phase | `test_cyclopentadiene_comes_back_as_an_eta_5_ring`, `test_a_ring_slips_by_electron_pairs_and_back` | fixed for the templates; `BondChange` alone as before |

The first guess of the state with Cp on Al bonds the ring to a surface O as
well, as the one with NMe2 on Al does: F43, not the ring.

Eta-3 and eta-1 of CpZr(NMe2)3 itself are no minima: built from the network and
relaxed with 7net-nano, both go back to eta-5 in 50 and 69 steps, to the same
energy within 7 meV.  Such a state is dropped when a network is relaxed, and
with it every step through it, which is why eta-5 to eta-1 is a move of its own.

## C09: CpZr(NMe2)3 on hydroxylated SiO2, amine against cyclopentadiene

The slab and settings of C01, searched with 7net-nano and then with 7net-omni
(`mpa`).  The amine barrier is not settled with omni: its band is postponed,
see *To go on* below.  The two failures are of the search, not of the system.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F56 | band refinement | O-H went 0.98 -> 2.43 A between two images, and the band was called resolved | found: the jump began at an image 0.01 eV below the highest, so it did not count as beside the top | images within 0.05 eV of the highest are the top as well (`TOP_WIDTH_EV`) | `test_a_jump_next_to_an_image_level_with_the_top_is_entered` | fixed; entering that jump by hand led to the saddle another orientation had found |
| F57 | descent | both sides of a converged saddle ended in one state | found: L-BFGS undid the displacement of 0.1 A and stopped 0.007 A from the saddle; the tighter relaxation then fell to the other side | a side that ends nearer the saddle than half its displacement starts again from twice as far | `test_a_descent_that_returns_to_the_saddle_starts_from_farther` | fixed; from 0.2 A with FIRE the side reached the product |

### Results

Energies over the clean slab and the gas molecule, eV:

| | nano | omni |
|---|---|---|
| lowest reactant found, O-H...N | -1.36 | -1.045 |
| amine saddle | -1.228, 939i cm^-1 | not found; about -1.00 where the search passed |
| amine still on Zr | -1.96 | -1.588 |
| amine released | -2.43 | -2.233 |
| ring slipped, before the CpH saddle | -0.89 | -0.155, fmax 0.10 |
| CpH saddle | -0.442, 1021i cm^-1 | 0.339, fmax 0.096 |
| CpH released | -1.35 | -0.970, fmax 0.08 |
| **barrier, NMe2H** | **0.13** | **open** |
| **barrier, CpH** | **0.92** | **about 1.38, provisional** |

- Omni structures without a force are converged to 0.05 eV/A.  The CpH saddle
  is not (target 0.04): over four restarts its energy stayed within 0.339 to
  0.350 eV and its O-H and C-H at 1.27 and 1.38 A.  Its descents, stopped at
  0.10 and 0.23 eV/A, go to the reactant side and to CpH.
- The amine search started from the nano saddle was at -1.004 eV (O-H 1.09,
  N-H 1.49 A, fmax 0.47), then lost its negative curvature and slid to the
  product.  This hints at a barrier of some hundredths of an eV or none, and
  proves neither.
- No zero-point energy, no DFT, one site.

### To go on

What is missing is the omni band of the amine release, from the lowest
reactant to the amine still on Zr.  It was stopped on 2026-12-24 before it
had moved far: the saved band is the start, 8 images, highest force 2.28 eV/A.
Its energies, -1.045, -0.927, -0.835, -0.925, -1.004, -0.940, -1.259, -1.588,
are of interpolated images and give *no barrier*.

The files are in `runs/zr_cp_nme2_3_sio2`, which git ignores, so they are only
on the machine that made them.  There, from the repository root:

```powershell
$env:PYTHONPATH = "$PWD"; python runs/zr_cp_nme2_3_sio2/omni_band.py 60
```

- The number is how many steps to take now.  The band is saved after each one
  to `omni_amine_band.extxyz`; the same command goes on from there, and the
  run may be stopped at any time.
- It uses 12 threads (3 processes of 4), so nothing else heavy beside it.
  The first evaluation took two minutes, loading included: 60 steps are
  hours, not minutes.
- It ends with `converged` when the climbing band is under 0.08 eV/A.

Then:

1. If an inner image stays the highest, start `eigenvector_following` from it
   along the band, converge to 0.04 eV/A, and check one negative mode and both
   descents.  The barrier is that energy + 1.045 eV.
2. If the band only goes down, there is no barrier at this level; say so with
   the band as the evidence.
3. Fill in the table above.  If the two barriers are to be published, converge
   the CpH saddle as well (`omni2.py cph`, which starts over from
   `omni_cph1_ts.extxyz`; `omni2_cph1_ts.extxyz` is nearer).

If the files are gone, the band needs only its two ends: the lowest reactant
(O-H 1.01, H...N 1.76, Zr-O 3.38, Zr-N 2.14 A) and the amine on Zr (O-H 1.97,
N-H 1.03, Zr-O 2.15, Zr-N 2.49 A), both relaxed with omni to 0.05 eV/A.

## C10: surfaces whose sites are known

The site finders against `docs/BENCHMARKS.md`, tier 1.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F58 | dangling bonds | Si(100) in a 1x1 cell: three bonds in two orbits instead of two in one; no error | found: a neighbor bonded through several of its images was counted once | neighbors are taken from a cell repeated until no two images of an atom are within reach | `test_the_distinct_dangling_bonds_of_a_covalent_surface` | fixed |
| F59 | dangling bonds | none on InAs(110); ZnO refused for want of a Zn valence | found: In and As were given their valence, 3, which an atom that lost one of its four bonds still has | the elements of a crystal in which all have four bonds want four, read from the slab | the same | fixed |
| F60 | metal sites | fcc(211) and (311): only the upper edge of the step had sites, some bridging 6.8 A from edge to edge | found: only the layer within 0.5 A of the highest atom was looked at | metal atoms below it that lost two nearest neighbors or more on their outer side are exposed too | `test_the_distinct_sites_of_a_metal_surface` | fixed; the facets without steps go the old way |
| F61 | placement | `height_A="bonded"` put O 0.13 A too near on fcc(110), 0.85 A on fcc(211) once it had all sites | found: the height came from the one atom nearest in the plane | the lowest height at which no slab atom is closer than a bond | `test_an_atom_put_on_a_site_is_never_closer_than_a_bond` | fixed |

## C11: templates against steps without templates

Every product of the reaction templates, looked for among the products of
`reactions.BondChange` (`tests/reactions/test_template_coverage.py`).  What one
side had and the other had not was a fault of either.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F62 | proton transfer | `HydrogenTransfer` put a third hydrogen on the O of a water bound to a metal: H3O without a charge | found: only the number of bonds was limited, those to the metal included | an acceptor whose bonds to non-metals fill its valence takes none | `test_a_water_on_a_metal_takes_no_third_hydrogen` | fixed |
| F63 | step enumeration | an ethylidene turning into an ethene held by one carbon was not found (3 of 96 steps of Cl2Ti(H)(C2H5)) | found: the bond to the metal was counted as one of the carbon's four, so it had no electron for the C=C | a bond to a metal may be dative and takes none | `test_gas_phase_templates_are_bond_changes` | fixed |
| F64 | step enumeration | eta-5 to eta-1 needed `breaks=4`, eta-1 to eta-5 `forms=4`, at ten times the cost | found: a slip was counted by its bonds | a slip of a pi system is one change | the same | fixed |
| F65 | step enumeration | two molecules of a gas never met | found: `reach` counts bonds, and none join them | `bimolecular` | `test_separate_molecules_bond_only_when_they_may_meet` | fixed |

## C12: the open failures taken up again

F03, F12, F17, F24, F38 and F43, on EMT, analytic surfaces and graphs alone;
their rows above say what became of them.  Found on the way:

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F66 | release | CO and HNC were judged radicals and never released | found: every carbon was to have four bonds | the carbon of CO and of an isocyanide keeps a lone pair | `test_gas_species.py` | fixed |
| F67 | saddle search | a search given a Hessian of another surface called itself converged where no curvature is negative | found: the count of negative curvatures was read from that Hessian | the curvature along the mode is measured first, two force calls | `test_an_adatom_hop_is_found_from_a_wrong_hessian` | fixed |

## C13: more surfaces and molecules with known answers

`docs/BENCHMARKS.md`, tiers 1 and 2: oxides, kinked and defective metal
surfaces, ligands that bridge two metals.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F68 | dangling bonds | none on the metal of TiO2(110) or MgO(100) | found: two metal atoms of an oxide are within the sum of their radii and were counted as bonded | two metal atoms that both hold a non-metal are not | `test_the_distinct_dangling_bonds_of_a_covalent_surface` | fixed |
| F69 | metal sites | six bridges too many around a vacancy of fcc(111) | found: the hexagon was cut into triangles, and only a diagonal through its center was dropped | an edge between two triangles with one center is a diagonal | `test_the_distinct_sites_of_a_metal_surface` | fixed |
| F70 | images | a dimer with two bridging ligands, turned by 150 degrees, had its metals pass at 0.30 of their distance | found: every metal moved in a straight line | metals joined by a ligand or a bond turn together about their middle | `test_a_bridged_dimer_turns_as_a_whole` | fixed |
| F71 | images | a branch beyond a branch was bent on its way | found: its axis did not go with the part it hangs on (while F38 was being fixed) | the axis is carried along | `test_a_turn_beyond_a_turn` | fixed |
| F72 | shortest image | wrong in a cell given by long, strongly skewed vectors | found: only the images one cell vector away were compared | the shortest vectors that span the same lattice are found first (`numerics.reduced_lattice`) | `test_invariance.py` | fixed |
| F73 | metal sites | sites lost or found twice when the cell vectors were skewed or atoms lay outside the cell | found: the tiling covered a fixed number of cells along the vectors as given | the lattice is reduced and the atoms are folded into it before the tiling | the same | fixed |
| F74 | metal sites | what lies beneath a hollow changed with the choice of cell vectors | found: atoms in two cells to each side were looked at, 16 A away in one description and out of reach in another | only atoms within 8 A (`BENEATH_A`), in as many cells as that takes | the same | fixed |
| F75 | images | a ligand atom on the metal-ligand axis was given an arbitrary twist | found: the angle of a point on its axis is not defined and came from rounding | it counts as zero | the same | fixed |
| F77 | metal sites | once in 324 random descriptions of the benchmark surfaces, a hollow on top of an atom of fcc(211) | found: near the edge of the 5x5 replica there are triangles the endless net does not have, and leaving out those at its hull left one | only triangles without an atom in their circumcircle, images counted | `test_the_distinct_sites_of_a_metal_surface`, on other cell vectors; 1080 more descriptions by hand | fixed |

Two expected values were wrong at first and were derived again, not taken from
the code: the faces of fcc(531) and (321), where the long side of a (110)
rectangle fits only the diagonal of a square; and the exhaustive search for
allyl-PdCl, which let a carbon beside the metal keep an unpaired electron.

## C14: the time the library itself takes

Profiles of the test suite and of `examples/studies/aminosilane_on_silica` (336 atoms, 96
symmetry operations), with EMT and toy potentials.  Results are the same as
before; the state keys are equal text for text.

| Where | Cost found | Change |
|---|---|---|
| `networks.keys` | the colors of a state refined once for every symmetry operation | operations refined together (`graphs.identity.refined_colorings`), keys kept by the network |
| `reactions.bond_changes` | the electrons an atom is short of counted again at every use | once for each graph |
| `paths.ligand_motion` | the overlap of each way with each neighbor on its own | all ways at once |
| `symmetry.atom_permutation` | the shortest image of every pair of atoms | rounding, enough for an atom that lands on another |
| `validation.provenance.git_describe` | git started twice for every record, 0.14 to 0.37 s | asked at most once a minute for a folder |

The example took 137 s and takes about 35 s.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F76 | slab size | the distance to the periodic image too long in a strongly skewed cell | found by reading: only the cell vectors, their sum and difference were compared | `numerics.reduced_lattice` | `test_the_image_distance_of_a_skewed_cell` | fixed |
| F78 | dangling bonds | 5.6 s in place of 0.06 s for 24 atoms of TiO2(110) on long skewed cell vectors | found: copies of the cell were counted from its heights, which are small when its vectors are long | the reduced cell is copied | `test_long_cell_vectors_do_not_enlarge_the_neighbor_search` | fixed |
| F79 | provenance | an empty `index.lock` left in the repository, so that nothing could be committed | probable, not reproduced: `git status` takes the index lock to store what it found, and was stopped | asked with `--no-optional-locks`, it only reads | `test_describing_a_repository_does_not_write_to_it` | fixed |

## C15: symmetry, saddles, chains, crowded complexes and bad input, at random

Potentials whose answer is read off a formula, EMT, and graphs; no
machine-learned potential.  What was asked of each layer is in the tests named
below; `docs/BENCHMARKS.md` has the systems with a known answer.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F80 | symmetry number | CO2, HCN and C2H2 with each atom moved by 0.001 A were nonlinear molecules in 10, 8 and 30 of 40 tries, with one rotation too many in a partition function | found: the rank of the coordinates was taken at a fixed 0.001 A, whatever the tolerance given | on one line within the tolerance (`numerics.on_one_line`) | `test_turned_renumbered_and_relaxed_molecules_keep_their_symmetry_number` | fixed |
| F81 | vibrations, searches | a CO2 bent by 1e-6 A or more lost one of its two bends (64.8 meV) | found: the turn about its axis, which moves the atoms by next to nothing, counted as a sixth rigid motion; scaled to unit length it is a bend, and was projected out | five rigid motions for what lies on one line within 0.02 A | `test_a_nearly_linear_molecule_keeps_both_its_bends` | fixed |
| F82 | saddle order | a point on a flat ridge passed as a first-order saddle, with a warning only | found: imaginary modes were counted, modes without curvature were not | `transition.no_flat_direction`, a failure when a mode beyond the rigid motions is below 0.1 meV | `test_a_flat_ridge_is_not_a_transition_state` | fixed |
| F83 | `ConnectionGraph.path` | the chain from A to B could differ from the one from B to A, and cross a higher saddle than it needed behind the highest one | found: past its highest saddle a chain was judged by its number of steps only | the saddles are compared from the highest down | `test_the_chain_is_the_best_of_all_and_the_same_from_either_end`, against every chain written out | fixed |
| F84 | `connected_path` | trusted, although the check of one of its saddles had failed | found: only the number of imaginary modes was carried over from each saddle | every failure is | `test_a_chain_over_a_flat_ridge_is_not_trusted` | fixed |
| F85 | slabs and crystals | a coordinate that is not a number ended the Python process | found: spglib reads outside its memory; there is no exception to catch | coordinates, cell, numbers and tolerance are checked before the call | `test_a_slab_that_is_none_does_not_reach_the_symmetry_library` | fixed |
| F86 | every layer | coordinates that are not numbers gave "no bond", NaN or a linear algebra error; negative tolerances, forces and steps were taken; two atoms at one point were a linear molecule | found: nothing looked | `numerics.check_positions`, `check_cell`, `check_settings` at the functions a caller hands them to; a `ValueError` that names the atom or the setting | `tests/test_api_contract.py` | fixed |
| F87 | bands | a band between two equal ends moved to coordinates that are not numbers | found: a tangent of length zero was divided by its length | refused | the same, "a band between equal ends" | fixed |
| F88 | bonds | the metals of (C5H5)Zr(mu-Cl)2Zr(C5H5), 3.9 A apart, are bonded | found: 3.9 A is within the bond distance of two Zr by their tabulated radii; and every oxide had metal-metal bonds, TiO2(110) 128 in a 2x2 cell | `graphs.bonds.bond_pairs`: a non-metal bonded to both metals and seeing them at `SCREENING_ANGLE_DEG = 80` or more screens them, unless a third metal is bonded to both, unscreened | `tests/graphs/test_metal_bonds.py`, `test_two_metals_across_a_bridge_are_not_bonded` | fixed (C16) |

What held: reduced Hessians against full ones (Td, Oh, D3h clusters on no
Cartesian axis; adatoms on fcc(111) and (100)) to 1e-4 meV with orthonormal modes
to 1e-10; the symmetry number of 13 point groups; saddles of order two
and three, left or rejected by all three methods; paths over two and three
intermediates; six- and five-coordinate, chelated and bridged complexes in
left-handed and skewed cells, renumbered, with atoms on the cell boundary and up
to three cells away.

### Differences that were not failures

- **Ag and Pt on fcc(211)** (the reference first compared with was held by
  symmetry): that structure is a shallow minimum, all of its curvatures positive.
  The saddles are two mirror images beside it, 1 and 5 meV higher, and the search
  was right to say that its first one did not join the ends.
- **Al exchange on fcc(110)**: 0.16 A from the reference and 0.1 meV in energy.
  The second-softest mode has 0.022 eV/A^2, so a force of 0.003 eV/A is 0.14 A.
  With `DimerSettings(fmax=1e-3)` it is 0.014 A.
- **F43**: 60 restarts in place of 8 leave the same four states without their
  bonds.  `geometry.placement_verdict` now says which bonds, which atoms were
  held, and whether any place exists.

### Time

One thread, medians of five runs, the two versions side by side; results equal
bit for bit.

| Where | Cost found | Change | Before, s | After, s |
|---|---|---|---|---|
| `enumerate_network`, families and `BondChange` | pi regions walked from every atom; colors hashed again; every edited state checked and its neighbors counted anew | the short atoms of a state once; colors kept by neighborhood; an edit carries over what it leaves alone | 42.4 | 20.2 |
| `examples/studies/aminosilane_on_silica` | the shortest image, one pair at a time, for the figures | one call | 30.0 | 13.4 |
| `embed_graph`, 8 states on a slab | the energy of the springs, 19000 times | by component, one sum | 2.1 | 1.6 |
| `match_ligands`, two complexes | rotations one by one | an array of angles at once | 4.5 | 3.9 |
| `find_adsorption_sites`, four 2x2 slabs | spread evenly | none | 0.16 | 0.15 |

## C16: slabs, coverage, coordination and bonds between metals

New on surfaces: terminations of a slab, molecules held by two atoms, several
adsorbates in a cell, generalized coordination numbers, and the comparison of two
structures.  Expected values are in `docs/BENCHMARKS.md`, tier 1.  No
machine-learned potential was run.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F89 | verdicts, as printed | what a check cannot see was printed as "NOT affected by this defect", the opposite | found: the words did not say what the field `blind_to` holds | "this does not see" | `test_a_verdict_prints_what_it_cannot_see_as_such` | fixed |

F88 of C15 is fixed here.  The rule in one line: a non-metal between two metals
screens them unless a third metal holds both.

| Rule tried or considered | Fails on |
|---|---|
| any shared non-metal | metal surfaces under an adsorbate |
| shared non-metal at 80 degrees or more | the same: O in a hollow of Al(111) sees two Al at 101 |
| the same, but not where a third metal is bonded to both | a metal one atom thick and covered all over, not covered here |

Bridging angles: MgO 90, rutile 99, Zr-Cl-Zr 101, corundum 85 across the shared
face; Fe-C-Fe in Fe2(CO)9, whose metals are bonded, 77.

### Choices worth knowing

- **Terminations** are equal when an operation of the crystal that keeps the
  normal takes one to the other.  One that turns the slab over does not count: the
  two orientations of MgO(111) are two surfaces.
- **The donors of a molecule** may be within their covalent distance of the
  surface, their neighbors within a bond length, everything else no nearer than a
  contact.  With contacts asked of all, formate stands off the metal.
- **Formate on TiO2(110)** needs `distance_tol_A=0.8`: Ti-Ti is 2.96 A and O-O 2.24.
- **CO on neighboring atoms of Cu**, 2.55 A, is nearer than a contact of two C and
  is left out unless `crowded="flag"`.
- **The atom under a hollow of (100)** is as near to it as the four around it.
  It is no part of the site: only atoms short of two neighbors or more are.

## C17: the pyrolysis of silane and disilane

Steps found without being told, against a published mechanism
(`docs/BENCHMARKS.md`, tier 2; `tests/networks/test_silane_benchmark.py`).  No
potential was run: which steps there are, not how fast.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F90 | gas networks | SiH4 had no reaction at all, and Si2H6 only the loss of H2 to disilene by `BondChange` | found: silicon had to have four bonds, so SiH2, through which silanes decompose, was no state | `divalent=("Si",)`: atoms of these elements may keep two bonds and a lone pair; off by default | `tests/networks/test_silane_benchmark.py` | fixed |
| F91 | structures of states | Si2H6 -> H2SiSiH2 + H2: the H2 stayed between the two Si, 3.1 A apart, six wrong bonds | found: a restart turned a free piece about its own center and never moved it | it is also moved aside, up to 3 A | `test_a_molecule_made_between_two_atoms_gets_out_of_their_way` | fixed |

### Choices worth knowing

- **`divalent` is asked for.**  With silylenes allowed everywhere, every silicon
  precursor gets a branch that matters only when it is hot.
- **An atom with a lone pair is not an atom with two radicals**: spin is not
  followed.  Name an element only when its two-bonded form is a singlet, as for
  Si and Ge; CH2 is a triplet.
- **The families give 1,1-eliminations of H2 only**, as the mechanism does.
  `BondChange` also gives the 1,2-elimination from disilane, which valence
  allows; a barrier decides about it.

## C18: oxides from trimethylaluminum or a zirconium amide, with ozone and water

The half-reactions of Al2O3 and ZrO2 against published steps
(`docs/BENCHMARKS.md`, tier 2; `tests/networks/test_oxide_ald_benchmark.py`).  No
potential was run.

### Failures

| No. | Where | Symptom | Cause | Change | Kept by | Status |
|---|---|---|---|---|---|---|
| F92 | states and `BondChange` | O3 was refused as not closed shell; so were nitromethane, nitric acid, SO2 and N2O | found: the lone pair of the middle atom, which pays for one electron of each end, was not known | `reactions.valence.shared_lone_pairs` | `test_lone_pairs_shared_by_two_neighbors` | fixed |
| F93 | `HydrogenTransfer` | C-O-H of an adsorbate gave its H away and kept an O with one bond | found: nothing looked at what the donor was left as | the ligand or molecule of the donor has to stay closed shell; surface atoms are free as before | `test_the_ozone_half_burns_a_methyl_to_the_observed_groups` | fixed |
| F94 | `closed_shell` | a carbon on a metal with three other bonds paired the electrons of two O | found: an atom on a metal could take any number of pi bonds | as many as its valence leaves | the same | fixed |
| F96 | `vsepr_directions` | on some machines an atom flattened into the plane of its three neighbors had no dangling bond | found: of two equally good fits the one with the smaller round-off won, which could point into the slab | the outward one of the equally good fits | `test_coplanar_bonds_leave_the_free_vertex_on_the_outward_side` | fixed |
| F97 | `embed_graph` with restarts | trimethylaluminum on two O of hydroxylated alumina, one CH4 gone: noise of 1e-13 A left an O-H at 1.19 A, not a bond, in 7 of 24 builds, and on a processor of the CI | found: a wrong bond counted as much as an inverted center, and round-off in the crowding chose between the two | of equally many faults the fewer wrong bonds; 100 of 100 builds have the bonds | `test_of_equally_many_faults_the_right_bonds_are_kept` | fixed |

### Choices worth knowing

- **`OxygenTransfer` is an overall step**: O3 leaves an O in a bond and goes as O2.
  The steps it stands for (O3 on the metal, `M-O-O-O-CH3`, loss of O2) come from
  `families="bond_change"`, which finds several times as many, most of them slow.
- **O2 is a singlet here**, as in the calculations compared with; the triplet it
  relaxes to is not followed.
- **Not covered**: oxygen atoms left on the bare oxide by O3, carbonates of the
  oxide itself, and a second metal from the gas on a burnt group.
- **On hydroxylated Al2O3(0001)** every state with the metal on one or two O
  has a structure, for both precursors, except the first adduct of
  trimethylaluminum, whose hydroxyl H comes 1.71 A from the Al. On three O, 10 of
  14 have none: most join O too far apart, and `placement` says so.

## C19: two minima that are mirror images by an exchange

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F95 | chains of minima | with `permutation_invariant`, two corners of a tetrahedron exchanged were now and then two minima: 12 of 300 times with noise of 1e-15 A, and on some processors of the CI | found: like atoms were matched after the best rotation of the numbering as given, and for a reflection there is no single best one | when the interatomic distances agree and the atoms do not lie on each other, `match_structures` finds the rotation from three atoms. Trying the orientation as given was not enough: the ends reach the comparison already rotated | `test_an_exchange_that_is_a_reflection_is_seen_whatever_the_round_off` | fixed |

## C20: two states of an adsorbate with the same sites and nearly the same energy

Nine or ten starts each of split H2 on Cu(111), Cu(110) and Pd(100), split O2 on
Pt(111), N2 on Ni(111) and CO on Pt(111), relaxed with EMT, a toy here.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F98 | `relax_candidates` | CO flat over an fcc and an hcp hollow of Pt(111), and CO turned end for end, were one minimum: 0.55 meV apart | found: the end state lists the sites, not which atom is on which, and the energies were within 10 meV | the two structures are laid on each other (`match_structures`), and no atom may be farther than 0.5 A from its partner | `test_states_that_share_sites_and_energy_are_one_only_if_they_lie_on_each_other` | fixed |

- **The limit is 0.5 A, not 0.3 A.**  Two copies of one H pair on Cu(111) were 0.31 A
  apart at fmax 0.02 eV/A, and 0.02 A at 0.002 eV/A: a flat potential, not another
  state.  The two CO are 1.5 A apart.  The other five cases are merged as before.

## C21: work shared out over processes

A half-reaction network of 33 states relaxed with EMT, a toy here, and the 92
structures of one of TiCl4, in 1, 2, 4 and 8 processes.  Neither fault was in a release.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F99 | `realize_network`, bands, `explore_network` with `n_workers` | stopped with a `TypeError` for ASE's EMT, also for a new one | found: the clean surface and the gas are relaxed first, by the process that was started, and an EMT that has calculated does not pickle; nor does a structure it is attached to | that process calculates with a copy; structures travel without their calculator. A calculator that was used before the call is still refused, with the reason | `test_a_network_computed`, `test_a_structure_travels_without_its_calculator` | fixed |
| F100 | `n_workers` | eight processes were slower than one: 8.6 s, and 3.3 s of it work | found: what is shared, 0.24 MB, was written to each process as it was started, which on Windows waits until that process reads it, a second later; they started one after another | it goes by a file; 2.5 s | `test_what_is_shared_does_not_travel_with_each_process` | fixed |

- **One process is slower than it need be** when NumPy's linear algebra has all cores:
  6.4 s for the 92 structures, 2.8 s with `OPENBLAS_NUM_THREADS=1`.  Processes that
  are started always have one thread.  Not set by the library: a calculator may want
  them.

## C22: several adsorbates relaxed like one

O on Cu(100) 2x2, one and two in the cell, relaxed with EMT, a toy here; formate
and ethylene with a model that keeps them whole.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F101 | `relax_candidates` with coverages, as first extended | a second call did not find the files the first had written | found: the name of an arrangement, `O@top1+O@top1`, was in the file's name, and ASE reads what follows `@` as the number of a structure in the file | `@` is replaced, and a name cut to 80 characters: that of sixteen O is 159 | `test_arrangements_relax_and_equal_minima_are_merged`, `test_a_full_layer_has_a_file_name_that_fits` | fixed |

- **EMT tears molecules**: CO on Cu(100) came apart and ethylene lost H. It has no
  parameters for bonds inside a molecule. `examples/surfaces/adsorption_and_coverage` relaxes O with it, not molecules.

## C23: processes for work that is done sooner without them

What one item costs where processes are used, and what starting them costs (Windows,
12 cores, Python 3.11).

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F102 | `n_workers` of the searches | the 24 804 arrangements of three CO on Cu(111) 3x3 took 0.5 s in one process and 1.5 s in two | found: two processes were started for any two items; starting two to four takes 1.1 s, eight 1.6 s | `min_items`, for each function by the time of its items | `test_small_searches_start_no_process` | fixed |

| Item | Time | Processes from |
|---|---|---|
| a distinct arrangement of `coverage_candidates` | 0.08 ms | 20 000 |
| a pair of sites of `bidentate_candidates` | 1 to 5 ms | 512 |
| a restart of `embed_graph` | 3 ms (21 atoms), 50 ms (157, 349) | 32 |
| a structure of `network_structures` | 30 to 200 ms | 32 |
| a site of `adsorption_candidates` | 63 ms (water, Cu(111)) to 2.4 s (ethanol, Cu(211)) | 200 atoms put down |

- **Sites cannot be counted alone.**  Ethanol by any of its atoms on the 14 sites of
  Cu(211) is 34 s of work.  A limit of 64 sites would have kept it in one process.

## C24: an inhibitor on silanols by Monte Carlo

DMATMS and HMDS on disordered silanols, 4.1 per nm2, rigid molecules.
The Monte Carlo and the cycles of this section were taken out of srxnkit afterwards, as out
of scope; code, tests and example are at commit `d027391`, the rules in
`docs/MSDEP_HANDOFF.md`.  F105 is still held by a test here.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F103 | insertion with several orientations tried | mean coverage 0.73 where the sum over states gives 0.637 | found: picking among those that fit favors crowded states, and `M / (N + 1) exp(-(dE - mu) / kT)` leaves that out | times the fraction that fits, and its inverse for a removal (configurational bias) | `test_two_molecules_in_each_others_way_against_the_partition_function` | fixed |
| F104 | the filter for the whole molecule | 0.54 instead of 0.637 | found: applied to insertions only, so the reverse of a refused step was allowed | the whole molecule must fit for a removal too, as in arXiv:2610.22911 | the same, with a parent molecule | fixed |
| F105 | `half_reaction_network` on a covered surface | "no O-H groups on the top of the slab" | found: the sides were parted at the mean height of all atoms, and the inhibitor lifted it above the silanols | the solid alone, when the slab has roles | `test_a_covered_surface_goes_into_a_network` | fixed |

- **The parent molecule changes averages only where nothing leaves.**  While molecules
  come and go, both inhibitors cover the same within the scatter.  Far above the reaction
  energy the larger stops earlier: 0.33 against 0.39 of the silanols, means of five runs.
- **The nitrogen of a silylamine is pyramidal** as it takes up the proton.  Put down
  planar, its alkyls lie on the neighboring hydroxyls and nothing adsorbs at all.

## C25: Al(CH3)3 and water in cycles on silanols

Rigid molecules, one or two hydroxyls for each aluminum, water for the methyls.
The Monte Carlo and the cycles of this section were taken out of srxnkit afterwards, as out
of scope; code, tests and example are at commit `d027391`, the rules in
`docs/MSDEP_HANDOFF.md`.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F106 | a molecule held by two atoms | never turned end for end (seen in review, before any run) | found: each end was let near its own site only, so the turned one counted as a clash | bonds are counted from the nearer of the two atoms, and both sites take their mean bond length | `test_two_different_atoms_hold_a_molecule_either_way_around` | fixed |
| F107 | names of the groups of several species | every group had the name of the last species | found: a generator read the name after the loop was over | the name is made when it is needed | `test_two_species_share_independent_sites` | fixed |
| F108 | aluminum between two silanols | never happened, 0 of 6 pairs | found: a whole Al(CH3)3 over both oxygens at once has no room for its flat methyls | in the example the bridge asks for room for what it leaves only: it forms from a molecule already on one of the two | check `growth.both_ways_to_bind` of the example | worked around |

- **In a small cell two sites are neighbors more than once.**  On a 2 x 2 lattice each pair
  is one across two boundaries: 8 places, not 4, and the exact average needs all of them.
- **A saturated layer of the inhibitor stopped growth altogether** on this surface, so the
  example gives a short dose: the numbers show how the comparison works, not what
  DMATMS does.

## C26: ligands of a bound precursor falling apart

Zr(NEtMe)3, Al(CH3)2 and Ti(OiPr)3 on the oxygen of (HO)3Si-O-, the cluster held
(`examples/networks/ligand_decomposition`).  Potential for the bands: 7net-nano-6.0.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F109 | `decomposition_network` without roles | amides of 12 atoms taken for the surface, one ligand of three reacted | found: the largest piece on the center was called the surface, and the cluster was smaller | the surface is the piece with a metal or a held atom, or one that runs through the cell; none: refused | `test_without_roles_the_surface_is_what_is_held` | fixed |
| F110 | a precursor built from random positions | one C-H of 0.81 A, and the result called sound | found: `embed_graph` keeps the length of a bond the start already shows, and two atoms started near each other by chance | `known_bonds=()` where the start is no structure | none | worked around |
| F111 | band of the methane loss from Al(CH3)2 | highest image at 7.6 eV, *not a result* | found: the methane of the last image stood lifted off, so the methyl left before its hydrogen came | `step_ends` leaves the molecule beside the center, `lift_A` 2.5 -> 0; the highest image is then at 3.2 eV | none | fixed |
| F112 | the saddle of F111 after the change | force stays at 0.08 eV/A; the dimer loses its negative curvature | found: the top images stand in a shallow intermediate, H-Al(=CH2)CH3, whose bonds neither end has; no saddle is there | `connected_path` relaxes a highest image with bonds of its own, and joins the chain there when it keeps them | `test_an_intermediate_at_the_top_of_the_band_joins_the_chain` | fixed |
| F113 | band of the propene loss from Ti(OiPr)3 | the search climbs 5 eV above its start | found, three: the band at 0.1 eV/A had not settled along the methyl torsions; the updated Hessian called a mode unstable (-1.1 eV/A^2) that was not (+0.45); computed anew, the direction of the start fitted a C-H stretch (+162) and was climbed | the sign of the curvature along the mode is measured every 0.2 A; after a new Hessian only unstable modes are followed; bands to 0.03-0.05 | `test_a_mode_that_has_become_a_stiff_bond_is_not_climbed` | the climb is fixed, the step is not: F114 |
| F114 | the first saddle of F113, by the dimer from a band at 0.03 eV/A | 1.99 eV, two imaginary modes, 16.8 and 1.8 meV; pushed along the second, the surface falls 0.04 eV in 600 steps and no saddle is reached | found: the band leads through an intermediate at 1.87 eV, the isopropyl 3.6 A from its oxygen, that 7net-mf-ompa does not have: relaxed with it, it goes to the product. The ridge beside it is almost flat with 7net-nano | by hand: C-O, C-H and O-H drawn together to the product, and the search from the top of that with 7net-mf-ompa; see below. With 7net-nano there is still no saddle | none; the verdict `transition.stationary_order` refuses the wrong ones | worked around |
| F115 | `first_order_saddle` from a point of order 3 on that ridge, 2.35 eV, where the dimer had converged to 0.0099 eV/A | two steps in 480 s | found: a new Hessian, 210 force calls, to start and every 10 steps; one push only, along one of the soft modes; 0.002 eV/A asked of a ridge that flat | it starts on the Hessian of the analysis and computes another only when that fails; where it stalls lower down, the dimer goes on to the force asked for; it pushes again while the order or the energy falls, 3 times at most | `test_soft_extra_modes_are_left_one_after_the_other` | fixed: 2.23 eV, one imaginary mode, 2397 force calls and three analyses |

- **The methane loss, in two parts** (F112), 7net-nano-6.0, `run.py --stage compute --state S2`:
  the H shift 3.21 eV, back 0.08; from H-Al(=CH2)CH3 the methane leaves over 0.29 eV, back
  0.93.  Both saddles have one imaginary mode and lead down to their minima.  Bands to 0.05
  eV/A, dimer to 0.02.
- **Two stages, checked once with real potentials**: Al-CH3 to H-Al=CH2, 7net-nano-6.0 and
  then 7net-mf-ompa (`mpa`), closed shells.  Barrier 3.21 and 3.26 eV, back 0.09 and 2.60 eV.
  The accurate saddle: 0.022 eV/A, one imaginary mode of 46 meV, both descents reach the
  minima.  It cost 691 force calls and one restart, for it lay 3.3 A away (the largest atom).
- **The propene loss in one step** (F114), 7net-mf-ompa (`mpa`), closed shells: the hydrogen goes
  to the oxygen the isopropyl leaves, over 2.24 eV, back 1.24.  0.0096 eV/A, one imaginary
  mode of 24.8 meV; FIRE from 0.2 A on either side reaches the reactant and the product.  O-C
  2.80, C-H 1.13, O-H 1.80 A: the bond to oxygen is broken before the hydrogen moves.  Not
  shown: that no saddle is lower, that a closed-shell potential describes so stretched a
  C-O bond, zero-point energy.  A conformer 0.03 eV below this reactant was met.
- **The package from the point of order 3** (F115): both pushes end on saddles of order 1, 2.235
  and 2.229 eV; the lower one, 0.0098 eV/A and 23.4 meV, is kept.  The one found by hand is at
  2.237 eV, and FIRE leads from both to the same two minima: on so flat a ridge a hundredth of
  an eV is what the force asked for leaves open.
- **L-BFGS of ASE from that ridge** went up and down by 0.08 eV for 335 steps; FIRE came down in
  122.  The descents of the package use FIRE.

## C27: barriers of the literature, by two potentials

H2 + Cu(111) of SBH17 (`examples/literature/metal_surface_barriers`), 18 atoms, the slab held:
band and saddle with 7net-nano, then `refine_barrier_with_calculator` with 7net-omni (`mpa`).

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F116 | the saddle refined with the accurate potential | from H-H 0.91 A and 0.1 eV/A the search went to 11 eV/A within 17 force calls, and ended on a saddle of two atoms apart (H-H 1.90 A) | found: the Hessian of the fast potential led it past the saddle, downhill along the mode; when the search noticed, it computed its own Hessian where it had been led, not where it came from | a search on a Hessian it was given that meets three times the least force so far goes back to that point and computes its own there, as does one whose Hessian stops predicting (`TrackedHessian.back`). On 240 starts with wrong Hessians, two analytic surfaces: 206 reached the saddle before, 237 after, none lost, a third fewer force calls. The case itself: H-H 0.89 A, 0.002 eV/A after 50 force calls | `test_a_search_led_astray_goes_back_to_where_the_force_was_least` | fixed |
| F117 | the verdict on it | a saddle 0.06 eV *below* the reactant, and only a warning that the descents miss an end | found: nothing compared the saddle with the ends | `transition.saddle_above_ends` fails when a saddle lies more than 2 meV below an end | `test_a_saddle_below_an_end_does_not_join_it` | fixed |

## C28: saddles on a Gaussian process

Model surfaces and metal adatoms (EMT), `examples/studies/saddle_search_cost/bench_surrogate_ts.py`; the numbers are
in `docs/surrogate_ts_report.md`.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F118 | first round, only the two ends known | the search stopped at an end: force zero, no negative curvature | found: with no data between the ends the highest image was the one beside the higher end | the band is done only when every image is near data and none could be higher by two standard deviations | none; the Hessian refuses the point | fixed |
| F119 | LEPS in space, band only, start 1 | converged 2.6 A from the saddle, in the exit valley: 0.0077 eV/A, one negative curvature | found: the valley is so flat that its force is under the limit all along | by the oracle's Hessian the stationary point must be within 0.1 A, and the energy above both ends | `test_a_flat_valley_is_no_saddle` | fixed |
| F120 | LEPS from images with atoms at 0.12 A | one image stayed in the wall for 25 evaluations, up to 2e4 eV | found: energies over the cap enter with a large noise, so the surrogate hardly pushes back | such an image goes back between its neighbors, and along the true force if the wall is there too | `test_a_start_through_a_wall_comes_back` | fixed |
| F121 | Cu exchange, start 4, no prior | not found in 80 evaluations: one image strays where atoms overlap, 2 to 7 eV above the ends, and is computed there again and again | found: that is under the cap of 10 eV, so the image is not taken back | nothing: a remedy chosen on a reported case would not be tested by it; a prior, or inverse distances, avoid it | none; it says `converged=False` | open |
| F122 | LEPS in space, evaluations spent as the order check refused the point | `TypeError` in place of a result | found: the last structure had taken the place of a known one, and the surface was returned without a new fit | the surface is fitted before it is returned; no round begins with no evaluation left | `test_no_success_is_claimed_without_the_evidence` | fixed |
| F123 | Muller-Brown in two steps on splines, starts 3 and 4 | not found in 80 evaluations; the misfit had grown to 681 times the noise | found: structures evaluated beyond the knots, where there is no function, could only be taken for misfit | the knots are continued to such a structure and the model is conditioned anew (12 of 12 starts after it, 10 before) | `test_what_a_model_cannot_be` | fixed |

## C29: workflows from the browser

Every task of `srxnkit.studio.runner` on small cells (Cu, Pt, EMT).

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F124 | `buried_volume` of a top site of Cu(100), 2x2, two layers | `ZeroDivisionError`; at 1e-7 from a half turn no error, but a matrix 0.1 away from a rotation | found: the nearest atom lies below the site but for 1e-9 of round-off; `rotation_onto` took this for no half turn and divided by 1 + cos, which is zero there | near a half turn 1/(1 + cos) is computed as (1 - cos)/sin^2, and within 1e-8 of it the turn is taken as a half turn | `test_nearly_opposite_directions_are_no_division_by_zero` | fixed |

## C30: Al(CH3)3 on hydroxylated alumina, hand-off and force-biased walks

Clusters of 24 atoms; walks and bands with 7net-nano, saddles with 7net-omni
(`examples/studies/tma_on_alumina/handoff.py`, `examples/studies/tma_on_alumina/force_bias_walk.py`).

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F125 | the step from Al(CH3)3 beside the OH to the adduct | a "barrier" of -1.14 eV | found: with the accurate potential the reactant relaxes into the adduct, so there is no saddle to find, and the search went to one elsewhere | the example drops a saddle below a minimum, and one whose ends relax to the same bonds; the step says why and stays `converged: false` | the check `handoff.data`; no test of the example | fixed |

- **A force-biased walk found fewer changes of bonds than molecular dynamics** for the same
  4000 evaluations a walk.  Walks with at least one change, Langevin, exponential form, tent
  form: 4, 1 and 2 of 6 from the free molecule (550 and 700 K); 3, 0 and 0 of 4 from the
  adduct (700 K).  No method moved a proton.  Assumed, not checked: atoms that move
  independently carry a whole methyl slowly.
- **The candidates are not saddles**: the ends of most, minima with 7net-nano, relax to the same
  bonds with 7net-omni.  A search should run on the potential that verifies it.

## C31: networks of Al(CH3)3 and water on hydroxylated alumina

Al2O3(0001) under an O plane with an H on every O, 2x2, 88 atoms, the default families; bonds
and starting structures only, no energy.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F126 | Al(CH3)3, depth 2 | over 500 states | found: protons moved between hydroxyls without the precursor, 267 states by themselves | `HydrogenTransfer.adsorbate_only`; depth 3 has 210 states | `test_the_default_steps_on_alumina_are_those_of_the_precursor` | fixed |
| F127 | the same, methyls; water without roles | bonded to Al under the O plane; 102 of 157 states of Al(CH3)3 had no structure with their bonds | found: every cation under a hydroxyl was taken for a free site, with six oxygens too | `saturated_cations` are not reactive | the same, `test_which_cations_have_a_free_site` | fixed |
| F128 | Al on three oxygens | 9 of 14 states had wrong bonds | found: the three oxygens were not around one hollow | `fit_sites` leaves them out by the slab's own positions, except where an oxygen turns about its one bond | the same, `test_atoms_that_turn_about_one_bond_are_not_held_against_a_place` | fixed |
| F129 | the same with `families="bond_change"` | one step does not end in 110 s | found: every hydroxyl is tried before the copies are merged, and a metal takes any number of bonds | edits that the operations of a state make of each other are tried once and counted for all (`reactions.edit_symmetry`): 2.3 s where the code before took 45 s on the same machine, with the same 238 states and paths. A first version compared whole edits: 11 s here, but four times slower than before on a slab with six operations; now the sites of the bonds are compared, and no slab tried is slower by more than a sixth | `test_symmetry_leaves_out_edits_but_no_path` | fixed |
| F130 | water on Ti-Cl of TiO2(110), and on O-Zr(C5H5)Cl2 | no HCl left the Ti, without a word; the Zr raised `ValueError` | found: the first `saturated_cations` counted the ligands that leave: Ti has five oxygens and the Cl, Zr five carbons of the ring | ligands that may leave take no site, and a cation that holds one stays reactive. TiO2(110) has two states without the Cl, not the three of before F127: the third had a hydroxyl on a Ti with six oxygens | `test_water_takes_off_a_ligand_that_fills_the_last_site` | fixed |

## C32: steps of TiN deposition from Ti(N(CH3)2)4 and NH3 on Si(100), without templates

Thirteen steps read from the figures of Jafari and Zimmerman, Phys. Chem. Chem. Phys. 20, 7721
(2018), asked of `families="bond_change"`, one step from each given state; 4x4 surface cells,
one OH or NH2 on every top Si; bonds and unrelaxed structures only, no energy.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F131 | NH3 on Si-OH, H2O leaving | the step is not made | found: Si-O is a bond of the framework, Si is substrate by its role, and with both opened the H2O stays, its O being framework | `displace_groups`: the group is no framework, and the Si trades that one bond | `test_a_group_leaves_as_another_takes_its_place` | fixed |
| F132 | H from a methyl to an amide on the next Ti | the direct step is not made; a relay through a surface NH ends in the same state and hides it | found: the two atoms are 6 or 7 steps apart, the default is 5 | `touching` joins ligands that reach each other in space; a state reached says nothing of the bonds that changed, compare the edge's label too | `test_ligands_meet_in_space_whichever_way_they_point` | fixed where the N are 3.84 A apart |
| F133 | N2(CH3)4 from two Ti with no N between them | not made with `reach_A=4.0`; with 4.2 cut off at 5000 states | found: the next N is 4.12 and 4.18 A off, not relaxed, and the structure made has the Ti 7.65 A apart, too far for `touching`; on neighboring sites (Ti 5.70 A apart) the two N are still 3.92 A apart and the surface N 4.47 A | none; the thresholds were left as they are | none | open |

## C33: steps of CH3SiCl3 and NH3 on silicon nitride, without templates

Twelve steps between the structures of Zenodo record 25610231 (2x2 cells of 184 to 220 atoms),
asked of `families="bond_change"` with `touching` and `displace_groups`, one step from each
given state; bonds only, no energy.  A step counts when it is made with the atoms of the
record.  Before the change 6 of 12, and that is the score on a system not seen before; 9 of 12
after it, with the system known.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F134 | HCl, CH4 or H2 from a silicon on two or three N and an NH2 near it | six steps not made, with an H 2.0 and 2.4 A from its partner | found: `touching` left out every ligand that several atoms tie to the slab, and with the silicon its Cl and CH3; a metal is no part of a ligand, so titanium amides did not show it | what hangs by one bond from such a ligand turns about its end of the bond, the rest reaches from where it is; no threshold was changed | `test_what_hangs_from_an_atom_held_at_several_places_turns` | fixed for three of the six |
| F135 | the other three: CH4 from Si on two N, from Si on three N, and from two neighboring Si-CH3 | not made | found: 0.42, 0.50 and 0.81 A beyond the van der Waals radii with the silicon in its place | the radii are left as they are; `touching_slack_A` adds to them where asked. With 0.85 A all three are made, chosen with the distances known, so it says nothing of other systems | `test_ligands_that_do_not_quite_meet_do_with_slack` | open by default, `touching_slack_A` gets around it |

## C34: what `trusted` said of results its own verdicts denied

Found by reading every verdict that is a warning, and the stored results of `literature/metal_surface_barriers` and `literature/deposition_barriers`.
A verdict that says the number is not the one asked for is a failure; one that says it may be
less accurate, or that something was left out, stays a warning.

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F136 | `transition.connects_endpoints` | `trusted: true` for N2 + Ru(0001), whose descents reach neither end, beside "its energy is not this reaction's barrier"; four stored results in all | found: a missed end was a warning, and only failures count | a failure; the four judged again from the stored `reached`, no energy changed | `test_connection_is_judged_side_by_side`, `test_a_hop_with_a_rest_half_way_has_a_saddle_on_each_side` | fixed |
| F137 | levels and barriers of networks, spin, the lowest relaxed structure | the same with `network.clean_surface`, `network.reactants`, `network.refined_ends`, `mlip.spin_coverage`, `relaxation.minima` | found: as F136 | failures; the last only when the lowest structure is no minimum | `test_levels_over_a_surface_that_changed_are_not_trusted`, `test_levels_over_reactants_that_fall_apart_are_not_trusted`, `test_a_band_whose_ends_became_other_states_is_no_barrier_of_its_step`, `test_radicals_without_spin_are_reported`, `test_the_lowest_structure_has_to_be_a_minimum` | fixed |
| F138 | a step joined by a chain | after F136 the first band, which missed an end, would have failed a barrier that is the chain's | found: the verdicts of both are kept | the band's miss is noted, the chain is judged | `test_a_chain_answers_for_a_band_that_missed_the_ends` | fixed |
| F139 | an empty `GuardReport` | trusted, as in the file of a `connected_path` stopped half way | found: the worst of no verdicts is `PASS` | not trusted; `checked`; the studio shows `UNKNOWN` | `test_a_report_without_a_check_is_not_one_that_passed`, `test_a_run_that_checked_nothing_did_not_pass` | fixed |
| F140 | two ends with the same bonds, `identity="bond_graph"` | both descents of a sound hop were named `initial` | found: the first end that was alike was taken | the nearer of the two | `test_only_a_minimum_is_failed_for_an_imaginary_mode` | fixed |
| F141 | the log of a sound saddle | `FAIL vib.imaginary_modes`, then `True` | found: the check for minima ran and logged before its verdict was dropped | it is not asked at a saddle (`expected_order`) | the same test | fixed |

- **Not covered**: with `descend=False` nothing says whether the saddle joins the ends, and with
  `verify=False` nothing counts its modes; `trusted` then speaks of the checks that ran.
- **A `workdir` of a network run made before** keeps the old severities when it is taken up
  with `resume`: its records are read, not judged again.

## C35: which srxnkit made a result

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F142 | `validation.provenance.record` | a run started in another repository carried that repository's commit, and nothing said which commit of srxnkit computed it | found: git was asked about the current folder | `srxnkit` has the version, commit and `dirty` of the library's own files, `working_folder` those of the folder; an installed copy says `unknown`, also below a repository that does not hold it | `test_the_commit_of_the_library_is_not_that_of_the_folder_of_the_run`, `test_a_changed_library_is_said_to_be_changed` | fixed |

- **`resume` still compares the version, not the commit**: between two commits of one version a
  network run takes up what the first computed. The record of each item now says which.

## C36: fewer force calls to a saddle

H2 on Cu(111) (10 atoms move) and the loss of CH4 from Al(CH3)3 on an Al-OH (15), with a small
machine-learned potential; five starts each, the first images bent by 0.05 A at random.  Before: a
loose band by FIRE, then `refine="eigenvector"`.  After: `optimizer="lbfgs"` and
`refine="surrogate"`.  Calls of the search, without the order check and the descents:

| Step | Before, five starts | After, five starts | Median |
|---|---|---|---|
| H2 + Cu(111) | 506, 522, 764, 518, 490 | 152, 166, 151, 150, 129 | 518 to 151 |
| loss of CH4 | 1971, 1674, 2289, 2433, 1684 | 320, 280, 354, 316, 323 | 1971 to 320 |

Of the CH4 step all ten are the same saddle within 1 meV.  Of H2, three of five were the saddle
before and all five are after (F147), one of them 6 meV high: at the 0.02 eV/A asked for it was
still on a flat ridge, and followed to 0.002 it moves 0.29 A to the energy of the others.

Five steps not used to write the search, one start each but five for N2.  The CH4, H2O and SiH4
barriers are the same within 0.3 meV, that of DIPAS is 7 meV higher:

| Step | Before | After | The right saddle, before and after |
|---|---|---|---|
| CH4 + Pt(111) | 714 | 320 | yes, yes |
| H2O + Al-CH3, loss of CH4 | 1369 | 568 | yes, yes |
| DIPAS + OH, loss of H2 | 2868 | 542 | yes, yes |
| SiH4 on a dimer of Si(100) | 1086 | 154 | yes, yes |
| N2 + Ru(0001), median | 973 | 392 | 5 of 5, **3 of 5** (F149) |

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F143 | `refine="eigenvector"`, loss of CH4 | the Hessian was computed 12 times, 1080 of 1783 calls | found: atoms turn about each other, a straight step stretches stiff bonds, the updates then predict the change of force wrong by all of it, and the trust radius collapses or the force stalls; each time the Hessian is computed anew | `refine="surrogate"`: no full Hessian on the way; the old way stays | `test_the_calls_grow_less_than_the_coordinates` | fixed with the option |
| F144 | `eigenvector_following` | a flat place with a lowest curvature of +0.004 eV/A^2 was called a saddle | found: with a Hessian made of updates the sign along the mode was not measured; one of 1500 random starts on sums of Gaussians did the same | measured before it converges; none of 1500, for 3 % more calls | `test_updates_alone_do_not_make_a_saddle` | fixed |
| F145 | `davidson_lowest` for the second mode | a second negative curvature of -0.43 eV/A^2 missed in 9 of 25 tries | found: the start had almost nothing of an unsymmetric mode, and small denominators sent the next directions astray | half of the start random, six products at least, a larger least denominator; none missed in 40 | `test_a_second_negative_curvature_is_left_and_a_minimum_is_no_saddle` | fixed there; the order check still decides |
| F146 | `surrogate_following` in 45 coordinates | climbed 5 eV up a stiff direction | found: it went on along a mode whose curvature had become positive | such a mode is measured again; a mispredicted step to a larger force is learned from and not taken | `test_the_calls_grow_less_than_the_coordinates` | fixed |
| F147 | descents from the saddle of H2 on Cu(111) | `transition.connects_endpoints` fails in some runs that found the right saddle | found: saddle and way down lie on a mirror plane and lead to a second saddle 4 meV lower, between two products that are mirror images; which of the two is reached is chance, and only one is the end that was given | the descents are as they were; an end that one symmetry operation has moved counts as reached (F153) | `test_ends_that_one_operation_has_moved_are_reached_and_said_to_be_images` | fixed with F153 |
| F148 | `optimizer="lbfgs"`, N2 on Ru(0001) | the force of the band went from 0.5 back to 17 eV/A; it ended on another path, or not within 3000 calls, in two starts of five | found: the memory is of a surface the images have left; shorter steps or forgetting the pairs moved the failure to other starts | the band is put back as it was with the lowest force and FIRE goes on, once the force is ten times that or has not fallen for 15 steps; all five starts then end, not all on the right saddle (F149) | `test_a_band_lost_by_the_stepper_with_a_memory_goes_on_from_its_best` | fixed |
| F149 | the same step, both options | two starts of five ended on saddles of other steps, 0.15 and 1.65 eV against 1.32 | found: each option loses some; a FIRE band with `refine="surrogate"` ended on another saddle in one of five, `refine="eigenvector"` after it in none | nothing yet: `trusted` is false for both, as it is for the right ones here, and neither option is the default | | open |

- **Not made cheaper**: the order check (two calls for each coordinate) and the descents.  They
  are now most of the bill, 950 to 3500 calls here.
- **Not seen without a full Hessian**: a methyl torsion of 1.5 to 6 meV, whose Cartesian curvature is
  within the noise.  The order check finds it, and the pushes off it that follow cost several
  hundred calls more, as before.

## C37: a band for an atom that counts as substrate

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F150 | `minimum_energy_path(interpolation="fragments")`, a Cu atom on Cu(100) | `ValueError: max() arg is an empty sequence`; `"idpp"` did the same where its images were not sound | found: bonds do not tell the atom from the slab, so no piece was left to turn; the numbering of the ends had met the same error and passed over it as another one | nothing to turn is a straight motion, then polished and checked as before; nothing to number is said first | `test_an_atom_that_counts_as_substrate_still_gets_a_band` | fixed |

## C38: what a descent that missed its end has reached

Of 38 saddles found for seven steps with a small machine-learned potential, an independent check
calls 34 right. `trusted` was false for 12 of them, all by `transition.connects_endpoints`, and
for all of the 4 wrong ones.

| Step | Not trusted, though right | What the missed side is |
|---|---|---|
| H2 on Cu(111) | 2 | the given end moved by a symmetry of the slab, within 0.01 A and 1 meV |
| CH4 on Pt(111) | 2 | the pieces on like sites, another pair of them, 25 meV higher |
| N2 on Ru(0001) | 8 | on both sides an intermediate: N2 lying on the metal, 0.13 eV over the end, and two N that share two Ru, 0.75 eV over it |

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F151 | `transition.connects_endpoints` | "an intermediate minimum" for a mirror image of the end, "a different event" for a saddle of the step between two intermediates | found: the verdict knew only that an end was missed | `end_relations`: the relation of each side to its end, and whether the bonds that change are those of the step. All 34 right ones are of the step and none of the 4 wrong ones; `trusted` was left as it was here (F153) | `tests/atoms/test_end_relations.py`, `test_a_missed_end_is_worded_by_what_was_reached_and_fails_all_the_same` | fixed |
| F152 | `graphs.bonds.molecule_bonds` | H2 at its length of 0.75 A has no bond, nor F2 at any | found: 1.2 times the radii is 0.744 A, and 1.37 A for F2 (1.42 A) | the two pairs have the length of their molecule, `MOLECULE_BOND_A`, in every bond rule. Of the 162 molecules of the G2 set only F2 changes its bonds; the 76 sides of the 38 saddles reach what they did, and five searches that make or break H2 took the same calls | `test_the_molecules_longer_than_their_radii_are_bonded` | fixed |
| F153 | `transition.connects_endpoints` | one saddle of H2 on Cu(111) trusted in one run and not in another, by which of two mirror images the descent fell into | found: an end counted only where it was given | an end that is `"symmetric"` counts as reached, when one operation lays both ends on the sides. Of the 38, the one saddle that led to an image is now trusted; N2 and CH4 are not, nor any of the 4 wrong ones | `test_ends_that_one_operation_has_moved_are_reached_and_said_to_be_images`, `test_the_saddle_of_a_hop_is_that_of_a_like_hop_and_of_no_other` | fixed |

- **The two lengths were chosen on these 38 results**, where no pair but of metals lies between 1.21
  and 1.45 of the radii. No answer changed with 1.25 and 1.30 for the first and 1.40 to 1.60 for
  the second; with 1.21 and less for the first, H2 becomes `"undecided"`, and nothing wrong.
- **One operation for both ends**: with one of its own for each side, a hop to a near site passed for
  the hop to a far one, as all sites are alike. For Au on Cu(110) (EMT) the hop along the row is
  now `"yes"` for the hop the other way, and not for the one across the row. An end off the
  substrate, H2 above the slab, has no site and is compared by its bonds.
- **`"same"` is no closer than `reached`**: these searches compared ends with
  `identity="bond_graph"`, which exchanges active surface atoms too. One side of a wrong H2 saddle
  is `"same"` as the final end from another site, 0.21 eV below it: read `energy_over_end_eV`.
- **Not told apart**: other steps in which only bonds to the substrate change (`"no_change"`), and like
  sites that differ below the first layer, fcc and hcp hollows, which are both `"same_sites"`. The
  energy over the end is given beside it.
- **Atoms that count as substrate**, as a metal atom on its own metal, have no bonds to compare:
  the relation is `"same"`, `"symmetric"` or `"undecided"`.
- **`elementary` was not widened with `trusted`**: `barrier_between`, `refined_bands` and the
  hand-off read `reached`, which names no image. A step passed by symmetry is therefore trusted
  and not elementary: with `connect=True` a chain is searched for it, and without it the barrier is
  that of the band's top. Its saddle and the ends given are not one path, and a refinement starts
  from all three.
- **The lengths above are of before F152**: H2 was then at 1.21 times its radii and is now at 1.01
  times its own length, so the first length no longer has to be above 1.21 for it.

## C39: a cancelled job that reads as failed

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F154 | `studio.jobs.JobManager.cancel` | the status of a cancelled job was `FAILED`, once on CI (Linux) | found: the signal goes to the run and its worker processes at once; when they end first, the run takes it for an error and writes so. The CI log does not have the run's own, so that this was the order there is inferred | a run that is cancelled before it has said how it ended is recorded as `CANCELLED`, whatever it writes after; one that had failed or succeeded stays as it is. With the workers ended first on purpose, 11 of 12 runs failed before and none of 12 after | `test_a_run_that_failed_by_being_cancelled_was_cancelled` | fixed |

- **The log and the results of such a run still say that a worker process ended**: they are written by
  the run, which could not know.

## C40: the barriers of a network from the studio

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F155 | `studio.tasks.reaction_network`, `side="bottom"` | the states of the lower side were built with the gas above | found: `network_structures` was called without `normal` | the side is passed on | `test_a_network_on_the_lower_side_is_built_below` | fixed |
| F156 | `paths.spline_maximum`, from a band of a network | "index must be an interior image" instead of a band that says it has no top inside | found: an end is the highest image, as when it is given off its minimum; the refinement asked the spline for the top beside it. Seen for HCl + Br on Morse pairs of equal depth (4.4 eV, valence penalty 3 eV) | nothing is refined there: the path comes back with no saddle, its barrier from that end is 0, and `transition.band_interior_maximum` says why | `test_a_band_that_only_goes_down_has_no_saddle` | fixed |

- **By-products**: `realize_network` needs a structure of each, which a page has no way to ask for;
  they are taken from the end of the step that makes them.
- **No toy network here gave a barrier of one band**: the test of a sound one goes through a chain of
  steps, and that of the refinement takes a band as if it were one step.
- **Only toy potentials and EMT were run**: no network of a real precursor with a machine-learned one.

## C41: descents in fewer force calls

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F157 | `saddles.lanczos_lowest`, `curvature_method="lanczos"` | a soft negative curvature was missed in 1 to 3 % of random starts on an eclipsed butane, CH3SiCl3 and neopentane; on a diamine of 24 atoms 93 % of the runs ended without convergence | found: it stops when its value sits still, which it does before the soft mode has come into the subspace; and that it had not converged was dropped | `curvature_method="krylov"` stops by the residual or with every direction taken: none missed in 1,500 starts. `cycles` has `curvature_converged` for the old one | `test_krylov_does_not_stop_beside_a_soft_mode` | fixed: `"auto"` above 90 coordinates and the relaxations of `surfaces`, `atoms.tfmc` and the studio take `"krylov"`; `"lanczos"` stays for who asks for it |
| F158 | `saddles.minimize(optimizer="lbfgs")`, while it was written | 94 steps where FIRE took 29, from the saddle of Cu on Cu(111) | found: where the energy curves down no pair gives a step length, and each step was as short as the first | the steps there double (`LimitedBFGS.growth`); a band keeps 1 | the comparison below | fixed |
| F159 | the same | no gain for CH3SiCl3, neopentane, ethanol: FIRE did most of it | found: one step too long over a stiff bond was taken for a lost minimization | a step that goes up is taken back, and the next ones are at most half as long | `test_lbfgs_takes_back_a_step_that_went_up_and_gives_way_to_fire` | fixed |

- **What the change of the default costs** (F157, 2027-01-02): adatoms on slabs of Cu(111) with EMT at rest, 99 to 153
  coordinates, 25 random starts each. `"lanczos"` took 16 to 19 calls and missed the lowest curvature of O on a
  bridge, -0.22 eV/A^2, in one start, which it called converged; `"krylov"` took 22 to 32 and missed none of 100.
- **Force calls of both descents of one saddle**, and those with `QUICK_DESCENT`. All but
  SiH3NH2 + H2O ended on the same minima, within 1.3 meV and never more than 0.02 meV above. The
  saddle of TMEDA had not converged.

| Saddle | Potential | Atoms that move | FIRE, Hessian | L-BFGS, Hessian | `QUICK_DESCENT` | Fewer |
|---|---|---|---|---|---|---|
| Cu Cu100 | EMT | 10 | 236 | 155 | 83 | 65 % |
| O Cu100 | EMT | 10 | 271 | 170 | 86 | 68 % |
| N Pt100 | EMT | 10 | 328 | 175 | 91 | 72 % |
| Au Cu110 row | EMT | 10 | 238 | 181 | 90 | 62 % |
| Cu Cu111 fcc-hcp | EMT | 10 | 182 | 157 | 79 | 57 % |
| ethane rotation | MMFF94 | 8 | 262 | 142 | 75 | 71 % |
| butane anti-gauche | MMFF94 | 14 | 1013 | 259 | 157 | 85 % |
| butane syn | MMFF94 | 14 | 863 | 258 | 155 | 82 % |
| CH3SiCl3 rotation | MMFF94 | 8 | 678 | 161 | 98 | 86 % |
| neopentane methyl | MMFF94 | 17 | 621 | 297 | 166 | 73 % |
| TMEDA | MMFF94 | 24 | 2638 | 529 | 355 | 87 % |
| pentane | MMFF94 | 17 | 1234 | 371 | 250 | 80 % |
| ethanol OH | MMFF94 | 9 | 390 | 195 | 128 | 67 % |
| diethylamine | MMFF94 | 16 | 1291 | 331 | 219 | 83 % |
| NH3 inversion | 7net-nano | 4 | 112 | 68 | 32 | 71 % |
| HCN-HNC | 7net-nano | 3 | 170 | 70 | 40 | 76 % |
| SiH3NH2 + H2O | 7net-nano | 10 | 1076 | 429 | 543 | 50 % |
| O Pt111 | 7net-nano | 5 | 169 | 100 | 68 | 60 % |

- **SiH3NH2 + H2O ended 8 and 40 meV lower**, with the bonds of the other ends but the two molecules
  0.6 and 1.6 A away from there. The least curvatures are about 0.005 eV/A^2 on both, as small as the
  noise of this potential in single precision. `identity="positions"` would call them other minima
  than given ends, and the path untrusted; `"bond_graph"` would not.
- **The missed modes were counted on the quadratic form of a force field's Hessian**, without the noise
  of forces.
- **Not tried**: a real precursor on a surface, a DFT code, and saddles with a second soft negative
  mode beside a stiff one. The default stays, and the networks do not take the option.

## C42: a network explored on the lower face

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F160 | `networks.explore_network`, a network of `side="bottom"` | molecules were placed and moved as if the gas were above the slab. In the run that showed it, TiCl4 on hydroxyls of a slab turned upside down came to rest level with their hydrogens | found: the way to the gas, `normal`, was a keyword of each stage with the top for a default, and `explore_network` neither had nor passed it. F155 was the same in the studio | the network keeps `normal` from the side it was made for, and each stage goes by it | `test_a_network_is_computed_on_the_side_it_was_made_for` | fixed |
| F161 | `explore_network`, `explore_gas_network` | `families`, `separation_A` and `separation_tries` of the bands could not be given | found: each setting was copied by hand from one function to the next | the settings of exploring are a kind of those of the bands and are handed on as one record | `test_exploring_gives_its_bands_every_setting` | fixed |

- **Results from before** of `explore_network`, `realize_network`, `network_bands`,
  `network_structures` or `released_molecules` on a lower face, without `normal=-1.0`, are of
  misplaced molecules and should be computed again. Those of the top face do not change.
- **The first test was wrong** and failed in CI: it compared the levels and heights at rest of the
  two faces. On this crowded slab and toy potential, 1e-7 A in the slab changes where TiCl4 comes
  to rest, by up to 2.1 eV and 0.6 A, on the top face as well. The test now reads which way each
  molecule is placed.

## C43: verdicts of a network lost on the way up

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F162 | `GuardReport.absorb` | a report that absorbed the `guards` of a network stayed trusted although a step in them had failed | found: the results of `networks` hold a `GuardReport`, those of `atoms` its plain data, and `absorb` took only the latter and passed over anything else without a word | it takes both | `test_a_verdict_round_trips_through_its_dict_and_absorb_keeps_severity` | fixed |

- **How it showed**: a new example refined two bands, printed a FAIL and closed with "all checks
  passed". Nothing in the package or the other examples hands `absorb` a `GuardReport`. Code that
  absorbed `explore_network(...)["guards"]` or that of the other `networks` functions should be run
  again.
- **The step that failed** was HBr + Cl to BrCl + H on a LEPS formula, whose pass is 0.007 eV above the
  products. Its search from the saddle of a similar potential met the default `fmax` after 3 force
  calls, where it began, and both ways down led to the start. With `fmax` 0.01 and 0.003 it goes 0.1
  to 0.2 A on, to the same 1.669 eV, and connects the two ends. The default was not changed.

## C44: radicals of a main-group metal in the gas

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F163 | networks on a surface with `closed_shell_release`, the default | Al(CH3)2, Al(CH3)(OH) and Al(CH3)2(OH2) left as gases, each with an odd number of electrons | found: `closed_shell` judges the ligands and does not count the electrons of the metal, which a transition metal needs | a molecule without a transition metal leaves only with an even number of electrons | `test_a_main_group_metal_does_not_leave_with_an_odd_electron` | fixed |

- **Networks from before** of aluminum, zinc or another main-group metal, with decomposition or two
  gases, may hold such states; none was in those with one precursor and the known kinds of step.
- **Not changed**: `closed_shell` itself, the gas-phase networks, and that Al(CH3) with an even number of
  electrons may leave.

## C45: transitions on metals found, computed and learned from

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F164 | `export.msdep_handoff`, Pt hopping on Pt(111) with EMT | the saddle, verified with one imaginary mode, was handed on as one with none, and the step as not converged | found: modes above -50 cm^-1 were taken for noise whatever the verification said; a heavy atom on a flat way has a softer one | `path_fields` hands on the floor the saddle was verified with, and `step_record` counts from it; without one the bound is as before | `test_a_heavy_atom_has_a_soft_imaginary_mode` | fixed |
| F165 | `surfaces.approach_profile`, metal atoms leaving metals with EMT | 31 of 83 adsorptions seemed to have a barrier of 1 to 5 meV | found: the slab went back to its own shape evenly over the whole way, and was still bent when the atom was gone | the slab is let go sooner as well, and the way of the least rise counts; the tolerance of 1 meV is as it was. All 83 are without a barrier | `test_a_slab_that_stays_bent_is_not_taken_for_a_barrier` | fixed |
| F166 | `export.measure_transition`, "O-H breaks" and "N-H breaks" on six metals | a trusted record of a bond breaking in which none broke | found: with EMT both molecules fall apart while the start is relaxed, so both ends had the bonds of the end | `breaks` names the pairs; when the relaxed ends do not differ in them the record fails as `other_step`, and ends that came to one minimum as `same_minimum`, before any search | `test_a_step_is_what_its_relaxed_ends_say` | fixed |

- **F165 and F166** were in code of this case, before it was merged; F164 was in the library before.
- **EMT for bonds of molecules**: C-O and C-N stay whole on a metal, but the reaction energy of breaking them is below 0.03 eV,
  which is not physical. The bonds that break in the study are those of metal dimers.

## C46: sound steps that did not reach the catalog

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F167 | `atoms.relax_to_minimum`, H2O, NH3 and H2S on metals and oxides with 7net-nano-6.0 | 20 of 103 steps refused before any search, as an end was no minimum | found: the relaxation takes a curvature above -0.01 eV/A^2 for zero, which for H is an imaginary mode of 6 meV, and the analysis refuses 1 meV | where the analysis counts an imaginary mode, the structure is pushed 0.1 A along it both ways and goes down again. From the ends that were stored, 16 of the 20 pairs are minima now, up to 46 meV lower; four keep a mode of about 2 meV and are refused as before, and larger pushes did not help them | `test_a_light_atom_does_not_stay_on_a_soft_top` | fixed, four left |
| F168 | `export.path_fields`, hops on Cu(211) and an exchange on Pt(100) with EMT | seven trusted steps were left out of the catalog | found: a descent on a symmetric copy of its end passes the verdict, when one operation lays both ends on the two sides, but the hand-off compared names | the verdict `transition.connects_endpoints` decides in the hand-off too | `test_one_symmetric_copy_of_both_ends_connects_them` | fixed |
| F169 | `surfaces.approach_profile` and `export.measure_approach` of a molecule | no wrong result is known, as only atoms had been lifted: the far state kept the bound shape, too high in energy, which hides a barrier, and lacked the modes of the molecule | found by reading | `free` gives the shape it has alone, and the modes of the far state are those of the slab and of the free molecule | `test_a_molecule_takes_its_own_shape_far_away` | fixed |

- **Left out with a reason.** Two dimers with next to no barrier back stay out of the catalog, which names
  them and `small_reverse_barrier`. `MIN_REVERSE_EV` is as it was.
- **A first approach with a barrier.** C2H2 on Ag(111), 7net-nano-6.0: 0.027 eV on the way in and 0.165 eV back,
  one imaginary mode (126i cm^-1), both descents. The straight way rises by 0.64 eV, so its top is a poor start: that
  search failed and the band of 9 images found the saddle, 3416 force calls in all.
- **Approaches that only look steep.** For C2H2 on Cu(100) and Ag(100) and C2H4 on Cu(100) the straight way rises
  by 0.11 to 1.11 eV, and the search, with 5 images, ended 0.03 to 0.09 eV below the far state. None is trusted.

## C47: fewer force calls from a guessed saddle

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F170 | `export.measure_transition` with a `guess`, all steps of the example `studies/transition_learning` | `force_calls` left out 110 to 230 calls of each search, so that a start from the model seemed cheaper than a band (8805 against 9237 calls on 26 held-out searches); it was dearer, 12937 | found: the function that refined the guess relaxed both ends again, which were relaxed already | `find_saddle` takes the ends as they are, and the bands between two images are counted too | `test_every_force_call_of_a_search_is_counted` | fixed |

- **Where the calls went.** A search from a guess computed the whole Hessian at its start, again on the way, and
  after each of two restarts. 13 of its 15 failures on the training steps were steps for which the band finds no
  trusted saddle either, most of them on Cu(211).
- **What is done now.** The guess is followed on a surrogate that knows the two ends
  (`surrogate_following`), for 80 calls at most: 1.5 times the longest search that succeeded on the training steps.
  It is not started again, and what it finds below an end is given up before its modes and descents
  (`stop_below_ends` of `find_saddle`). Then the band, as before.
- **Held-out steps, looked at once.** 26 searches: 7088 calls against 9237 with a band, 0.77 of them (95 % interval
  0.65 to 0.91), median 235 against 363.5. 23 trusted saddles both ways, the barriers within 0.3 meV.
- **A start in the middle of the straight way** does nearly as well in the example, 7317 calls on all 31 steps against 6956
  from the model: most of the gain is the search. The model fails less often at the first try.
- **One record less.** The Ni(111) dimer that opens was trusted with a barrier back of -0.2 meV and left out of the catalog;
  now neither the guess nor the band finds a trusted saddle for it.
- **Where it still loses.** On the three held-out steps without a trusted saddle the failed guess is paid for beside the band.
- **Tried and left out**, on the training steps (31148 calls in all). Giving the points of a failed guess to the refinement of the
  band saves 195 calls. A better guess cannot save much: begun on the saddle itself, the searches take
  2802 calls instead of 3101. A band laid through the saddle takes 12690 for the same steps.
- **What is left** is mostly the count of the imaginary modes and the two descents, the same after a band.
- **Approaches** keep the search with a whole Hessian: on a toy entrance the surrogate did not converge. The
  3416 calls of C46 leave out a second relaxation of the ends, as in F170.

## C48: an atom hops beside a molecule that lies loosely

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F171 | `export.measure_transition`, O on Cu(211) beside aniline, 7net-nano | two of four hops failed as `disconnected_descent`, though O came down within 0.02 A of both ends | found: at 0.01 eV/A the ends stopped 3 to 13 meV above their minima along the soft modes of aniline, which then lay 0.24 to 0.31 A beside where the descents left it; the limit is 0.2 A. With `relax` at 0.002 eV/A the descents still stopped at 0.01 | the descents go down to the force of `relax`; at 0.002 eV/A the four pairs met within 0.02 to 0.08 A. The limit stays | `test_descents_go_down_as_far_as_the_ends` | fixed |

## C49: one step, two records of its barrier

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F172 | `barrier_between`, a step whose ends are reached by symmetry | the search was trusted, and the barrier given was that of the band's highest image, not of the saddle | found: F153 taught the verdict that such ends count, and this function still asked for `elementary` | a trusted step has the barrier and the structure of its saddle; `elementary` stays strict | `test_the_barrier_of_a_trusted_step_is_its_saddle` | fixed |
| F173 | `network_bands`, a step between two ends that relax into one minimum | `ValueError` of the band for a record, where `measure_transition` says `same_minimum` | found: only the latter compared the ends first | both ask `atoms.path_record.ends_alike` | `test_a_step_is_judged_alike_alone_and_in_a_network` | fixed |
| F174 | `failure_of` | `step_limit` for every failure without a name, such as a saddle below an end | found: it was what was left over | the name follows the check that failed; the rest is `failed_check` | `test_a_failure_has_the_name_of_the_check_that_failed` | fixed |

- **The energies were the same already.** An atom on Cu(100) with EMT, one hop, two hops in one, a band cut
  short and no hop at all: with the same settings `measure_transition` and the bands of a network took the same
  calls to the same saddle. Only what was written of them differed, and the studio and an example each had a rule
  of their own for what can be trusted.
- **Left as it is**: a band cut short is not trusted though its saddle was refined and verified and has
  the right barrier.

## C50: a methyl turned, and was taken for an intermediate

| No. | Where | What went wrong | Cause | What was done | Held by | State |
|---|---|---|---|---|---|---|
| F175 | `end_relations`, CH4 on Ni(211), 7net-nano, three of three searches | the verdict said that a minimum lies between the side and the end, bound in another way; C and H were on the same Ni atoms, within 0.2 A, and the energies 1 meV apart | found: an H of the methyl had turned from one Ni to the next, 1.8 A away, and that contact counts as a bond to the substrate | `"turned"`, where only atoms at the ends of the molecules lie elsewhere | `test_a_methyl_that_turned_is_told_from_a_fragment_that_moved` | fixed |

- **Still not trusted.** The barrier from the other end is that of the step asked for. How high the turn itself is was
  not computed, and three runs of one step are no ground for a rule of trust.
- **`identity="bond_graph"` does not help here**: it compares the bonds to the substrate too, and the contact is one.
