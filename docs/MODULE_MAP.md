# Module map

What each module answers and which function to call: 153 modules, 25.1 k lines
of code (38.3 k with docstrings and comments), and 415 lines of C++.  Look here before writing a helper; change the entry with the code.

## Where things are

| Layer | Code lines | Answers |
|---|---|---|
| `numerics` | 734 | shortest periodic image, neighbors within a cutoff, rotations, areas of disks, units; the compiled kernels and the processes |
| `validation` | 1354 | can a result be trusted: verdicts, checks of saddles, modes, provenance, JSON records |
| `symmetry` | 610 | operations as data, orbits, molecules, site lattices, distinct arrangements |
| `graphs` | 955 | bonds, walks over them, element tables, contacts, relabeling, roles of atoms |
| `reactions` | 2106 | states as graphs, reaction families, how ligands fall apart, template-free steps |
| `geometry` | 928 | structures from graphs |
| `saddles` | 1387 | dimer, ARTn, eigenvector following and the Hessian it keeps, push directions |
| `paths` | 1592 | bands, strings, ligand images, numbering by path |
| `surrogate` | 1431 | a surface learned from energies and forces by a Gaussian process or a linear model, its uncertainty, and a saddle found on it with few evaluations |
| `atoms` | 3117 | all of the above on ASE structures, with artifacts; machine-learned potentials by name; are two structures one; a force-biased walk and the changes of bonds any walk went through |
| `surfaces` | 4186 | slabs, sites, coordination, dangling bonds, placement, candidates, coverage; whether a molecule fits, how much room it takes, what an inhibitor blocks |
| `networks` | 2526 | a network generated, relaxed, pruned, banded, drawn; single transitions measured, kept and learned from |
| `export` | 240 | what was computed as one checked file for another program |
| `studio`: `server`, `edits`, `workflow`, `files`, `tasks`, `network`, `runner`, `jobs` | 2410 | beside the layers, imported by none: a page in the browser (`page.html`) that shows and edits structures and runs workflows; its edits on plain structures; what a workflow may hold; what a step reads and writes with; what each step calls, those of networks by themselves; a workflow run without a browser (`python -m srxnkit.studio.runner`); runs in the background, one at a time |

## Scope

- **In `srxnkit`**: analysis of reactions on a potential energy surface: numerics,
  validation by verdicts, symmetry, bond graphs and chemical roles, reaction families
  and steps without templates, structures from graphs, searches for saddles and paths,
  vibrational modes and descents, slabs, sites, coordination and placements, geometric
  checks of steric fit and of the sites a precursor reaches, and structure matching.
- **In `msdep`, or another package built on srxnkit**: thermochemistry (partition
  functions, free energies, chemical potentials), rate constants, microkinetics, grand
  canonical and kinetic Monte Carlo, deposition cycles with their growth and
  selectivity, and process simulation.

What `msdep` imports is in section 8.2 of `docs/USER_GUIDE.md` and in
`docs/MSDEP_HANDOFF.md`; `tests/test_scope.py` keeps the boundary.

## One function for each question

| Question | Use | Not |
|---|---|---|
| shortest periodic displacement | `numerics.minimum_image`; `numerics.reduced_lattice` for the shortest vectors of a lattice | rounding fractional coordinates |
| every image within a cutoff | `numerics.neighbors_within`; `numerics.spanning_cell` when some directions do not repeat | the shortest image, in a cell under twice the cutoff |
| what an atom is there for, and what may react | `graphs.roles.StructureRoles`; `attach_roles`, `read_roles` with ASE atoms; `infer_roles` for a guess | the element, or whether it has carbon |
| did what blocks the surface keep its bonds | `validation.role_checks.role_integrity` | |
| the same function of many items on several cores | `numerics.parallel.parallel_map`; `parallel_tree` when one item grows from another | a pool of its own |
| are the compiled kernels in use, on how many threads | `numerics.accel` | |
| what a search or a network returns, key by key | `atoms.artifact_types`, `networks.artifact_types` | |
| rotate, superimpose | `numerics.rotation_about`, `rotation_onto`, `kabsch_rotation`, `kabsch_align` | |
| is it one line of atoms | `numerics.on_one_line` | the rank of the coordinates |
| input that is no structure | `numerics.check_positions`, `check_cell`, `check_settings`, at the function a caller hands it to | a check of its own in each module |
| who is bonded | `graphs.bonds.bond_pairs`; `molecule_bonds` for ASE atoms; `graph_data` for a network state | |
| the layers of a slab | `surfaces.adsorption_sites.slab_layers` | |
| a numerical Hessian, whole or over some coordinates | `saddles.curvature.finite_difference_hessian` | |
| how close two atoms may come | `graphs.contacts.contact_distance` | |
| is it a metal | `graphs.elements.is_metal` | |
| are two metals bonded, or only bridged | `graphs.bonds.bond_pairs` decides | a cutoff of its own |
| a vector's direction | `numerics.unit_vector`, which refuses one of zero length | |
| who is bonded to each atom | `graphs.bonds.bonded_neighbors`; `NetworkState.neighbors` | |
| connected pieces | `graphs.bonds.connected_pieces` | a new flood fill |
| what an atom is connected to, without passing some atoms | `graphs.bonds.reached_atoms` | |
| the bonds that cut a piece in two | `graphs.bonds.bridge_bonds` | |
| two graphs told apart by a name | `graphs.identity.graph_name`; `refined_colorings` for one graph under many symmetry operations | |
| a gas species | `reactions.gas_species` | its formula: isomers share it |
| which bonds are double or triple | `reactions.multiple_bonds` | |
| what an atom is short of, is a piece closed shell | `reactions.valence`: `closed_shell`, `radical_shell`, `bond_orders` | |
| an ASE band that does not compute its ends again | `atoms.band_start.with_stored_ends` | |
| a piece whole across the cell | `graphs.relabeling.whole_piece`; `unwrapped_piece` when a chain through the cell is to be cut, not refused | |
| ligands of one center | `graphs.bonds.ligands_around`; `geometry.exchange.ligands` from positions | |
| the atoms by which a pi system (Cp, allyl, alkene) holds a metal | `graphs.bonds.haptic_donors`; `NetworkState.donors`, and `coordination` to count them once | breaking one metal-carbon bond |
| how else a pi system can hold its metal | `reactions.slipped_donors`; the family `reactions.HapticityChange` | |
| metals and all they hold | `graphs.relabeling.metal_centers_and_fragments` | |
| formula | `reactions.hill_formula` | |
| number two ends alike | `atoms.endpoints.match_endpoint`; on plain data `paths.match_ligands` | least displacement alone |
| what images do to the atoms | `paths.image_report`; of ASE images `atoms.band_start.start_report`; judged by `validation.transition_checks.band_start_sound` | |
| the record a search leaves | `atoms.artifacts.artifact_record`, `write_artifact` | |
| first images of a band | `atoms.search.band_start_images`; on plain data `paths.ligand_images` | |
| a network from a slab and molecules | `networks.half_reaction_network`, `coreactant_network`, `coadsorbed_network`, `gas_phase_network` | |
| how a precursor on a surface falls apart, by mechanism | `networks.decomposition_network`; `networks.step_ends` for a band's two ends | `half_reaction_network`, which needs a surface group |
| what the named mechanisms leave out | `networks.compare_with_bond_changes` | |
| all of a network computed | `networks.explore_network`, `explore_gas_network` | |
| the state a structure is in; a state's structure | `geometry.state_of`, `build_structure` | |
| positions for a graph | `geometry.embed_graph` | |
| why a state could not be placed | `geometry.placement_verdict` | more restarts |
| did a descent that missed its end reach the same state elsewhere | `atoms.end_relations`, in `descent` and `saddle["step_of_ends"]` of an artifact | it as `reached`: only `"symmetric"` ends pass `transition.connects_endpoints`, and their coordinates are not those of the ends given |
| is a saddle a point | `validation.transition_checks.stationary_order` and `no_flat_direction`, both in `atoms.verify.classify_stationary_point` | the number of imaginary modes alone |
| both ends of one step | an edge of a network, relaxed: `networks.band_complexes`; several starts from bonds alone: `geometry.reaction_pairs` (see below) | |
| minimum, saddle, band | `atoms.relax_to_minimum`, `find_saddle`, `minimum_energy_path` | |
| the top of a band to its saddle, without a Hessian on the way | `refine="surrogate"` of the path searches; on plain data `surrogate.surrogate_following` | it for the order of the saddle: a full Hessian counts that |
| a saddle between two minima when each energy is costly | `atoms.surrogate_transition_state`; on plain data `surrogate.surrogate_saddle_search`, with any `surrogate.SurrogateModel` | it where an energy takes milliseconds: the regression costs more |
| a step nobody named, from a structure alone | `atoms.force_bias_walk` and `atoms.collect_rearrangements`, which takes molecular dynamics too; then a band for each pair | its step count as a time, or how often it found one as a rate |
| the distinct hops and exchanges between sites, with their ways | `surfaces.diffusion_moves` | it for the turns of a molecule: it keeps its orientation |
| whether a species comes in without a barrier | `surfaces.approach_profile`; with the saddle where the way rises, `networks.measure_approach` | a rise as proof of a barrier: another way in may be lower. Either for a molecule that dissociates |
| barriers from those of other transitions | `surrogate.BarrierModel` on `atoms.transition_descriptors` | it far from what it learned: look at the standard deviation |
| whether the barrier of a step is trusted, why not, and what it cost | `trusted`, `failure`, `failed_checks`, `force_calls` of its record; `atoms.path_record` | |
| many transitions kept and handed on | `networks.TransitionStore`, `measure_transition`; `export.write_event_catalog` | |
| rounds of searches that a learned model chooses | `networks.learn_transitions`, `choose_steps`, `TransitionModel` | |
| computed steps for a kinetics code | `atoms.path_fields`; `export.build_handoff`, `write_handoff` | |
| the settings of a search or a network, kept together | `atoms.SaddleSearchSettings`, `MinimumPathSettings`, `ConnectedPathSettings`; `networks.network_settings` | a dictionary of keywords |
| are two relaxed structures one minimum | `atoms.match_structures`; for candidates of any kind (one molecule, fragments, two sites, coverages) `surfaces.relax_candidates` does it | energy and site names alone |
| a band whose bonds jump between two images | `atoms.minimum_energy_path` and `barrier_between` run the finer ones themselves; on plain data `paths.saddle_from_band.resolve_band` | more images over the whole path |
| a band on each edge of a network | `networks.compute_shared.edge_bands`, given how an edge's two ends are built | |
| a path through intermediates | `atoms.connected_path`, `barrier_between` | |
| a machine-learned potential as a calculator | `atoms.load_umlip` | an import of its package in a script |
| the structure of a by-product, for a network on a surface | `networks.released_molecules` | one typed in by hand |
| a barrier of a fast potential by an accurate one | `atoms.refine_barrier_with_calculator`; for every band of a network `networks.refine_network_bands` | a second band |
| what a long run leaves, and taking it up again | `workdir` and `resume` of `networks.explore_network`; `networks.read_bands`; `networks.checkpoints.Checkpoints` | |
| may a calculator be trusted with radicals | `atoms.spin_coverage` | |
| modes of a structure | `atoms.modes_from_calculator` | |
| steps with templates | `networks.enumerate_network`, `enumerate_gas_network` | |
| steps without templates | `reactions.BondChange`; in the builders of `networks.from_structures`, `families=BOND_CHANGE` | |
| where a molecule can sit | `surfaces.adsorption_candidates`, `dissociated_candidates`; held by two atoms `bidentate_candidates` | |
| several adsorbates in one cell | `surfaces.coverage_candidates`; on site numbers alone `symmetry.distinct_arrangements` | |
| which sites a precursor still reaches | `surfaces.evaluate_precursor_blocking` | `group_clearance_A`, which knows no molecule |
| a ligand with all it holds, as a site | `surfaces.find_ligands` | `find_groups`, which knows the one atom |
| does a rigid molecule fit on a site, in which orientations | `surfaces.steric_fit` | |
| how much room a molecule takes, how near two come | `surfaces.adsorption_footprint`, `surfaces.pairwise_exclusion_radius` | the largest distance of an atom, as a radius |
| how open a site is, how full its surroundings | `surfaces.approach_solid_angle`, `surfaces.buried_volume` | |
| which atoms are seen from above | `surfaces.exposed_atoms` | the highest atoms |
| density and spacing of sites | `surfaces.site_spacing` | the shortest image, in a small cell |
| the area disks cover together, even directions | `numerics.union_of_disks`, `hemisphere_directions` | counting on a grid |
| a slab from a crystal | `surfaces.generate_slabs` | one termination chosen by hand |
| many independent pieces of work | `numerics.parallel_map`, `parallel_tree` with `min_items`; with a calculator `numerics.calculator_workers` first | a pool of its own |
| how coordinated an atom or a site is | `surfaces.coordination_numbers` | |
| are two structures one | `atoms.match_structures` | comparing energies alone |

## Wrong results

None known.  The four this map listed (site directions in small cells, ARTn
settings on a surface, a ligand exchange across a cell edge, an example that
could not start) are F46-F49 of `docs/CASE_LOG.md`.  Systems with known
answers are in `docs/BENCHMARKS.md`.  For a direction from one
site to another use `surfaces.orientations.in_plane_images`: `minimum_image`
returns one image where several are equally near.

## Written more than once

Nothing known.  Look here for two that read alike and are not the same:

* `graphs.contacts.CONTACT_SCALE` is 0.8 of the van der Waals distance, the
  nearest two atoms may come unbonded; `surfaces.readback.BONDED_SCALE` is 1.25
  of the covalent one, the farthest an adsorbate still counts as bonded.
* `graphs.elements.van_der_waals_radius` refuses an element without a radius;
  `graphs.contacts.contact_radius` gives it one, since a metal too needs a
  distance kept from it.

No module imports a name with a leading underscore from another, and no two
modules of a layer import each other (`tests/test_layers.py`).

## Two builders of a step's ends

`networks.compute_gas.band_complexes` and `geometry.reaction_pairs` were run on
the same steps.  "Right" counts steps whose two ends have the bonds asked for;
the contact is the nearest approach of two unbonded atoms over the least one
allowed; the move is the median, over the steps, from one end to the other.

| Steps | Builder | Right | Contact | Move, Å | Time, ms |
|---|---|---|---|---|---|
| TiCl4 + H2O | `band_complexes`, before relaxing | 4 of 4 | 1.00 | 0.77 | 32 |
| | `reaction_pairs` | 4 of 4 | 1.00 | 0.68 | 574 |
| Al(CH3)3 + H2O | `band_complexes`, before relaxing | 6 of 6 | 0.96 | 0.71 | 155 |
| | `reaction_pairs` | 6 of 6 | 0.99 | 0.56 | 1369 |
| TiCl4 on two OH of Pt(111) 2x2 | `build_structure` | 4 of 4 | 0.78 | 1.22 | 210 |
| | `reaction_pairs` | 2 of 4 | 0.83 | 0.56 | 208 |
| SiH3Cl on the same | `build_structure` | 12 of 12 | 0.83 | 0.47 | 69 |
| | `reaction_pairs` | 4 of 12 | 0.84 | 0.27 | 252 |

Both are kept, for they answer different questions:

* `band_complexes`: one pair for an edge of a network, always an answer, the
  products pushed apart, relaxed with the calculator, which has the last word.
  On a surface `build_structure` does this part.
* `reaction_pairs`: plain data, no network and no calculator; several
  orientations, the ends as near each other as they can be; a pair with a contact
  too near is refused, so a crowded surface may give none.

What they share, positions from a graph, is `geometry.embed_graph`.

## Not connected

| What | Lines | State |
|---|---|---|
| `paths.saddle_from_band`: `descend_to_ends`, `saddle_from_band` | 40 | tests only.  `atoms` calls `resolve_band` and `restarted_search`; its descents are those of `atoms.verify.descend_and_match`, which ends on true minima.  Kept: the same search on plain data, without ASE |
| `geometry.reaction_pairs` | 105 | used by one example; for programs that have a step as bonds and no network |
| `validation.modes.match_modes`, `harmonic_state_energies`; `numerics.units.thermal_wavelength`, `pv_energy_eV` | 90 | tests only here; thermochemistry, for programs that use the library |
| `surfaces.readback` | 45 | five functions with no caller here: programs that use the library call them |
| `geometry.exchange`: `product_structure`, `band_end_structure` | 35 | as above; `build_structure` does the same for any step |
| `surfaces.slab_size` | 150 | examples only; useful by itself |
| `surfaces.figures` | 318 | drawing, needs `matplotlib`.  Could become examples |

## Templates and template-free steps

`reactions.families` and `reactions.gas_families` hold 18 families, and
`reactions.decomposition` six for the ligands of a center on a surface.  `BondChange` with two breaks and two
forms finds every product of all of them that changes a bond, from every state
the templates reach in one step or two: six gas systems with the ten gas
templates and `Homolysis` (this one with `extra_unpaired=2`), and five on a
hydroxylated ring, with the co-adsorption families
(`tests/networks/test_template_coverage.py`); so it does for the closed-shell steps of
the six on three precursors (`tests/reactions/test_decomposition.py`, with `min_ring=3`).  Two things to know:

* The reach of a bond change is counted between the two atoms that bond, that
  of a template from the metal to the atom it binds: two less.  The builders
  add the two.
* A hydrogen bond is no bond change: `HydrogenBondAdsorption` has no
  counterpart.

The templates are narrower and faster and name the reaction, so they are a
choice of speed, not of coverage.  On a slab the template-free family gives
tens of times more moves.

## Checked and left alone

* `bond_pairs` compares all pairs up to 64 atoms and searches with
  `numerics.neighbors_within` beyond, and finds the same bonds either way: 0.05 ms for
  12 atoms, which the search would double, and 2 ms for 576, where all pairs took 14.
  `surfaces.coordination` searches at every size.
* One search over periodic images is not `numerics.neighbors_within`:
  `surfaces.dangling_bonds` asks for the bonding rule, on repeated cells, and gains
  with `bond_pairs`.
* The compiled kernels say what the Python beside them says, operation by operation;
  who changes one changes both (`tests/test_accel_parity.py`).
* `geometry` depends on nothing above `reactions`, so it is placed right after it.
* `atoms`, `surfaces` and `networks` load a module when a name of it is first asked for
  (`srxnkit.loading`): 5 ms each, and 0.3 s for the first call of a network.  The
  layers below load whole, 0.1 to 0.2 s, most of it NumPy.  ASE, SciPy, networkx and
  matplotlib load when used.
* `relabel` by least motion and `match_ligands` are two steps of one method.
* The walks left in `atoms.endpoints` (bridges, the tree below an atom), `NetworkState.distances` and `bond_changes._pi_region` ask other questions.
* Repeated `moves` methods are the interface of a reaction family.

## Order of work

None open.
