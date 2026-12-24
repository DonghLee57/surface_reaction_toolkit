# Module map

What each module answers, which function to call, and what is still written
twice: 80 modules, 12.9 k lines of code (19.8 k with docstrings and
comments).  Look here before writing a helper; change the entry with the code.

## Where things are

| Layer | Code lines | Answers |
|---|---|---|
| `numerics` | 145 | shortest periodic image, rotations, units |
| `evidence` | 1215 | verdicts, vibrational modes, provenance, JSON records |
| `symmetry` | 541 | operations as data, orbits, molecules, site lattices |
| `graphs` | 475 | bonds, walks over them, element tables, contacts, relabeling |
| `networks` | 1871 | states as graphs, reaction families, template-free steps |
| `saddles` | 1249 | dimer, ARTn, eigenvector following, push directions |
| `paths` | 1301 | bands, strings, ligand images, numbering by path |
| `atoms` | 1753 | all of the above on ASE structures, with artifacts |
| `surfaces` | 2288 | sites, dangling bonds, placement, candidates |
| `geometry` | 1040 | networks from structures, structures from graphs |
| `computed_networks` | 1033 | a network relaxed, pruned, banded, drawn |

## One function for each question

| Question | Use | Not |
|---|---|---|
| shortest periodic displacement | `numerics.minimum_image` | rounding fractional coordinates |
| every image within a cutoff | `geometry.embedding._neighbors_within` (private so far) | the shortest image, in a cell under twice the cutoff |
| rotate, superimpose | `numerics.rotation_about`, `rotation_onto`, `kabsch_rotation`, `kabsch_align` | |
| who is bonded | `graphs.bonds.bond_pairs`; `molecule_bonds` for ASE atoms; `graph_data` for a network state | |
| how close two atoms may come | `graphs.contacts.contact_distance` | |
| is it a metal | `graphs.elements.is_metal` | |
| who is bonded to each atom | `graphs.bonds.bonded_neighbors`; `NetworkState.neighbors` | |
| connected pieces | `graphs.bonds.connected_pieces` | a new flood fill |
| what an atom is connected to, without passing some atoms | `graphs.bonds.reached_atoms` | |
| a piece whole across the cell | `graphs.relabeling.whole_piece`; `unwrapped_piece` when a chain through the cell is to be cut, not refused | |
| ligands of one center | `graphs.bonds.ligands_around`; `geometry.exchange.ligands` from positions | |
| the atoms by which a pi system (Cp, allyl, alkene) holds a metal | `graphs.bonds.haptic_donors`; `NetworkState.donors`, and `coordination` to count them once | breaking one metal-carbon bond |
| how else a pi system can hold its metal | `networks.slipped_donors`; the family `networks.HapticityChange` | |
| metals and all they hold | `graphs.relabeling.metal_centers_and_fragments` | |
| formula | `networks.hill_formula` | |
| number two ends alike | `atoms.endpoints.match_endpoint`; on plain data `paths.match_ligands` | least displacement alone |
| first images of a band | `atoms.search.band_start_images`; on plain data `paths.ligand_images` | |
| a network from a slab and molecules | `geometry.half_reaction_network`, `coreactant_network`, `coadsorbed_network`, `gas_phase_network` | |
| all of a network computed | `computed_networks.explore_network`, `explore_gas_network` | |
| the state a structure is in; a state's structure | `geometry.state_of`, `build_structure` | |
| positions for a graph | `geometry.embed_graph` | |
| both ends of one step | in a network, `computed_networks.band_complexes`; from bonds alone, `geometry.reaction_pairs` | |
| minimum, saddle, band | `atoms.relax_to_minimum`, `find_saddle`, `minimum_energy_path` | |
| a band whose bonds jump between two images | `atoms.minimum_energy_path` and `barrier_between` run the finer ones themselves; on plain data `paths.saddle_from_band.resolve_band` | more images over the whole path |
| a band on each edge of a network | `computed_networks.shared.edge_bands`, given how an edge's two ends are built | |
| a path through intermediates | `atoms.connected_path`, `barrier_between` | |
| modes of a structure | `atoms.modes_from_calculator` | |
| steps with templates | `networks.enumerate_network`, `enumerate_gas_network` | |
| steps without templates | `networks.BondChange` | |
| where a molecule can sit | `surfaces.adsorption_candidates`, `dissociated_candidates` | |

## Wrong results

None known.  The four this map listed (site directions in small cells, ARTn
settings on a surface, a ligand exchange across a cell edge, an example that
could not start) are F46-F49 of `docs/CASE_LOG.md`.  Systems with known
answers are in `docs/BENCHMARKS.md`.  For a direction from one
site to another use `surfaces.orientations.in_plane_images`: `minimum_image`
returns one image where several are equally near.

## Written more than once

Lines are code lines that would go, estimated.

| What | Where | Keep | Lines |
|---|---|---|---|
| what images do to the atoms | `atoms.band_start.start_geometry`, `paths.image_report` | `image_report`, its result judged by `band_start_sound` | 45 |
| numerical Hessian | `saddles.curvature.finite_difference_hessian`, `saddles.push_design.pushed_hessian` | one, over chosen coordinates | 10 |
| artifact written | `atoms.connect._save`, `atoms.search._write` | one with a `preserve` switch | 12 |
| unit vector | `curvature`, `push_design`, `strings`, `sites`, `ligand_motion` | `numerics` | 15 |
| layers of a slab | `adsorption_sites._layers`, `figures._layers` | one | 6 |
| nearest contact radius | `graphs.contacts` (ASE table), `graphs.elements` (own table; equal wherever both have a value) | own table, covalent radius + 0.7 A where it has none | 5 |

About 95 lines, 1 % of the code.  The gain is one answer to each question
more than size: F47 was two copies grown apart.  Same name, different
meaning: `CONTACT_SCALE` is 0.8 of the van der Waals distance in
`graphs.contacts` and 1.25 of the covalent one in `surfaces.readback`; rename
the second.

## Not connected

| What | Lines | State |
|---|---|---|
| `paths.saddle_from_band`: `descend_to_ends`, `saddle_from_band` | 40 | tests only.  `atoms` calls `resolve_band` and `restarted_search`; its descents are those of `atoms.verify.descend_and_match`, which ends on true minima.  `ResolvedBand.peak` is close to `neb.band_maxima` |
| `geometry.reaction_pairs` | 124 | used by one example.  Networks build the two ends of a step with `band_complexes`, forward and then back; compare the two before keeping both |
| `networks.BondChange` in the gas phase | 0 | cannot join two separate molecules: `reach` counts bonds.  Needs a `bimolecular` switch like the templates; no network builder of `geometry` offers it |
| `evidence.modes.match_modes`, `region_of_elements`; `evidence.verdicts.get_logger` | 45 | no caller; the first is tested only |
| `evidence.modes.harmonic_state_energies` | 40 | tests only; thermochemistry |
| `numerics.units.thermal_wavelength`, `pv_energy_eV` | 10 | for programs that use the library; thermochemistry |
| `surfaces.readback` | 45 | five private functions the package does not call: make them public or remove them |
| `geometry.exchange`: `product_structure`, `band_end_structure` | 35 | no caller in the package; `build_structure` does the same for any step |
| `surfaces.slab_size` | 150 | examples only; useful by itself |
| `surfaces.figures` | 318 | drawing, needs `matplotlib`; the largest module of its layer.  Could become examples |
| `atoms.connect` importing seven private names of `atoms.search` | 0 | what they share belongs in a module of its own |

## Templates and template-free steps

`families` and `gas` hold 16 templates in 596 lines.  One step from AlMe3 + H2O,
C2H5Cl, SiH3NH2, SiH3NH2 + H2O, HPtCH3 and Ti-C2H5, `BondChange` with at most
two bonds broken and two formed (and separate molecules allowed to meet) found
every product of nine gas templates, and 0 to 4 more.  The templates are
narrower and faster and name the reaction, so they are a choice of speed, not
of coverage.  Removing them needs the switch above, a filter by name of
reaction, and the same comparison for surface templates and deeper networks,
which has not been made.

## Checked and left alone

* `bond_pairs` compares all pairs: 0.07 s for 576 atoms in a skewed cell.
* Importing a layer takes 0.1 to 0.4 s; ASE, SciPy's heavier parts, networkx and matplotlib load when used.
* `relabel` by least motion and `match_ligands` are two steps of one method.
* The walks left in `atoms.endpoints` (bridges, the tree below an atom), `NetworkState.distances` and `bond_changes._pi_region` ask other questions.
* Repeated `moves` methods are the interface of a reaction family.

## Order of work

1. `image_report` in place of `start_geometry`.
2. Unused functions, private names, radii.
3. Templates: compare on surfaces, then decide.
