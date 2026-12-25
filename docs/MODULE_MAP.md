# Module map

What each module answers and which function to call: 86 modules, 15.0 k lines
of code (22.8 k with docstrings and comments).  Look here before writing a helper; change the entry with the code.

## Where things are

| Layer | Code lines | Answers |
|---|---|---|
| `numerics` | 255 | shortest periodic image, rotations, units |
| `validation` | 1232 | can a result be trusted: verdicts, checks of saddles, modes, provenance, JSON records |
| `symmetry` | 583 | operations as data, orbits, molecules, site lattices, distinct arrangements |
| `graphs` | 635 | bonds, walks over them, element tables, contacts, relabeling |
| `reactions` | 1643 | states as graphs, reaction families, template-free steps |
| `saddles` | 1313 | dimer, ARTn, eigenvector following, push directions |
| `paths` | 1421 | bands, strings, ligand images, numbering by path |
| `atoms` | 2012 | all of the above on ASE structures, with artifacts; are two structures one |
| `surfaces` | 3224 | slabs, sites, coordination, dangling bonds, placement, candidates, coverage |
| `geometry` | 849 | structures from graphs |
| `networks` | 1858 | a network generated, relaxed, pruned, banded, drawn |

## One function for each question

| Question | Use | Not |
|---|---|---|
| shortest periodic displacement | `numerics.minimum_image`; `numerics.reduced_lattice` for the shortest vectors of a lattice | rounding fractional coordinates |
| every image within a cutoff | `geometry.embedding._neighbors_within` (private so far) | the shortest image, in a cell under twice the cutoff |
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
| all of a network computed | `networks.explore_network`, `explore_gas_network` | |
| the state a structure is in; a state's structure | `geometry.state_of`, `build_structure` | |
| positions for a graph | `geometry.embed_graph` | |
| why a state could not be placed | `geometry.placement_verdict` | more restarts |
| is a saddle a point | `validation.transition_checks.stationary_order` and `no_flat_direction`, both in `atoms.verify.classify_stationary_point` | the number of imaginary modes alone |
| both ends of one step | in a network, `networks.band_complexes`; from bonds alone, `geometry.reaction_pairs` | |
| minimum, saddle, band | `atoms.relax_to_minimum`, `find_saddle`, `minimum_energy_path` | |
| a band whose bonds jump between two images | `atoms.minimum_energy_path` and `barrier_between` run the finer ones themselves; on plain data `paths.saddle_from_band.resolve_band` | more images over the whole path |
| a band on each edge of a network | `networks.compute_shared.edge_bands`, given how an edge's two ends are built | |
| a path through intermediates | `atoms.connected_path`, `barrier_between` | |
| modes of a structure | `atoms.modes_from_calculator` | |
| steps with templates | `networks.enumerate_network`, `enumerate_gas_network` | |
| steps without templates | `reactions.BondChange`; in the builders of `networks.from_structures`, `families=BOND_CHANGE` | |
| where a molecule can sit | `surfaces.adsorption_candidates`, `dissociated_candidates`; held by two atoms `bidentate_candidates` | |
| several adsorbates in one cell | `surfaces.coverage_candidates`; on site numbers alone `symmetry.distinct_arrangements` | |
| a slab from a crystal | `surfaces.generate_slabs` | one termination chosen by hand |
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

No module imports a name with a leading underscore from another.

## Not connected

| What | Lines | State |
|---|---|---|
| `paths.saddle_from_band`: `descend_to_ends`, `saddle_from_band` | 40 | tests only.  `atoms` calls `resolve_band` and `restarted_search`; its descents are those of `atoms.verify.descend_and_match`, which ends on true minima.  Kept: the same search on plain data, without ASE |
| `geometry.reaction_pairs` | 124 | used by one example.  Networks build the two ends of a step with `band_complexes`, forward and then back; compare the two before keeping both |
| `validation.modes.match_modes`, `harmonic_state_energies`; `numerics.units.thermal_wavelength`, `pv_energy_eV` | 90 | tests only here; thermochemistry, for programs that use the library |
| `surfaces.readback` | 45 | five functions with private names and no caller here: programs that use the library call them.  Rename them together with those |
| `geometry.exchange`: `product_structure`, `band_end_structure` | 35 | as above; `build_structure` does the same for any step |
| `surfaces.slab_size` | 150 | examples only; useful by itself |
| `surfaces.figures` | 318 | drawing, needs `matplotlib`.  Could become examples |

## Templates and template-free steps

`reactions.families` and `reactions.gas_families` hold 18 families.  `BondChange` with two breaks and two
forms finds every product of all of them that changes a bond, from every state
the templates reach in one step or two: six gas systems with the ten gas
templates and `Homolysis` (this one with `extra_unpaired=2`), and five on a
hydroxylated ring, with the co-adsorption families
(`tests/networks/test_template_coverage.py`).  Two things to know:

* The reach of a bond change is counted between the two atoms that bond, that
  of a template from the metal to the atom it binds: two less.  The builders
  add the two.
* A hydrogen bond is no bond change: `HydrogenBondAdsorption` has no
  counterpart.

The templates are narrower and faster and name the reaction, so they are a
choice of speed, not of coverage.  On a slab the template-free family gives
tens of times more moves.

## Checked and left alone

* `bond_pairs` compares all pairs: 0.07 s for 576 atoms in a skewed cell.
* Importing a layer takes 0.1 to 0.4 s; ASE, SciPy's heavier parts, networkx and matplotlib load when used.
* `relabel` by least motion and `match_ligands` are two steps of one method.
* The walks left in `atoms.endpoints` (bridges, the tree below an atom), `NetworkState.distances` and `bond_changes._pi_region` ask other questions.
* Repeated `moves` methods are the interface of a reaction family.

## Order of work

1. `band_complexes` and `reaction_pairs`: compare, keep one.
2. The private names of `surfaces.readback`, with the programs that use them.
