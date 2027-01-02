# Changelog

## Unreleased

### Added

- Every record of a barrier says the same of itself, a step computed alone (`measure_transition`,
  `barrier_between`), a band of a network and a refined one: `trusted`, `failure`, one of
  `atoms.path_record.FAILURES`, `failed_checks`, `force_calls` of the search and its verification, and
  `force_calls_by_part` with the relaxation of the ends. `elementary` and `converged` are as before.
- `descent_settings` of `network_bands`, `explore_network`, their counterparts of the gas and
  `refine_network_bands`.
- `saddle_sides` in the record of a band of a network and of a refined one: where its saddle leads, with
  the mode and the structure, the relation and the energy of both descents, from which a refused step can be
  judged later without a force call (`atoms.path_record.sides_of`).

### Changed

- A descent to a molecule off the substrate that the end holds has the `relation` `"detached"`; it was among
  `"same_bonds"`, which now means an intermediate that is bound. What is trusted does not change.
- A descent to the end with only a methyl or a hydroxyl turned has the `relation` `"turned"`; it was
  `"same_sites"` or `"same_bonds"`, by which atom of the substrate an H touches (F175). It is still not trusted.
- `failure` is `step_limit` only when a search did not converge. Two names are new: `failed_check`,
  any other check, named in `failed_checks`, and `calculator_error`, a step that an exception stopped.
- An edge of a network whose ends relax into one minimum gets no band, and `failure` is
  `same_minimum`; it had a `ValueError` for its record.
- The table of the studio step `network_barriers` has `trusted` and `failure` in place of `sound`. A
  barrier with a warning, which was not sound, can be trusted; the warning is among the verdicts.

### Fixed

- `barrier_between`, and the networks with it, gave the height of the band's highest image for a step
  trusted by symmetry of its ends, and that image for its saddle. Both are the saddle's now (F172).

## 0.2.0

What is imported from the subpackages of 0.1.0 is still there, and no function lost an
argument. Moved are some names imported from a module inside them (`networks.families`,
`networks.contacts`, `networks.gas_artn`, `networks.checkpoints.RealizedState`,
`saddles.tracked_hessian.bofill_update`), and `paths.ligand_ways.bond_set` is gone. Results can
differ: some were trusted that no longer are, and networks from a slab have fewer states. See
Changed and Fixed. A `workdir` begun with another version is computed again.

The commits of `main` were grouped into twelve on 2026-12-30. The ones before, with the
numbers that older documents and results name, are kept by pull request 66:
`git fetch origin refs/pull/66/head`. A pull request is one commit from now on.

### Added

- `surfaces.diffusion_moves`: the distinct hops and exchanges of an adsorbate between sites, with the
  number of equivalent ways there and back. `surfaces.approach_profile`: whether a species comes to
  the surface without a barrier.
- `networks.TransitionStore`, `measure_transition`, `measure_approach`, `measure_network` and `export.write_event_catalog`:
  transitions computed, kept with their structures, failures included, and handed on. The hand-off
  file has the channels `desorption` and `diffusion` and fields for steps between sites and steps
  without a saddle.
- `networks.learn_transitions`: transitions measured in rounds, each chosen by what was learned from
  those before; `choose_steps` takes the least certain ones and those with the lowest bound of the barrier.
- The descents of `measure_transition` and `measure_approach` go down to the force that `relax` asks of
  the ends (C48): beside a molecule that lies loosely the two did not meet.
- `measure_approach` searches for the saddle where the straight way in rises, and holds it to what
  every other step is held to; before, such an approach was only marked. The far state of a molecule
  has its own shape and its own modes (`free` of `approach_profile`). A catalog lists the trusted
  steps it leaves out under `left_out`, each with one of `export.event_catalog.REASONS`.
- `measure_transition` follows a `guess` on a surrogate that knows both ends: 23 % fewer force calls
  than a band on held-out steps, with the same saddles (C47). `find_saddle(method="surrogate")` learns
  from the ends it is given, and `stop_below_ends` gives up what lies below one of them.
- `surrogate.BarrierModel` and `atoms.transition_descriptors`: barriers learned from those of other
  transitions, with their uncertainty; `atoms.guessed_saddle`: a search begun near the saddle.
- Three examples: `networks/second_half_reaction`, `barriers/fewer_force_calls` and
  `surfaces/split_molecules_and_slab_size`.
- The example `networks/network_barriers`: a network on a surface and one in the gas computed with
  `explore_network` and `explore_gas_network`, a run stopped and taken up again, and its bands
  refined with a second potential.
- `families` of `explore_network` and `explore_gas_network`, `separation_A` and `separation_tries`
  of the latter: settings of the bands that could not be given there. The records of exploring are
  now those of the bands with more.
- `descent_settings` of the searches in `atoms`, and `atoms.QUICK_DESCENT` for it: both sides of a
  saddle go down with L-BFGS and the end of each is tested by its lowest curvature alone. In 18
  cases the descents took 50 to 87 % fewer force calls; 17 ended on the same minima, and one, two
  molecules held loosely, on lower ones with the same bonds (C41 in `docs/CASE_LOG.md`). The default
  is as it was, and the networks do not take it yet.
- `optimizer="lbfgs"` of `saddles.minimize` and `FollowingSettings`, and
  `FollowingSettings(curvature_method="krylov")`: Lanczos that stops by its residual. The cycles of
  a relaxation say whether the curvature converged (`curvature_converged`).
- Each example shows its result: a figure and the main numbers in its README, all tables,
  figures and checks in `results/`. `examples/_common/publish.py` renews them from a full run
  and refuses one of which a check failed.
- `network_barriers`, a step of the workflows and of *Run* in `srxnkit.studio`: the states of a
  network relaxed and a band on each of its steps, with the reason where there is no barrier. The
  hand-off file takes the energies.
- `networks.released_molecules`: a structure of each by-product of a network, which
  `realize_network` and `network_bands` need.
- `atoms.end_relations`: what a descent that missed its end has reached. Each side in `descent`
  has a `relation` to the end it is `related_to` (`"same"`, `"symmetric"`, `"same_sites"`,
  `"same_bonds"`, `"different"`, `"undecided"`), its `energy_over_end_eV` and its `positions_A`;
  `saddle["step_of_ends"]` says whether the bonds that change across the saddle are those of the
  step asked for. No force calls.
- `refine="surrogate"` of the path searches and networks, `method="surrogate"` of
  `find_saddle`, `surrogate.surrogate_following`: the top of a band is taken to its saddle on
  a Gaussian process taught by the images of the band and each force after, and the two
  curvatures that decide are measured by `saddles.curvature.davidson_lowest`. No full Hessian
  is computed before the order check, which is as it was. The other refinements stay, and the
  default is still `"dimer"`.
- `NEBSettings(optimizer="lbfgs")`, `saddles.LimitedBFGS`: the band in about a third of the
  force calls of FIRE, which is still the default. A band it loses is put back as it was with
  the lowest force, and FIRE goes on.
- `touching_slack_A` of the networks from a slab, `slack_A` of
  `networks.contacts.touching_atoms`: ligands that stay that far apart beyond their van der
  Waals radii may still react. `max_bonds` with `families="bond_change"`: the most bonds of
  a metal.
- CI checks on `windows-latest` (`test (windows, 3.12)`) and wheel/sdist packaging
  verification (`packaging (wheel & sdist)`), plus `[project.urls]` in `pyproject.toml`
  and module/function line-count guards in `tests/test_layers.py`.
- Workflows: steps from slabs to minimum energy paths written as one JSON file
  (`srxnkit.workflow.v1`), put together and run under *Run* in `srxnkit.studio`, or with
  `python -m srxnkit.studio.runner`. `srxnkit.studio --read-only` saves and runs nothing.
- `surrogate`, a layer between `paths` and `atoms`: a Gaussian process with derivatives, on
  Cartesian coordinates or inverse distances, alone or on top of a cheap potential, and a
  search for a saddle on it, a band and then a saddle walk, that computes one structure a
  round. `atoms.surrogate_transition_state` for ASE structures.
  `examples/studies/saddle_search_cost/bench_surrogate_ts.py`, `docs/surrogate_ts_report.md`.
- `surrogate.SurrogateModel`, what every learned surface has, and three linear ones beside the
  Gaussian process: random Fourier features, splines and products of coordinates, and a
  correction of the last layer of a cheap network. `surrogate_saddle_search(model=...)`
  takes any of them. `examples/studies/saddle_search_cost/compare_ts_methods.py`,
  `docs/surrogate_ts_benchmark_report.md`.
- `examples/literature`: published counts, buried volumes, mechanisms and barriers
  beside those of srxnkit, with the source of every expected value
  (`docs/BENCHMARKS.md`, tier 3).
- `export.msdep_handoff`: computed surface steps and the room of surface species as one
  checked JSON file for `msdep` (`srxnkit-msdep-handoff/1.0`), in `export`, a new last layer.
  `mechanism_tag` is one of `MECHANISMS`; `path_fields` takes a computed band.
- `atoms.force_bias_walk` (tfMC, two distributions) and `atoms.collect_rearrangements`: a
  search for steps nobody named, each change of bonds kept as a pair of minima.
  `examples/studies/tma_on_alumina/force_bias_walk.py` compares it with molecular dynamics.
- `barriers/surrogate_and_force_bias`, `surfaces/sterics_and_blocking` and
  `running/studio_workflows` in `examples`: saddles on a surrogate and force-biased walks, sterics with the
  hand-off file, and workflows without a browser.
- `explore_network`, `explore_gas_network` and their stages go on past a state or band that
  raises (`network.computed`), keep each in `workdir` as it is done, and take a run up again
  with `resume`. Bands keep their ends, saddle and images. New settings `identity`,
  `lift_step_A`, and `lift_A` and `lift_tries` in `explore_network`.
- `networks.refine_network_bands`: the elementary bands of a network converged again with an
  accurate calculator; `networks.read_bands` reads them from a `workdir`.
- Networks from a slab have fewer states than before with the same settings: no proton moves
  between groups that no adsorbate touches (`HydrogenTransfer(adsorbate_only=True)` in the
  default families of a precursor), no molecule or ligand goes to a cation whose sites are
  all taken (`saturated_cations`; ligands that may leave take none), and with `fit_sites`,
  the default, no atom is bonded to lattice atoms that no one place reaches
  (`network.placeable`).
- Two settings for the steps without templates (`families="bond_change"`), off by default:
  `touching`, atoms of ligands and groups that reach each other in space may bond however
  far apart they are through bonds (`touching_atoms`; what hangs by one bond from an atom
  held at several places turns too), and `displace_groups`, a group that
  one atom of the slab holds may leave as another takes its place
  (`Si-OH + NH3 -> Si-NH2 + H2O`).
- `srxnkit.graphs.roles`: what each atom is there for (`StructureRoles`, `AtomRole`),
  with groups and frozen atoms, kept in `Atoms.info` and through a file. Networks,
  embedding, ligand matching and first images take `roles` and read them from the
  structures: no step breaks or forms a bond of a protected atom, and ligands turn as
  one piece. `validation.role_checks`, and the verdict `network.role_integrity`.
  Without roles nothing changes.
- Optional kernels in C++ with OpenMP (`python -m srxnkit.numerics.build_kernels`, extra
  `accel`) for `neighbors_within`, `minimum_image`, the energy of an embedding and the
  checks of images: 6 to 18 times faster on one thread, equal to the Python to 1e-11.
  `numerics.accel` switches them; `SRXNKIT_NO_ACCEL=1` leaves them out.
- `n_workers` for `embed_graph`, `network_structures`, `realize_network`, the bands and
  `explore_*` functions of `networks`, and the candidates of `surfaces`; the result is
  that of one process. `numerics.parallel`. `surfaces.relax_candidates` too.
- No process is started where it does not pay: `min_items` of `numerics.parallel_map` and
  `parallel_tree`, set for each function by the measured time of its items, and never more
  than there are processors (`numerics.effective_workers`). A calculator on a graphics
  card, under MPI, with files in one directory, or that does not pickle is used in one
  process, with a warning (`numerics.calculator_parallel_safe`, `calculator_workers`);
  one that does not pickle was an error.
- `surfaces.evaluate_precursor_blocking`: which of the sites an inhibitor leaves a whole
  precursor still reaches (after arXiv:2610.22911); `surfaces.steric_fit`: whether a rigid
  molecule has room on one site or two, on any surface. `surfaces.find_ligands`: ligands
  with all they hold, as sites.
- `surfaces.sterics`: the shadow of a molecule (`adsorption_footprint`,
  `mean_projected_area`), how near two adsorbates come and the radius of the hard disk that
  excludes as much (`pairwise_exclusion_radius`), `buried_volume`, `approach_solid_angle`,
  `exposed_atoms`. `surfaces.site_spacing`; `numerics.union_of_disks`, an exact area, and
  `hemisphere_directions`. `docs/MSDEP_CROSS_AUDIT.md`: what of `msdep` belongs here.
- `python -m srxnkit.studio`: a page in the browser that shows structures, bands and results,
  colors atoms by role, and edits and saves structures. Nothing else to install.
- The scope in writing: thermochemistry, rates, Monte Carlo and deposition cycles belong to
  `msdep`, a package built on this one (`docs/MSDEP_HANDOFF.md`, `tests/test_scope.py`).
  Monte Carlo and deposition cycles were in the repository between releases and are now in
  `msdep`; the version from here is at commit `d027391`, which
  `git fetch origin refs/pull/66/head` brings.
- `networks.decomposition_network`: how the ligands of a precursor on a surface break by
  heat, each edge named for its mechanism (`reactions.decomposition_families`: beta-H and
  beta-alkyl elimination, alpha-H abstraction, metallaziridines, elimination from the third
  atom, cleavage within a ligand, reductive elimination, homolysis when asked for).
  `compare_with_bond_changes`, `step_ends`. `NetworkEdge.open_shell` marks radical steps.
- `atoms.load_umlip`: SevenNet, MACE, CHGNet, MatterSim, EMT or any callable by name, none
  of them a dependency; the model is in the provenance of every artifact.
  `atoms.refine_barrier_with_calculator`: a step of a fast potential converged again and
  verified with another. The verdict `mlip.spin_coverage` for radicals and O2 without spin.
- The keys of every artifact as types: `atoms.artifact_types`,
  `networks.artifact_types`.
- User guide: roles, all settings on one page, speed.
- Seven examples that check their own results and write the same set of files (tables,
  JSON, structures, figures): slabs and sites, adsorption and coverage, bands and
  saddles, roles in a network, connected paths and matching, speed, decomposition.
  `tests/test_examples.py` runs them.

### Changed

- `curvature_method="auto"` takes `"krylov"` in place of `"lanczos"` above `hessian_max_coordinates`, and so
  do the relaxations of `surfaces`, `atoms.force_bias_walk` and the studio: about a third more
  calls for the check of a minimum, and no soft negative curvature missed in the cases tried (F157).
- `surfaces.readback`: `count_orientations`, `nearest_surface_distances`, `positions_from_site`,
  `repeated_state` and `surface_contacts` had private names, though only other programs call them.
- The user guide says what is settled and what is experimental, and names the defects left open.
- What computes transitions is in `networks`, and `export` only writes files: `measure_transition`,
  `measure_approach`, `measure_network`, `TransitionStore` and `learn_transitions` are there,
  `path_fields` and `failure_of` in `atoms`, `path_degeneracy` in `graphs.degeneracy`. In 0.1.0 none of them was.
- The examples are in folders that follow the library, `surfaces`, `barriers`, `networks`,
  `running`, `literature` and `studies`, and are named after what they compute, without numbers.
  `examples/README.md` lists them, and what none of them shows yet.
- `graphs.degeneracy.path_degeneracy` counts the equivalent ways of a step without listing them: the same
  numbers in 171 cases, in 0.5 s where it took 4.4 s; up to 100 times faster on a slab.
- `numerics.ordered_pairs` takes the place of `paths.ligand_ways.bond_set`, which is gone, and of
  the copies of it.
- The package is built with hatchling in place of setuptools; pip fetches it by itself. The README
  installs with one command, `pip install "git+https://..."`.
- What `srxnkit.studio` is made of is in one folder, `srxnkit/studio/`. `python -m srxnkit.studio`
  and `srxnkit-studio` are as before; a workflow runs with `python -m srxnkit.studio.runner`.
- H2 and F2 are bonded at the length potentials give them. The sum of their covalent radii is a
  fifth too short, so H2 at 0.75 A and F2 at any length had no bond. `graphs.bonds.MOLECULE_BOND_A`
  now has 0.74 and 1.42 A for them, which every bond rule and `covalent_distance` use: H-H is
  bonded up to 0.89 A, F-F up to 1.70 A, and a new H-H is built at 0.74 A. No other pair changes.
- `graphs.bonds.bond_lengths`: `covalent_distance` of many pairs.
- `transition.connects_endpoints` passes, and with it `trusted`, when one symmetry operation of
  the held atoms lays both ends on the two sides of the saddle. The verdict says so; `reached`
  and `elementary` still ask for the ends themselves.
- The interpretation of `transition.connects_endpoints` says what was reached where that is
  known, and no longer calls a mirror image an intermediate, or a saddle between two
  intermediates one of a different event.
- `COORDINATES` and `surrogate_coordinates` are in `atoms.surrogate_features`, before in
  `atoms.surrogate_path`.
- `families="bond_change"` tries steps that the symmetry of a state makes of each other
  once, and counts them all: one step of Al(CH3)3 on a 2x2 cell of hydroxylated alumina
  takes 2.3 s instead of 45. States and paths are the same; a search cut off by
  `max_states` may stop with others of its last step.
- `networks.families`, `networks.contacts` and `networks.gas_artn` are split out of
  `networks.from_structures` and `networks.compute_gas`. What is imported from
  `srxnkit.networks` is as before. Of the modules themselves, the functions that give
  families, `is_organic`, `BOND_CHANGE` and `ORGANIC_ELEMENTS` are now in `families`,
  `proximity_pairs` and `touching_atoms` in `contacts`, and `gas_artn_exploration` with its
  limits in `gas_artn`; import them from there.
- The search over bond changes counts the electrons that stay unpaired once for each
  arrangement of bonds: steps with ozone are found in a third of the time.
- `surfaces.relax_candidates` also takes the arrangements of `coverage_candidates`:
  any `CandidateSet` (a slab, its sites, candidates with what is adsorbed last).
- The continuous integration lints `examples/` and installs the `plot` extra by name.
- `surfaces.coordination_numbers` and, above 64 atoms, `bond_pairs` search by cells: with the kernels 20
  and 7 times faster for 256 and 576 atoms. The result is the same.
- `atoms`, `surfaces` and `networks` load their modules on demand: 5 ms to import
  instead of 300 to 540.
- Every public function has a docstring and types for its arguments and result, which a
  test holds.

### Fixed

- `atoms.minimum_energy_path` with `refine` stopped with `ValueError` when an end was the highest image of
  the band, as for a step that only goes down. It returns a path without a saddle that is not
  trusted, and says why (F156).
- `force_calls` of `measure_transition` with a `guess` left out a second relaxation of both ends; that
  relaxation is gone (F170 in `docs/CASE_LOG.md`).
- `relax_to_minimum` moves a structure off a soft mode that only its vibrational analysis sees: a light
  atom could be left on a saddle and the structure be refused (C46 in `docs/CASE_LOG.md`).
- Steps whose descents ended on one symmetric copy of both ends were trusted and yet left out of
  the hand-off.
- The hand-off counted only modes below -50 cm^-1 as imaginary, so a verified saddle of a heavy atom,
  such as Pt hopping on Pt(111), had none and did not converge. The floor its saddle was verified
  with counts now (C45 in `docs/CASE_LOG.md`).
- A molecule of a main-group metal with an odd number of electrons, such as Al(CH3)2, could leave the
  surface although radicals were not allowed: the bond rules do not count the electrons of a metal.
  Now its electrons are counted; one with a transition metal may have an odd one, as before (C44 in
  `docs/CASE_LOG.md`).
- `GuardReport.absorb` took on nothing from a `GuardReport`, which the results of `networks` hold, and
  said nothing: a report could stay trusted over a failed step. It takes a report and its plain data
  (C43 in `docs/CASE_LOG.md`).
- `networks.explore_network` built the states and bands of the lower face
  (`side="bottom"`) above the slab: `realize_network` and `network_bands` had to be told
  `normal=-1.0`, and it had no way to. A network now knows its side (`ReactionNetwork.normal`), and
  they, `network_structures` and `released_molecules` go by it unless told otherwise.
- The step `reaction_network` of a workflow built the states of the lower side of a slab
  (`side="bottom"`) with the gas above.
- A job of the studio that is cancelled is recorded as cancelled. On Linux and macOS it could read
  as failed, when the end of its worker processes reached the run before its own.
- `interpolation="fragments"`, and `"idpp"` where its images are not sound, stopped with
  `ValueError` when every atom counts as substrate, as a metal atom on its own metal does. The
  images are then straight, polished by IDPP and checked as the others.
- `eigenvector_following` measures the curvature along the mode before it calls itself
  converged on a Hessian made of updates; it had called a flat place without a negative
  curvature a saddle.
- `numerics.rotation_onto` between directions opposite but for round-off divided by zero, and
  with it `surfaces.buried_volume` right above an atom.
- `saddles.eigenvector_following` with a Hessian it was given, another potential's in
  `atoms.refine_barrier_with_calculator`: when that leads away from the saddle, the search
  goes back to where the force was least before it computes its own. It went on from where
  it had been led, and could end on the saddle of another step.
- `transition.saddle_above_ends`: a saddle below one of the ends it is quoted between is a
  failure. It was reported as trusted, with a warning.
- `atoms.connected_path`: a highest image with bonds that neither end has is relaxed, and
  where it keeps them it joins the chain as an intermediate. Before, the search was sent to
  a saddle from inside a shallow minimum and did not converge.
- `saddles.eigenvector_following` measures the curvature along its mode after every 0.2 A
  and computes the Hessian again when the updates have its sign wrong; after that it follows
  a mode that is unstable where it now is. Before, it could climb a stiff bond by 5 eV.
  `bofill_update` is now in `saddles.tracked_hessian`.
- `atoms.find_saddle` and `connected_path` leave several soft imaginary modes one after the
  other, start each search on the Hessian of the analysis, and end it with the dimer where
  the surface is flat. Before, one push was made, with a new Hessian every 10 steps.
  `saddles.leave_extra_negative_modes` takes `initial_hessian`.
- `find_groups` on a slab with an inhibitor on it: the atoms of the inhibitor lifted the
  mean height above the groups, and none was found on the upper side. When the slab
  carries roles, the sides are now those of the solid.
- `trusted` was true beside verdicts that say the number is not the one asked for. Now a
  failure: `transition.connects_endpoints` when a descent misses an end,
  `network.clean_surface`, `network.reactants`, `network.refined_ends`, `mlip.spin_coverage`
  of a calculator known to have no spin, and `relaxation.minima` when the lowest structure is
  no minimum. Of a step joined by `connected_path` the chain is judged, not the first band.
  Stored results of `literature/metal_surface_barriers` and `literature/deposition_barriers` were judged again: four are no longer trusted.
- `GuardReport.trusted` is false, and `worst` of its record `None`, when nothing was checked;
  `GuardReport.checked`. A `connected_path` stopped before its end had said `trusted: true`.
- `atoms.find_saddle` with one of `initial` and `final` asks for that one only, and of two ends
  with the same bonds a descent is named after the nearer (`identity="bond_graph"`).
- Records name the version and commit of srxnkit itself, and whether its files were changed
  (`srxnkit`, `validation.provenance.library_state`): in every artifact, in the items a network
  run leaves in its `workdir`, and in the manifests of the studio and the examples, there in
  place of `srxnkit_version`. The commit under `git` was that of the folder the run was started
  in; it is now under `working_folder`.
- A sound saddle no longer logs a failure of `vib.imaginary_modes`: `expected_order` in
  `atoms.modes_from_calculator` and `validation.mode_checks.analyze_modes`.

## 0.1.0

### Added

- The layers as subpackages, lowest first in `srxnkit.LAYERS`; `tests/test_layers.py`
  (each layer imports only the layers below it); CI running ruff and the
  tests on Python 3.10 and 3.12; contribution guidelines, issue forms and a
  pull request template. Licensed LGPL-2.1-or-later.
- `srxnkit.numerics`: the shortest periodic image of a displacement in any
  cell (exact in skewed ones, where rounding fractional coordinates is not),
  proper rotations (Rodrigues, onto a direction without mirroring, Kabsch
  without reflection), and the trapezoid rule under either NumPy spelling;
  `srxnkit.numerics.units`: CODATA 2018 constants and the conversions
  between eV, K, THz, bar and amu, the mode energy of a dynamical-matrix
  eigenvalue refusing an imaginary mode.
- `srxnkit.validation`: the verdict a check returns (`Verdict`, its
  `Severity`, with `LAW` apart from `FAIL`; what the check is blind to) and
  the `GuardReport` a result carries, which absorbs the reports of the
  results it was built from without lowering their severity;
  `validation.transition_checks`: the order of a stationary point, whether a band
  connects its endpoints, a band's start and its climbing image;
  `validation.modes`: vibrational modes from a finite-displacement Hessian,
  full or partial (an active region), with its asymmetry, numerical zero
  modes, participation and inverse participation, MAC matching and the
  harmonic state energies, refusing to guess how many zero modes to drop;
  `validation.mode_reduction`: the displacements a symmetric structure needs and
  the force columns rebuilt from them; `validation.mode_checks`: the verdicts
  on a finished set of modes; `validation.provenance`: hashes, git state, the
  versions of every loaded package, the ASE calculator and only the
  arguments a run read; `validation.records`: JSON records written atomically
  that keep their previous revisions.
- `srxnkit.symmetry`: a symmetry operation as data (Cartesian rotation,
  translation and the atom permutation it induces), orbits and stabilizers;
  the space group of a crystal and the layer group of a slab from spglib,
  split into the operations that keep the surface and those that exchange
  its faces, with the point group and primitive lattice; the rotational
  symmetry number of a molecule from its coordinates, robust to relaxation
  noise; and the lattice of adsorption sites on a surface, whose pair
  classes are orbits of pairs and whose supercell permutations reduce
  adsorbate arrangements to orbits with their multiplicities.
- `srxnkit.graphs`: one table per question asked of an element (metal or
  not, closed-shell and surface valences, Pauling electronegativity, van der
  Waals radius); the one bond rule (covalent radii times a scale, to the
  nearest periodic image) giving the bonded pairs of a structure or of a
  molecule inside one as plain data, bond-graph isomorphisms by refined
  colors, and the atom permutations of a slab's layer operations; and the
  relabeling of one structure's atoms onto another's by the least motion
  that keeps every bond, fragments moving as one through a periodic cell.
- `srxnkit.networks`: reaction networks generated by reaction families on
  bond graphs. States are bond graphs with a gas ledger; families (molecular
  adsorption, ligand exchange, hydrogen transfer, alpha transfer, reductive
  elimination and oxidative addition, homolysis, and more) rewrite them
  within a reach in bonds or contacts; canonical keys by Weisfeiler-Lehman
  refinement minimized over the slab's operations collapse equivalent
  states and count path degeneracies, confirmed by exact isomorphism; atom
  balance is a law; a beam and a size limit are reported; pruning by
  reaction energy; gas-phase networks of one or two molecules.
- `srxnkit.saddles`: minima and saddles of any objective -- a function of a
  flat coordinate vector returning energy and forces, never an atoms object.
  Call counting and the rigid-body projector; FIRE as a stepper and a
  minimizer; the lowest curvature mode by Lanczos or by dimer rotation and
  the finite-difference Hessian; the dimer method; ARTn, with a push from
  the bonds a step forms and breaks and a sequential design of the next
  push; P-RFO eigenvector following to a saddle of a chosen order,
  eigenmode-following relaxation to a true minimum, and the descent from a
  saddle to the minima it joins; and the result records.
- `srxnkit.paths`: paths between minima on the same objectives. The nudged
  elastic band with the improved tangent and a climbing image (stopped and
  put back when it is pulled up a wall), the energy profile along it and the
  spline maximum between images; freezing- and growing-string paths grown
  from both endpoints as a start for the band; and the connection database
  of minima and saddles, the next pair to join by missing-connection
  Dijkstra and the chain with the lowest highest saddle.
- `srxnkit.reactions.bond_changes`: elementary steps without reaction
  templates. `enumerate_bond_edits` lists every way to break and form up to
  two bonds each that valence, reach and ring size allow, with exact
  degeneracies; pi bonds are solved for, so additions and insertions need no
  third bond change. `BondChange` applies it to network states, with gas
  molecules reacting on arrival and the surface framework held.
- `srxnkit.geometry`: starting structures from bond graphs over a held
  substrate. `embed_graph` keeps the lengths and angles two graphs share and
  sets contacts by van der Waals radii, keeps every pair it does not bond
  (two bonds apart included, two metals excepted) beyond where a bond is
  read (`APART_SCALE`), and with `restarts` turns the moving pieces when the
  result is not sound, keeping the best; `reaction_pairs` builds the
  reactant and product of one step together, from several orientations, and
  returns only pairs whose bonds, handedness and contacts are right.
  In `srxnkit.networks`, `half_reaction_network`, `coreactant_network`, `coadsorbed_network` and
  `gas_phase_network` generate a network from a slab and its molecules (or
  molecules alone), the families of a protonolysis chosen by the molecule
  and the placements reduced by the slab's symmetry;
  `state_structures.build_structure` builds a state's structure from its
  parent's with `embed_graph`, `state_of` reads a structure back, and
  `network_structures` gives every state its start, nothing relaxed;
  `exchange` builds the structures of one ligand exchange. Example:
  `examples/studies/aminosilane_on_silica`, DIPAS on hydroxylated SiO2.
- `srxnkit.networks`: a reaction network generated, computed and drawn.
  `realize_network` builds every state from its parent's relaxed structure
  and relaxes it, giving a state whose graph does not survive an infinite
  level; levels prune the network; `network_bands` runs bands on the kept
  edges only, the by-product lifted off; `artn_exploration` reports minima
  the families did not generate; `explore_network` runs them in that order.
  `explore_gas_network` is the gas-phase counterpart: each molecule relaxed
  alone, a state's level the sum of its molecules, bands between reactant
  and product complexes (`band_complexes`) with the barrier also given from
  the separated molecules, ARTn coverage with a Good-Turing estimate of what
  is unseen. A step's rate is passed in as a function of the relaxed
  endpoints and saddle. `drawings` draws states and routes as structural
  formulas (the `draw` extra). Example: `examples/studies/gas_ligand_exchange`,
  Mo(NtBu)2(NMe2)2 and CPME.
- `srxnkit.paths.saddle_from_band`: from a band to the saddle that joins its
  ends. A band across which a bond jumps between two images is refined there;
  a stalled saddle search is restarted afresh; a descent that stops at neither
  end is relaxed further before it counts as another minimum. The band, the
  search and the minimizer are passed in as functions.
- `srxnkit.reactions.metal_surfaces`: elementary steps over a metal. The
  surface is one bonding partner whatever the site, so that an adsorbate
  leaves a hollow in one change; atop, bridge and hollow sites are assigned to
  each step afterwards.
- `srxnkit.paths.ligand_motion`: first images of a band in which ligands go
  around their metal. `match_ligands` numbers one end like the other by the
  shortest such path, over all exchanges of equal ligands and of equal atoms
  in them; `ligand_images` turns the molecule as a whole and each ligand about
  the metal with all of its donors, chelates and rings included, and leads
  ligands past each other; `image_report` measures any images, between them as
  well. `examples/studies/ligand_images` compares numberings and image generators on
  five complexes.
- `srxnkit.surfaces`: surface states. One `Site` record for a top, bridge
  or hollow site (`adsorption_sites`, grouped into orbits by the slab's layer
  operations), a dangling bond of a covalent surface (`dangling_bonds`, with
  its direction, orbit and capping atom) or a reactive group
  (`functional_groups`); a molecule placed on a site along its direction and
  moved clear of the surface, in one start per symmetry-distinct binding atom,
  orientation and conformer; `adsorption_candidates` and
  `dissociated_candidates` with their multiplicities; `scan_slab_size` for
  the thickness and width an adsorption energy needs; `relax_candidates`,
  relaxed to true minima, read back and merged when one minimum; and
  pictures of the sites and candidates (the `plot` extra).
- `srxnkit.atoms`: minima, saddles and paths of any ASE structure through
  any ASE calculator. The active atoms of a structure as an objective, with
  what may move rigidly and endpoints unwrapped across periodic boundaries;
  a separately built endpoint renumbered, keeping every bond, to the
  shortest path its ligands need; the first band from the bond graph (IDPP, or `ligand_images`
  turned about the metal where IDPP would tear a ligand);
  `relax_to_minimum`, `find_saddle` (dimer, ARTn, eigenvector following) and
  `minimum_energy_path`, each saddle checked by a vibrational analysis and a
  descent to the minima it joins, written as JSON and extended XYZ;
  `connected_path` and `barrier_between` through intermediates; the Hessian
  by finite displacement, symmetry-reduced when operations are given; and a
  gas molecule isolated and relaxed to a true minimum. A `slow` test marker.
- Documentation: `docs/USER_GUIDE.md`, conventions, data structures, workflows
  and limits, and a new README; the programs in both are run by
  `tests/test_documentation.py`. `docs/MODULE_MAP.md` says which function
  answers which question, `docs/BENCHMARKS.md` what is checked against known
  answers, `docs/CASE_LOG.md` which failures were found.
- `reactions.BondChange(bimolecular=True)`: steps between atoms that no path
  joins; the network builders of `geometry` take `families="bond_change"`.
- `reactions.gas_species`, `species_names`: gas molecules told apart by their
  graph, so that isomers of one formula are different states.
- `reactions.multiple_bonds`: which bonds are double or triple; structures are
  built with their lengths.
- `eigenvector_following(initial_hessian=, max_refreshes=)`: a search may start
  from the Hessian of another calculation, and measures its own when that one
  misleads it.
- `numerics.reduced_lattice`, `numerics.unit_vector`, `graphs.bonds.bridge_bonds`,
  `atoms.band_start.with_stored_ends`.
- Benchmarks: 28 surfaces, adatoms on stepped surfaces, networks of pi-bound
  ligands, ligands that bridge two metals, first images compared with IDPP, and
  invariance under other descriptions of the same system.

- `numerics.on_one_line`, `check_positions`, `check_cell`, `check_settings`;
  `geometry.placement_verdict`, why a state could not be given its bonds, in the
  detail of `network.embedding`; `validation.transition_checks.no_flat_direction`.
- `tests/test_api_contract.py`: every public name is documented, importing the
  package loads no heavy library, and malformed input is refused.
- User guide: troubleshooting.
- `surfaces.generate_slabs`: every distinct termination of a crystal plane, with
  its faces, charge, dipole and polarity.
- `surfaces.bidentate_candidates`, `place_bidentate`: a molecule held by two of its
  atoms.  `surfaces.coverage_candidates`, on `symmetry.distinct_arrangements`:
  several adsorbates in a cell.  Both with exact multiplicities.
- `surfaces.coordination_numbers`: plain and generalized, of atoms and sites.
- `atoms.match_structures`: whether two molecules, slabs or crystals are one
  structure, by which motion and numbering, and if not, why.
- `divalent` in `gas_phase_network`, `enumerate_gas_network`, `gas_families`,
  `BondChange`, `closed_shell` and `unpaired_electrons`: elements that may keep two
  bonds and a lone pair, so that silylenes and germylenes are states. Checked
  against the published pyrolysis of silane and disilane.
- `OxygenTransfer`, and `coreactant_network` with an oxidant (O3, N2O): ligands
  burnt to alkoxide, formate, bicarbonate and hydroxyl, with the gases that leave.
  Checked against published half-reactions of Al2O3 and ZrO2 deposition.
- `numerics.neighbors_within`: every pair of atoms within a cutoff, all periodic
  images included, in cells of any shape; `numerics.spanning_cell`.
- `atoms.MinimumPathSettings` and `ConnectedPathSettings`: the settings of
  `minimum_energy_path` and `connected_path` as one frozen record, given as
  `options`.  The keywords stay, with the same names and defaults.
- The same for `find_saddle` (`atoms.SaddleSearchSettings`) and for the functions
  that make and compute networks (`networks.network_settings`):
  `EnumerationSettings`, `HalfReactionSettings`, `CoreactantSettings`,
  `CoadsorptionSettings`, `SurfaceBandSettings`, `GasBandSettings`,
  `SurfaceExplorationSettings`, `GasExplorationSettings`.

### Changed

- Subpackages named by what they do. `evidence` is `validation`. `networks` is the
  whole of a reaction network: the builders that were in `geometry`, the
  enumeration, and `computed_networks`; the states and reaction families
  below it are `reactions`. Modules: `validation.transition_checks`
  (`transitions`), `mode_reduction` (`reduction`), `records` (`files`);
  `geometry.state_structures` (`network_states`); `surfaces.relaxation`
  (`endpoints`). The old names are gone.
- A saddle with a direction of no curvature is not trusted, nor is a chain of
  saddles when any check of one of them failed.
- `ConnectionGraph.path` compares chains saddle by saddle from the highest down;
  equal highest saddles were told apart by the number of steps.
- Coordinates, cells and settings that are not finite, empty or on the wrong
  side of zero raise a `ValueError` that names them.
- Two metals with a non-metal between them are not bonded, unless a third metal
  is bonded to both (`graphs.bonds.SCREENING_ANGLE_DEG`).  Bond graphs of oxides and
  of bridged complexes lose their metal-metal bonds.
- A slip of a pi system counts as one bond change, not as its several bonds.
- `nudged_elastic_band(ends=)` takes the ends' energies and forces when they are
  known, and the searches of `atoms` no longer compute them again.
- State keys, step enumeration, the numbering of ligands and records are
  worked out several times faster, with the same results.
- `validation.provenance.git_describe` asks git at most once a minute.
- `surfaces.relax_candidates` counts two relaxed starts as one minimum only if they
  also lie on each other, every atom within `same_displacement_A` (0.5 A) of its
  partner; `None` gives the old rule, end state and energy alone.
- networkx 2.8 is enough.
- `geometry` comes right after `reactions` in `srxnkit.LAYERS`.
- Large modules are divided by what they do, and every name can still be imported
  from where it was: `paths.ligand_motion` (`ligand_numbering`, `ligand_ways`,
  `image_checks`), `atoms.search` (`relaxation`, `saddle_search`, `band_search`,
  `path_settings`), `atoms.connect` (`connection_database`), `reactions.states`
  (`valence`), `validation.modes` (`active_regions`, `mode_localization`).

### Fixed

- O3, N2O, SO2 and molecules with a nitro or nitrate group are closed shell.
- A hydrogen transfer no longer leaves an adsorbate with an unpaired electron, and
  an atom on a metal takes no more pi bonds than its valence allows.
- The dangling bond of an atom in the plane of its three neighbors points out of
  the surface on every machine; round-off used to decide.
- `embed_graph` with restarts keeps the result with the right bonds when another has
  as many faults; round-off used to decide.
- A molecule released between two atoms that then bond, as the H2 of
  `H3Si-SiH3 -> H2Si=SiH2 + H2`, no longer stays between them in the structure
  built for the products.
- A printed verdict said the opposite of what `blind_to` holds.
- Linear molecules a relaxation left 0.001 Å off a line: they were nonlinear, and
  the vibrational analysis lost one of their bends.
- A coordinate that is not a number ended the process inside spglib.
- `minimum_image` and the site finder depended on the choice of cell vectors
  when these were strongly skewed.
- Dangling bonds of oxides, and bridge sites around a vacancy.
- First images: branches of a ligand turn about their bonds instead of
  shrinking, and molecules of several metals turn as a whole.
- Structures of crowded states: the unfrozen surface makes room.
- CO and isocyanides are closed-shell molecules; a water on a metal takes no
  third hydrogen; an alkene held by one carbon is found.
- spglib is called without deprecation warnings and without changing its error
  handling for other programs.
- `connected_path(permutation_invariant=True)`: two minima that differ by an exchange
  equal to a reflection were sometimes counted as two, depending on round-off.
