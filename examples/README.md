# Examples

The folders follow the library: `surfaces`, `barriers` and `networks` in the order a study
goes, then `running` for how to run them, `literature` for published numbers, and `studies` for
larger work. An example is named after what it computes, without a number, so that a new one
moves no other. The first four groups use small systems with EMT, an analytic potential, or no
energy at all. They and `literature` check their own results and write the same set of files.

New here: [surfaces/slabs_and_sites](surfaces/slabs_and_sites/README.md), then
[barriers/bands_and_saddles](barriers/bands_and_saddles/README.md), then
[networks/half_reaction_with_inhibitor](networks/half_reaction_with_inhibitor/README.md).

## `surfaces`: slabs, sites, and what fits on them

| Example | Shows | Main functions |
|---|---|---|
| [surfaces/slabs_and_sites](surfaces/slabs_and_sites/README.md) | slabs, sites, coordination numbers, polarity, dangling bonds | `generate_slabs`, `find_adsorption_sites`, `coordination_numbers`, `find_dangling_bonds` |
| [surfaces/adsorption_and_coverage](surfaces/adsorption_and_coverage/README.md) | distinct ways to adsorb, on one site, on two, at a coverage | `adsorption_candidates`, `bidentate_candidates`, `coverage_candidates`, `relax_candidates` |
| [surfaces/sterics_and_blocking](surfaces/sterics_and_blocking/README.md) | $B_2$ exclusion radii, site spacing $g(r)$, precursor blocking, and one checked kinetics handoff | `pairwise_exclusion_radius`, `site_spacing`, `evaluate_precursor_blocking`, `build_handoff` |
| [surfaces/split_molecules_and_slab_size](surfaces/split_molecules_and_slab_size/README.md) | where the pieces of a split molecule go; how many layers and how wide a cell an energy needs | `dissociated_candidates`, `relax_candidates`, `scan_slab_size`, `smallest_converged` |

## `barriers`: paths and transition states

| Example | Shows | Main functions |
|---|---|---|
| [barriers/bands_and_saddles](barriers/bands_and_saddles/README.md) | barriers, what proves a saddle, first images from the bond graph | `minimum_energy_path`, `find_saddle`, `match_endpoint`, `ligand_images` |
| [barriers/paths_through_minima](barriers/paths_through_minima/README.md) | the lowest way through several minima; when two structures are one | `connected_path`, `match_structures` |
| [barriers/surrogate_and_force_bias](barriers/surrogate_and_force_bias/README.md) | transition states with few evaluations on a GP surrogate; rearrangements found by force-biased walks | `surrogate_transition_state`, `surrogate_saddle_search`, `force_bias_walk`, `collect_rearrangements` |
| [barriers/fewer_force_calls](barriers/fewer_force_calls/README.md) | the same barriers in fewer force calls | `minimum_energy_path`, `refine="surrogate"`, `QUICK_DESCENT` |

## `networks`: which steps there are

| Example | Shows | Main functions |
|---|---|---|
| [networks/half_reaction_with_inhibitor](networks/half_reaction_with_inhibitor/README.md) | a reaction network beside an inhibitor that has to stay whole | `StructureRoles`, `enumerate_network`, `half_reaction_network`, `network_structures` |
| [networks/ligand_decomposition](networks/ligand_decomposition/README.md) | how precursors on a surface fall apart, and barriers by two potentials | `decomposition_network`, `step_ends`, `load_umlip`, `refine_barrier_with_calculator` |
| [networks/network_barriers](networks/network_barriers/README.md) | a whole network computed: states relaxed, a verified barrier on each step, a run taken up again, bands refined with a second potential | `explore_network`, `explore_gas_network`, `released_molecules`, `read_bands`, `refine_network_bands` |
| [networks/second_half_reaction](networks/second_half_reaction/README.md) | what water or ozone does to the ligands a precursor left, and both gases at once | `coreactant_network`, `coadsorbed_network`, `families="bond_change"` |

## `running`: speed and workflows

| Example | Shows | Main functions |
|---|---|---|
| [running/parallel_speed](running/parallel_speed/README.md) | compiled loops, threads, processes, and when none are started | `accelerated`, `set_threads`, `n_workers`, `effective_workers` |
| [running/studio_workflows](running/studio_workflows/README.md) | portable `workflow.json` pipelines executed headlessly across Windows and Linux | `task_catalog`, `validated_workflow`, `run_workflow` |

## `literature`: beside published numbers

Numbers and mechanisms of papers beside those of `srxnkit`. No expected value was made with
the library; each README says where it comes from, what was read, and what differs. The
first three compute no energy. The last two build structures by default, and
find saddles with `--stage compute --calculator sevennet:7net-omni`, or another potential
that `load_umlip` knows and you have installed.

| Example | Beside | Sources |
|---|---|---|
| [literature/slab_and_site_counts](literature/slab_and_site_counts/README.md) | polarity of ionic surfaces, unique sites, generalized coordination numbers | Goniakowski et al., Rep. Prog. Phys. 71, 016501 (2008), [10.1088/0034-4885/71/1/016501](https://doi.org/10.1088/0034-4885/71/1/016501); Boes et al., J. Phys. Chem. A 123, 2281 (2019), [10.1021/acs.jpca.9b00311](https://doi.org/10.1021/acs.jpca.9b00311); Calle-Vallejo et al., Science 350, 185 (2015), [10.1126/science.aab3501](https://doi.org/10.1126/science.aab3501) |
| [literature/buried_volumes](literature/buried_volumes/README.md) | buried volumes of phosphines and carbenes; silanes whole and as fragments | Clavier, Nolan, Chem. Commun. 46, 841 (2010), [10.1039/b922984a](https://doi.org/10.1039/b922984a); Falivene et al., Nat. Chem. 11, 872 (2019), [10.1038/s41557-019-0319-5](https://doi.org/10.1038/s41557-019-0319-5); Kim et al. (2026), [arXiv:2610.22911](https://arxiv.org/abs/2610.22911) |
| [literature/reaction_mechanisms](literature/reaction_mechanisms/README.md) | the steps of Al(CH3)3 with ozone; decomposition of two amides | Kayanuma et al., ACS Omega 6, 26282 (2021), [10.1021/acsomega.1c03326](https://doi.org/10.1021/acsomega.1c03326); Goldstein et al., J. Phys. Chem. C 112, 19530 (2008), [10.1021/jp804296a](https://doi.org/10.1021/jp804296a); Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010), [10.1021/am900807a](https://doi.org/10.1021/am900807a); Rodriguez-Reyes, Teplyakov, J. Phys. Chem. C 112, 9695 (2008), [10.1021/jp800436w](https://doi.org/10.1021/jp800436w) |
| [literature/metal_surface_barriers](literature/metal_surface_barriers/README.md) | dissociation of H2, CH4 and N2 on Cu, Pt, Ni and Ru | Tchakoua et al., J. Chem. Theory Comput. 19, 245 (2023), [10.1021/acs.jctc.2c00824](https://doi.org/10.1021/acs.jctc.2c00824) |
| [literature/deposition_barriers](literature/deposition_barriers/README.md) | Al(CH3)3 and H2O, an aminosilane on Si-OH, silanes on Si(100) | Widjaja, Musgrave, Appl. Phys. Lett. 80, 3304 (2002), [10.1063/1.1473237](https://doi.org/10.1063/1.1473237); J. Nanosci. Nanotechnol. (2014), [10.1166/jnn.2014.9474](https://doi.org/10.1166/jnn.2014.9474); Kang, Musgrave, Phys. Rev. B 64, 245330 (2001), [10.1103/PhysRevB.64.245330](https://doi.org/10.1103/PhysRevB.64.245330); Smardon, Srivastava, J. Chem. Phys. 123, 174703 (2005), [10.1063/1.2087347](https://doi.org/10.1063/1.2087347) |

## `studies`: larger work

These have their own output, described in each:

| Study | Shows |
|---|---|
| [studies/gas_ligand_exchange](studies/gas_ligand_exchange/README.md) | ligand exchange in the gas phase, from networks to structures |
| [studies/aminosilane_on_silica](studies/aminosilane_on_silica/README.md) | the half reaction of an aminosilane on hydroxylated SiO2: states and their structures |
| [studies/ligand_images](studies/ligand_images/README.md) | first images of real complexes, three ways |
| [studies/saddle_search_cost](studies/saddle_search_cost/README.md) | evaluations a saddle takes: searches on the surface itself, on a Gaussian process and on three linear surrogates |
| [studies/tma_on_alumina](studies/tma_on_alumina/README.md) | Al(CH3)3 on hydroxylated alumina: steps found by force-biased walks, and barriers written as a hand-off file; needs `sevennet` |
| [studies/transition_learning](studies/transition_learning/README.md) | hops, exchanges, dimers, adsorption and desorption on nine metal surfaces, computed in rounds that a learned barrier model chooses; one catalog of all |

## Not shown yet

No example calls these. The [user guide](../docs/USER_GUIDE.md) describes them.

| Part | Functions |
|---|---|
| barriers of a network from a workflow file | the `network_barriers` step |

Coverages at a pressure and deposition cycles are not here: they belong to `msdep`
([docs/MSDEP_HANDOFF.md](../docs/MSDEP_HANDOFF.md)).

## Results

The README of each example shows one figure and its main numbers. `results/` beside it holds
the summary of the full run with all figures and checks. To renew one:

    python examples/surfaces/slabs_and_sites/run.py --out runs/sites
    python examples/_common/publish.py runs/sites

`publish.py` refuses a quick run and one of which a check failed. The computed barriers of
`metal_surface_barriers` and `deposition_barriers` are read from `computed.json`, and the column `trusted` says which of
them passed every check. `study_figures.py` draws the figures of `ligand_images` and
`saddle_search_cost`.

## Run

    pip install ".[plot]"
    python examples/surfaces/slabs_and_sites/run.py --quick --out runs/sites

`--quick` takes 2 to 5 s on an idle machine, `--out` defaults to `output/` beside `run.py`.
The exit code is 0 when every check passed, 1 otherwise.

## What each of the fifteen checked examples writes

| File | Holds |
|---|---|
| `summary.md` | what was done, tables, figures, and every check with its result |
| `manifest.json` | version, whether the compiled loops were used, arguments, time, the potentials loaded, `trusted`, all files |
| `data/results.json` | every number, the unit in its key (`barrier_eV`), `verdicts`, `trusted` |
| `data/table.csv` | the main table |
| `structures/*.extxyz` | structures and trajectories, with energies, forces, roles or site labels where there are any |
| `figures/*.png`, `*.svg` | each figure at 300 dpi (150 with `--quick`) and as a vector drawing |

A new run into the same folder removes the files the last one listed in its
manifest, and nothing else. `_common/` holds what they share: `bundle.py`
writes these files, `plotting.py` holds the style of the figures, and `publish.py` copies a
run to `results/`.
