# Examples

The first ten show one part of the library each, on small systems with EMT, an
analytic potential, or no energy at all, and check their own results. They
and the five from the literature write the same set of files.

| Example | Shows | Main functions |
|---|---|---|
| [01_slab_sites_and_coordination](01_slab_sites_and_coordination/README.md) | slabs, sites, coordination numbers, polarity, dangling bonds | `generate_slabs`, `find_adsorption_sites`, `coordination_numbers`, `find_dangling_bonds` |
| [02_adsorption_bidentate_and_coverage](02_adsorption_bidentate_and_coverage/README.md) | distinct ways to adsorb, on one site, on two, at a coverage | `adsorption_candidates`, `bidentate_candidates`, `coverage_candidates`, `relax_candidates` |
| [03_graph_bands_saddles_and_evidence](03_graph_bands_saddles_and_evidence/README.md) | barriers, what proves a saddle, first images from the bond graph | `minimum_energy_path`, `find_saddle`, `match_endpoint`, `ligand_images` |
| [04_role_guided_reaction_network](04_role_guided_reaction_network/README.md) | a reaction network beside an inhibitor that has to stay whole | `StructureRoles`, `enumerate_network`, `half_reaction_network`, `network_structures` |
| [05_connected_path_and_matching](05_connected_path_and_matching/README.md) | the lowest way through several minima; when two structures are one | `connected_path`, `match_structures` |
| [06_acceleration_and_parallelism](06_acceleration_and_parallelism/README.md) | compiled loops, threads, processes, and when none are started | `accelerated`, `set_threads`, `n_workers`, `effective_workers` |
| [07_intraligand_decomposition](07_intraligand_decomposition/README.md) | how precursors on a surface fall apart, and barriers by two potentials | `decomposition_network`, `step_ends`, `load_umlip`, `refine_barrier_with_calculator` |
| [08_surrogate_and_force_bias_search](08_surrogate_and_force_bias_search/README.md) | transition states with few evaluations on a GP surrogate; rearrangements found by force-biased walks | `surrogate_transition_state`, `surrogate_saddle_search`, `force_bias_walk`, `collect_rearrangements` |
| [09_sterics_sites_and_handoff](09_sterics_sites_and_handoff/README.md) | $B_2$ exclusion radii, site spacing $g(r)$, precursor blocking, and one checked kinetics handoff | `pairwise_exclusion_radius`, `site_spacing`, `evaluate_precursor_blocking`, `build_handoff` |
| [10_declarative_studio_workflows](10_declarative_studio_workflows/README.md) | portable `workflow.json` pipelines executed headlessly across Windows and Linux | `task_catalog`, `validated_workflow`, `run_workflow` |

Coverages at a pressure and deposition cycles are not here: they belong to `msdep`
([docs/MSDEP_HANDOFF.md](../docs/MSDEP_HANDOFF.md)).

## Literature Validation Benchmarks (`lit_01`–`lit_05`)

Numbers and mechanisms of papers beside those of `srxnkit`. No expected value was made with
the library; each README says where it comes from, what was read, and what differs. The
first three compute no energy. The last two build structures by default, and
find saddles with `--stage compute --calculator sevennet:7net-omni`, or another potential
that `load_umlip` knows and you have installed.

| Example | Beside | Sources |
|---|---|---|
| [lit_01_slabs_catkit_and_gcn](lit_01_slabs_catkit_and_gcn/README.md) | polarity of ionic surfaces, unique sites, generalized coordination numbers | Goniakowski et al., Rep. Prog. Phys. 71, 016501 (2008), [10.1088/0034-4885/71/1/016501](https://doi.org/10.1088/0034-4885/71/1/016501); Boes et al., J. Phys. Chem. A 123, 2281 (2019), [10.1021/acs.jpca.9b00311](https://doi.org/10.1021/acs.jpca.9b00311); Calle-Vallejo et al., Science 350, 185 (2015), [10.1126/science.aab3501](https://doi.org/10.1126/science.aab3501) |
| [lit_02_sambvca_and_asd_sterics](lit_02_sambvca_and_asd_sterics/README.md) | buried volumes of phosphines and carbenes; silanes whole and as fragments | Clavier, Nolan, Chem. Commun. 46, 841 (2010), [10.1039/b922984a](https://doi.org/10.1039/b922984a); Falivene et al., Nat. Chem. 11, 872 (2019), [10.1038/s41557-019-0319-5](https://doi.org/10.1038/s41557-019-0319-5); Kim et al. (2026), [arXiv:2610.22911](https://arxiv.org/abs/2610.22911) |
| [lit_03_ald_and_decomposition_mechanisms](lit_03_ald_and_decomposition_mechanisms/README.md) | the steps of Al(CH3)3 with ozone; decomposition of two amides | Kayanuma et al., ACS Omega 6, 26282 (2021), [10.1021/acsomega.1c03326](https://doi.org/10.1021/acsomega.1c03326); Goldstein et al., J. Phys. Chem. C 112, 19530 (2008), [10.1021/jp804296a](https://doi.org/10.1021/jp804296a); Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010), [10.1021/am900807a](https://doi.org/10.1021/am900807a); Rodriguez-Reyes, Teplyakov, J. Phys. Chem. C 112, 9695 (2008), [10.1021/jp800436w](https://doi.org/10.1021/jp800436w) |
| [lit_04_sbh17_metal_barriers](lit_04_sbh17_metal_barriers/README.md) | dissociation of H2, CH4 and N2 on Cu, Pt, Ni and Ru | Tchakoua et al., J. Chem. Theory Comput. 19, 245 (2023), [10.1021/acs.jctc.2c00824](https://doi.org/10.1021/acs.jctc.2c00824) |
| [lit_05_ald_and_si100_barriers](lit_05_ald_and_si100_barriers/README.md) | Al(CH3)3 and H2O, an aminosilane on Si-OH, silanes on Si(100) | Widjaja, Musgrave, Appl. Phys. Lett. 80, 3304 (2002), [10.1063/1.1473237](https://doi.org/10.1063/1.1473237); J. Nanosci. Nanotechnol. (2014), [10.1166/jnn.2014.9474](https://doi.org/10.1166/jnn.2014.9474); Kang, Musgrave, Phys. Rev. B 64, 245330 (2001), [10.1103/PhysRevB.64.245330](https://doi.org/10.1103/PhysRevB.64.245330); Smardon, Srivastava, J. Chem. Phys. 123, 174703 (2005), [10.1063/1.2087347](https://doi.org/10.1063/1.2087347) |

## Larger studies

These have their own output, described in each:

| Study | Shows |
|---|---|
| [gas_ligand_exchange](gas_ligand_exchange/README.md) | ligand exchange in the gas phase, from networks to structures |
| [half_reaction_network](half_reaction_network/README.md) | an aminosilane on hydroxylated SiO2: states and their structures |
| [ligand_images](ligand_images/README.md) | first images of real complexes, three ways |
| [saddle_search_cost](saddle_search_cost/README.md) | evaluations a saddle takes: searches on the surface itself, on a Gaussian process and on three linear surrogates |
| [tfmc_tma_al2o3_poc.py](tfmc_tma_al2o3_poc.py) | Al(CH3)3 on hydroxylated alumina: steps found by a force-biased walk and by molecular dynamics for the same evaluations; needs `sevennet` |
| [tma_al2o3_handoff.py](tma_al2o3_handoff.py) | Al(CH3)3 and water on alumina, computed and written as a hand-off file; needs `sevennet` |

Results of the two scripts, computed with SevenNet (7net-omni) and earlier versions of the
library:

| `tma_al2o3_handoff.py`, 2026-12-28 | Forward, eV | Reverse, eV | Imaginary modes | Converged |
|---|---|---|---|---|
| Al(CH3)3 on OH, methane leaves | 0.460 | 1.726 | 1 | yes |
| H2O on Al-CH3, methane leaves | 0.739 | 1.498 | 1 | yes |
| the two adducts form | - | - | - | no: no barrier was found |

These differ from the barriers of `lit_05`, whose models of the surface and settings of the
potential are not the same.

| `tfmc_tma_al2o3_poc.py`, 2026-12-29 | Walks in which bonds changed, from the physisorbed molecule | From the adduct |
|---|---|---|
| Langevin dynamics | 4 of 6 | 3 of 4 |
| force-biased, exponential | 1 of 6 | 0 of 4 |
| force-biased, tent | 2 of 6 | 0 of 4 |

At equal numbers of evaluations (24000 and 16000 for each method) the force-biased walk lost to
molecular dynamics, and none of the ten pairs of minima tried gave a verified saddle.

## Results

The README of each example shows one figure and its main numbers. `results/` beside it holds
the summary of the full run with all figures and checks. To renew one:

    python examples/01_slab_sites_and_coordination/run.py --out runs/sites
    python examples/_common/publish.py runs/sites

`publish.py` refuses a quick run and one of which a check failed. The computed barriers of
`lit_04` and `lit_05` are read from `computed.json`, and the column `trusted` says which of
them passed every check. `study_figures.py` draws the figures of `ligand_images` and
`saddle_search_cost`.

## Run

    pip install ".[plot]"
    python examples/01_slab_sites_and_coordination/run.py --quick --out runs/sites

`--quick` takes 2 to 5 s on an idle machine, `--out` defaults to `output/` beside `run.py`.
The exit code is 0 when every check passed, 1 otherwise.

## What each of the fifteen writes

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
