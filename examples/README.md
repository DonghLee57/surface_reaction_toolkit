# Examples

The first seven show one part of the library each, on small systems with EMT, an
analytic potential, or no energy at all, and check their own results. They
write the same set of files.

| Example | Shows | Main functions |
|---|---|---|
| [01_slab_sites_and_coordination](01_slab_sites_and_coordination/README.md) | slabs, sites, coordination numbers, polarity, dangling bonds | `generate_slabs`, `find_adsorption_sites`, `coordination_numbers`, `find_dangling_bonds` |
| [02_adsorption_bidentate_and_coverage](02_adsorption_bidentate_and_coverage/README.md) | distinct ways to adsorb, on one site, on two, at a coverage | `adsorption_candidates`, `bidentate_candidates`, `coverage_candidates`, `relax_candidates` |
| [03_graph_bands_saddles_and_evidence](03_graph_bands_saddles_and_evidence/README.md) | barriers, what proves a saddle, first images from the bond graph | `minimum_energy_path`, `find_saddle`, `match_endpoint`, `ligand_images` |
| [04_role_guided_reaction_network](04_role_guided_reaction_network/README.md) | a reaction network beside an inhibitor that has to stay whole | `StructureRoles`, `enumerate_network`, `half_reaction_network`, `network_structures` |
| [05_connected_path_and_matching](05_connected_path_and_matching/README.md) | the lowest way through several minima; when two structures are one | `connected_path`, `match_structures` |
| [06_acceleration_and_parallelism](06_acceleration_and_parallelism/README.md) | compiled loops, threads, processes, and when none are started | `accelerated`, `set_threads`, `n_workers`, `effective_workers` |
| [07_intraligand_decomposition](07_intraligand_decomposition/README.md) | how precursors on a surface fall apart, and barriers by two potentials | `decomposition_network`, `step_ends`, `load_umlip`, `refine_barrier_with_calculator` |

Coverages at a pressure and deposition cycles are not here: they belong to `msdep`
([docs/MSDEP_HANDOFF.md](../docs/MSDEP_HANDOFF.md)).

Three larger studies have their own output, described in each:

| Study | Shows |
|---|---|
| [gas_ligand_exchange](gas_ligand_exchange/README.md) | ligand exchange in the gas phase, from networks to structures |
| [half_reaction_network](half_reaction_network/README.md) | an aminosilane on hydroxylated SiO2: states and their structures |
| [ligand_images](ligand_images/README.md) | first images of real complexes, three ways |

## Run

    pip install ".[plot]"
    python examples/01_slab_sites_and_coordination/run.py --quick --out runs/sites

`--quick` takes 2 to 5 s, `--out` defaults to `output/` beside `run.py`.
The exit code is 0 when every check passed, 1 otherwise.

## What each of the seven writes

| File | Holds |
|---|---|
| `summary.md` | what was done, tables, figures, and every check with its result |
| `manifest.json` | version, whether the compiled loops were used, arguments, time, the potentials loaded, `trusted`, all files |
| `data/results.json` | every number, the unit in its key (`barrier_eV`), `verdicts`, `trusted` |
| `data/table.csv` | the main table |
| `structures/*.extxyz` | structures and trajectories, with energies, forces, roles or site labels where there are any |
| `figures/*.png`, `*.svg` | each figure at 300 dpi (150 with `--quick`) and as a vector drawing |

A new run into the same folder removes the files the last one listed in its
manifest, and nothing else. `_common/` holds what the seven share: `bundle.py`
writes these files, `plotting.py` the style of the figures.
