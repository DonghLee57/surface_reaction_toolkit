# What of msdep belongs in srxnkit

An audit of `msdep` (at its commit `53a6561`, 2026-12-27) against the boundary in
[MSDEP_HANDOFF.md](MSDEP_HANDOFF.md): what is geometry of any structure moves here, what
needs a temperature, a pressure or a time stays there, and what is in both is named once.

`msdep` itself was not changed.  What to import instead is written out
[below](#instead-of-what-is-there-now), with the reasons to wait.

## Move to `srxnkit`

| In `msdep` | Here | Why it is general |
|---|---|---|
| `atomistic/precursor.py`: `_projected_area_2d` | `numerics.union_of_disks` | the area disks cover together.  Exact here, along the arcs of the outline; it was counted on a grid of 0.15 Å |
| `atomistic/precursor.py`: `_fibonacci_hemisphere_directions` | `numerics.hemisphere_directions` | even directions over a half sphere, for shadows and for the open angle of a site |
| `atomistic/precursor.py`: `compute_ccs_and_footprint` | `surfaces.mean_projected_area`, `surfaces.adsorption_footprint` | the shadow of any molecule, over all directions or on the surface it stands on |
| `atomistic/substrate.py`: `compute_2d_site_statistics` | `surfaces.site_spacing` | spacing and pair correlation of points that repeat in a plane |
| `offlattice/deposition.py`: `_topmost` | `surfaces.exposed_atoms` | which atoms nothing hides from above, in any cell |

New here, with nothing like it in `msdep`: `surfaces.pairwise_exclusion_radius`,
`surfaces.buried_volume` and `surfaces.approach_solid_angle`.

## Keep in `msdep`

| In `msdep` | Why it stays |
|---|---|
| `atomistic/thermochem.py`, `compute_knudsen_number` and the vapor pressures of `atomistic/precursor.py` | temperature, pressure, rate constants |
| the records `PrecursorProperties`, `SubstrateProperties` and what fills them | the inputs of its process models |
| `compute_monolayer_site_density_nm2`, `compute_monolayer_oxygen_density_nm2`, `extract_bulk_volume_and_density` | bookkeeping per formula unit of a film; needs no geometry |
| the weights of surfaces and terminations in `atomistic/substrate.py` | Boltzmann factors |
| `rsa/table.py` | tables of random sequential adsorption: how a layer fills with time.  The radius it takes is `effective_radius_A` of `surfaces.pairwise_exclusion_radius` |
| `offlattice/`: `moves.py`, `gcmc.py`, `kmc.py`, the rest of `deposition.py` | Monte Carlo and cycles |
| `solvers/`, `design/`, `db/`, `workflow/`, `atomistic/calculators.py` | process simulation and its data |
| the tiers and byproducts of `reactions/pruner.py`, the ligand classes of `reactions/graph.py` | named for one kind of process |

## Already in `srxnkit`

| In `msdep` | Here |
|---|---|
| `atomistic/saddle.py`: `hessian`, `rigid_basis`, `wavenumbers` | `atoms.modes_from_calculator`, `validation.modes.modes_from_hessian` |
| `atomistic/saddle.py`: `refine_saddle`, `relax_downhill` | `atoms.find_saddle`, `saddles.eigenvector_following`, `saddles.descend_from_saddle` |
| `atomistic/saddle.py`: `gate` | the verdicts of `validation.transition_checks` |
| `reactions/graph.py`: `build_adjacency_graph`, `connected_components` | `graphs.bonds.molecule_bonds`, `graphs.bonds.connected_pieces` |
| `reactions/graph.py`: `weisfeiler_lehman_node_hashes`, `canonical_graph_hash` | `graphs.identity.refined_colors`, `graphs.identity.graph_name` |
| `reactions/graph.py`: `compute_distance_matrix_A`, `select_active_subgraph_indices` | `numerics.minimum_image`, `numerics.neighbors_within`, `graphs.bonds.reached_atoms` |
| `reactions/graph.py`: which atoms are one ligand, and how many of them bind | `graphs.bonds.ligands_around`, `graphs.bonds.haptic_donors`, `surfaces.find_ligands` |
| `reactions/enumerator.py`: `enumerate_ers_events` | `reactions.bond_changes.enumerate_bond_edits`, `networks.enumerate_network` |
| `atomistic/substrate.py`: `detect_top_reactive_sites` | `surfaces.find_groups`, `surfaces.find_dangling_bonds`, `surfaces.slab_sites` |

These do the same work by other rules (cutoffs of bonds, names of graphs, steps of a
search), so results saved with the ones do not compare with the others letter by letter.

## Instead of what is there now

The functions below take the place of those of `msdep` as they are called there.  The radii
stay those of `msdep` (`ase.data.vdw_radii`, 1.70 Å where there is none), because numbers
were fitted with them.

```python
import numpy as np
from srxnkit.numerics import hemisphere_directions, rotation_onto, union_of_disks
from srxnkit.surfaces import exposed_atoms, site_spacing

def projected_area_2d(coords_2d, radii):               # _projected_area_2d
    return union_of_disks(coords_2d, radii).area

def ccs_and_footprint(atoms, radii, n_directions=32):  # compute_ccs_and_footprint
    x = atoms.get_positions() - atoms.get_positions().mean(axis=0)
    ccs = np.mean([projected_area_2d((x @ rotation_onto(u, [0, 0, 1.0]).T)[:, :2], radii)
                   for u in hemisphere_directions(n_directions)])
    widest = np.linalg.svd(x)[2][:2]                   # the plane it lies flattest on
    footprint = projected_area_2d(x @ widest.T, radii)
    return ccs, 2 * np.sqrt(ccs / np.pi), footprint, np.sqrt(footprint / np.pi)

def site_statistics(site_xy, cell_xy, r_max_A=10.0, n_bins=50):    # compute_2d_site_statistics
    cell = np.eye(3)
    cell[:2, :2] = cell_xy
    s = site_spacing(np.c_[site_xy, np.zeros(len(site_xy))], cell, r_max_A=r_max_A,
                     n_bins=n_bins)
    return (np.mean(s.nearest_A), np.min(s.nearest_A), np.std(s.nearest_A),
            list(s.distances_A), list(s.pair_correlation))

def topmost(atoms, counts, floor_A):                   # _topmost
    z = atoms.get_positions()[:, 2]
    return z[exposed_atoms(atoms, np.flatnonzero(counts & (z >= floor_A)), above_A=0.5)]
```

Compared with the functions of `msdep`:

| | Difference |
|---|---|
| projected area, five molecules from H<sub>2</sub>O to Me<sub>3</sub>Si-N(iPr)<sub>2</sub> | the grid of 0.15 Å gives 0.1 to 0.3 % less; with one of 0.02 Å within 0.12 % of the exact area |
| mean projected area, the same molecules | 0.1 to 0.7 % less with the grid |
| nearest neighbors of 30 random sites, square and skewed cells | none |
| pair correlation | none in a cell of 40 Å.  In one of 8 Å `msdep` counts only the nearest image of each site, and finds 0 beyond 5.7 Å, half the diagonal, where it is about 1 |
| topmost atoms of 200 random slabs | none |

One site alone in its cell has its own image as nearest neighbor here; `msdep` gives `None`.

Why `msdep` does not import them yet:

- srxnkit is an optional extra there, pinned to commit `deb57c8`, which has none of this
  (on the branch `archive/history-before-2026-12-30`).
  The pin moves once this is on `main`.
- `msdep.atomistic` runs without srxnkit now.  With these imports it would need it.
- Areas change by up to 0.7 %, and so do results fitted to them.  Run its validation
  examples again.
