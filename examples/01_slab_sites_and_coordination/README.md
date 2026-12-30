# Slabs, adsorption sites, coordination numbers and polarity

Cu(111), (100), (110) and stepped (211), MgO(100) and (111), TiO2(110). Only
geometry and symmetry: no energy is computed.

<!-- results: fig1_sites_and_gcn; Copper facets -->
## Result

![Outer atoms of Cu(111) and Cu(211) from above, by generalized coordination number, and the sites of one cell. The numbers are those of the site table.](results/figures/fig1_sites_and_gcn.png)

*Outer atoms of Cu(111) and Cu(211) from above, by generalized coordination number, and the sites of one cell. The numbers are those of the site table.*

**Copper facets**

| facet | atoms | top | bridge | hollow | orbits | CN | GCN | exact |
|---|---|---|---|---|---|---|---|---|
| Cu(111) | 5 | 1 | 3 | 2 | 4 | 9 | 7.500 | 7.500 |
| Cu(100) | 6 | 1 | 2 | 1 | 3 | 8 | 6.667 | 6.667 |
| Cu(110) | 8 | 1 | 2 | 1 | 4 | 7 | 5.833 | 5.833 |
| Cu(211) | 12 | 3 | 8 | 5 | 14 | 7 | 5.500 | 5.500 |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Cut.** `generate_slabs` takes the smallest integer vectors in the plane
   $(hkl)$ and stacks whole repeats until the slab is thick enough. Each
   distinct place to cut is a termination.
2. **Tile.** The outer atoms are joined into a Delaunay tiling of the plane:
   its corners are top sites, its edges bridges, its faces hollows (a square is
   one hollow, not two). One cell of a periodic plane is a torus, so
   $$V - E + F = n_\mathrm{top} - n_\mathrm{bridge} + n_\mathrm{hollow} = 0 .$$
   A site lost or counted twice breaks it.
3. **Reduce.** Sites that an operation of the slab's own layer group carries
   into one another are one orbit; its size is the multiplicity.
4. **Count neighbors.** With $CN(j)$ the nearest neighbors of atom $j$,
   $$GCN(i) = \frac{1}{CN_\mathrm{max}} \sum_{j \in \mathrm{nn}(i)} CN(j),$$
   $CN_\mathrm{max} = 12$ in fcc; for a bridge or hollow the sum is over the
   neighbors of all its atoms, over their number for such a group in the bulk.
   The outermost atoms must give exactly 90/12 = 7.50 on (111), 80/12 = 6.67 on
   (100), 70/12 = 5.83 on (110) and 66/12 = 5.50 on the step of (211).
5. **Polarity.** With charges $q_i$ the repeat has a dipole $\sum_i q_i z_i$.
   Tasker's type 1: every plane is neutral; 2: planes are charged, but a repeat
   without a dipole exists; 3: the dipole grows with the thickness.
6. **Missing bonds.** `find_dangling_bonds` compares the bonds of each outer
   atom with those it has in the crystal (Ti 6, O 3) and gives the direction of
   each one lost.

## Functions

| Step | Function | Result |
|---|---|---|
| 1, 5 | `srxnkit.surfaces.generate_slabs` | `SlabTermination`: `atoms`, `tasker_type`, `dipole_eA`, `guards` |
| 2, 3 | `srxnkit.surfaces.find_adsorption_sites` | `Site`: `kind`, `label`, `orbit`, `multiplicity` |
| 4 | `srxnkit.surfaces.coordination_numbers` | `cn`, `gcn`, `of_site` |
| 6 | `srxnkit.surfaces.find_dangling_bonds` | position, direction and element of each |

These take keywords; there is no settings record. What matters here:
`min_thickness_A`, `vacuum_A`, `oxidation_states`, `valences`, `depth_A`.

## Run

    python examples/01_slab_sites_and_coordination/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/01_slab_sites_and_coordination/output`),
`--quick` uses fewer thicknesses. It takes about 3 s either way. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/`: the slabs; `coordination_number` and
  `generalized_coordination_number` are arrays of the atoms of Cu(111) and (211).
* `fig1_sites_and_gcn`: the distinct sites of Cu(111) and Cu(211) from above,
  with the generalized coordination number of each.
* `fig2_gcn_and_polarity`: the numbers against the exact ones, and the dipole of
  each oxide slab against its thickness.
* `fig3_dangling_bonds`: the two missing bonds of TiO2(110).

`MgO(111)` gets the verdict `slab.polarity` **WARN**. That is the right answer:
the slab is cut as asked, and said to be polar.
