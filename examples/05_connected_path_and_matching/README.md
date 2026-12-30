# Connected paths and structure matching

An atom on a surface of five wells, where the straight way between two of them
is not the easy one; and an adsorbate moved by operations that change nothing,
and by some that do.

<!-- results: fig1_landscape_and_chain; The two chains -->
## Result

![Left: the five wells (dark is deep), the minima (numbered) and saddles found, joined as each saddle descends. Right: energies along the first chain found and along the one with the lowest highest saddle.](results/figures/fig1_landscape_and_chain.png)

*Left: the five wells (dark is deep), the minima (numbered) and saddles found, joined as each saddle descends. Right: energies along the first chain found and along the one with the lowest highest saddle.*

**The two chains**

| search | bands | minima | saddles | steps | barrier_eV | force_calls |
|---|---|---|---|---|---|---|
| first chain | 1 | 3 | 2 | 2 | 0.907 | 1106 |
| lower_routes=True | 8 | 5 | 5 | 3 | 0.631 | 5945 |

Flooding a grid of the surface gives -0.5605 eV for the lowest pass; the highest saddle of the chain is at -0.5606 eV.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

The surface is
$$V(x, y) = \tfrac{k}{2}(x^2 + y^2) - \sum_{i=1}^{5} D_i
\exp\left[-\frac{(x-x_i)^2}{2 s_i^2} - \frac{(y-y_i)^2}{2 t_i^2}\right].$$

1. **Band.** One runs from end to end. Every maximum on it is refined to a saddle.
2. **Descend.** Going down from each saddle to both sides gives the two minima it
   joins. Minima and saddles go into a graph, `ConnectionDatabase`.
3. **Join.** While the ends are in different parts of the graph, a band runs
   between the nearest two minima that no saddle joins yet.
4. **Lowest chain.** Of all ways through the graph the one taken is
   $$\min_\mathrm{ways}\ \max_{\mathrm{saddles\ on\ it}} V .$$
5. **Lower routes.** With `lower_routes=True` the search goes on: it asks which
   pair, if joined, could go around the highest saddle, tries it, and stops when
   there is none left.
6. **An independent value.** A grid of the surface is flooded from one end: the
   level at which the other gets wet is the lowest pass, with no band and no
   saddle search. It must equal the highest saddle of the chain to 2 meV.

`match_structures` looks for a rotation $R$, a translation $t$ and a pairing $\pi$
of like atoms with the least
$$\mathrm{rmsd}^2 = \frac{1}{N} \sum_i \left| x_i - R\,y_{\pi(i)} - t \right|^2$$
up to lattice vectors. Two structures are one when the rmsd is at most 0.1 A, no
atom is farther than 0.3 A, and the bonds agree. The second limit matters: in a
large slab an adsorbate can change its site and leave the rmsd small.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1-5 | `srxnkit.atoms.connected_path` | `srxnkit.atoms.ConnectedPathSettings`, `srxnkit.paths.NEBSettings` |
| 2 | `.ConnectionDatabase` | |
| ends | `srxnkit.atoms.relax_to_minimum` | keywords |
| matching | `srxnkit.atoms.match_structures` | `rmsd_tol_A`, `max_tol_A`, `mirror` |

## Run

    python examples/05_connected_path_and_matching/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/05_connected_path_and_matching/output`),
`--quick` uses fewer images. It takes about 5 s, or 4 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/minimum_*`, `saddle_*` (with the minima it `joins`),
  `lowest_chain`: minimum, saddle, minimum and so on; `pair_*`: the two
  structures of each comparison.
* `fig1_landscape_and_chain`: the wells, all that was found, and the energies
  along the first chain and the lowest.
* `fig2_structure_matching`: the two distances of each pair and the verdict; the
  reasons are in the table of `summary.md`.

A mirror image of a chiral molecule is another molecule, so it matches only with
`mirror=True`.
