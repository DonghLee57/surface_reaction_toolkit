# Bands, saddles, their evidence, and first images

A copper adatom hops and exchanges on Cu(100) and hops along the step of
Cu(211), with EMT; then the first images of Ti(CH3)4 between two placements,
made three ways.

<!-- results: fig1_mep_and_modes; Barriers and their evidence -->
## Result

![Left: bands of a copper adatom, the refined saddles, and the minima reached by going down from them to both sides. Right: the vibrational modes at each saddle; exactly one is imaginary (red).](results/figures/fig1_mep_and_modes.png)

*Left: bands of a copper adatom, the refined saddles, and the minima reached by going down from them to both sides. Right: the vibrational modes at each saddle; exactly one is imaginary (red).*

**Barriers and their evidence**

| process | barrier_eV | symmetric_structure_eV | imaginary_modes | imaginary_meV | descends_to | force_calls |
|---|---|---|---|---|---|---|
| Cu(100) hop | 0.420 | 0.420 | 1 | 7.283 | initial and final | 87 |
| Cu(100) exchange | 1.022 | 1.022 | 1 | 7.064 | initial and final | 157 |
| Cu(211) step hop | 0.231 | 0.231 | 1 | 2.724 | initial and final | 172 |

A dimer search of the Cu(100) hop without a band: 0.420 eV.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Number the atoms alike.** `match_endpoint` pairs the atoms of the two ends
   so that every bond is kept and the way of the ligands is shortest. A complex
   listed in another order otherwise has its bonds torn on the way.
2. **First images.** *Straight*: $x(s) = x_0 + s\,(x_1 - x_0)$. *IDPP*: ASE's fit
   to interpolated distances, started from the straight line. *Graph*
   (`ligand_images`): the complex and each ligand turn as rigid pieces about the
   bond that holds them, and go around one another.
3. **Band.** Images feel the true force across the path and springs along it;
   the highest climbs against the force along the tangent $\hat\tau$:
   $$F_i = F_i^{\perp} + k\,(|x_{i+1}-x_i| - |x_i - x_{i-1}|)\,\hat\tau_i, \qquad
     F_\mathrm{climb} = F - 2\,(F\cdot\hat\tau)\,\hat\tau .$$
4. **Refine.** A dimer search starts at the maximum of the band's spline.
   When a bond that changes jumps between two images beside the top, a finer band
   first runs between those two (`resolve_band`, up to `max_bands`); none of the
   steps here needs one.
5. **Prove it.** A first-order saddle has
   $$\nabla V = 0, \qquad \lambda_1 < 0 < \lambda_2 \le \dots$$
   for the eigenvalues of the mass-weighted Hessian: one imaginary mode, no more.
   Going down from it to both sides must end in the two minima.
6. **An independent value.** Each saddle here has a mirror plane. A plain
   minimizer keeps the symmetry of its start, so from the symmetric structure it
   ends at the saddle, with no band. The two barriers must agree to 3 meV.

The energy of the first images is that of a potential made from the bonds of
the complex: a Morse well of 4 eV for each bond, springs for the angles, a wall
between other atoms. It says how badly a start tears the molecule; it is not
the energy of titanium tetramethyl.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.atoms.endpoints.match_endpoint`, `srxnkit.paths.match_ligands` | keywords |
| 2 | `srxnkit.paths.ligand_images`, `srxnkit.paths.image_report` | keywords |
| 3-5 | `srxnkit.atoms.minimum_energy_path` | `srxnkit.atoms.MinimumPathSettings`, `srxnkit.paths.NEBSettings` |
| 4, 5 | `srxnkit.atoms.find_saddle` | `srxnkit.atoms.SaddleSearchSettings` |

## Run

    python examples/03_graph_bands_saddles_and_evidence/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/03_graph_bands_saddles_and_evidence/output`),
`--quick` takes only the hop on Cu(100), on two layers, and two of the three cases. It takes about 12 s, or 4 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/`: `*_initial`, `*_saddle`, `*_final` and `mep_band*` of each
  process; `start_<case>_<way>`: the first images, with `energy_eV`.
* `fig1_mep_and_modes`: the bands, the refined saddles (stars) and where the
  descents end (circles); at the right the modes, the imaginary one in red.
* `fig2_band_start_comparison`: the shortest a bond gets, the closest contact and
  the highest energy. 1 is a bond as long as at the ends, and a contact as far
  apart as it should be.
* `data/results.json`: each path with its modes, descents and every verdict.

When two methyls trade places, two atoms fall on one point of the straight
line. IDPP starts from that line and has no finite images: shown as `none`.
