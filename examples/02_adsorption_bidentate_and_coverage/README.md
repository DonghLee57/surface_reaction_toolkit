# Adsorption on one site, on two, and coverage

How many ways there are to put molecules on Cu(111) and Cu(100), how few of
them differ, and which of those are still different after relaxation.

<!-- results: fig2_relaxed_spectrum; Arrangements -->
## Result

![The distinct minima from above and from the side (Cu tan, O red, C dark gray, H white), and their energies, each group from its own lowest. Starts that ended in the same structure are counted on one level.](results/figures/fig2_relaxed_spectrum.png)

*The distinct minima from above and from the side (Cu tan, O red, C dark gray, H white), and their energies, each group from its own lowest. Starts that ended in the same structure are counted on one level.*

**Arrangements**

| case | kind | arrangements | too_near | distinct | multiplicities |
|---|---|---|---|---|---|
| CO, Cu(111) 3x3 | one site | 594 | 0 | 18 | 9 54 27 27 27 54 54 27 54 27 9 54 27 27 9 27 54 27 |
| HCOO, Cu(111) 3x3 | two sites | 378 | 0 | 10 | 54 54 27 27 54 27 54 27 27 27 |
| C2H4, Cu(100) 3x3 | two sites | 72 | 0 | 2 | 36 36 |
| 2 O, Cu(100) 2x2 | coverage | 120 | 64 | 9 | 2 4 2 16 16 4 4 4 4 |
| O + H, Cu(100) 2x2 | coverage | 240 | 112 | 12 | 8 4 4 16 16 16 16 8 8 8 8 16 |
| CO + O, Cu(111) 2x2 | coverage | 552 | 480 | 10 | 4 4 4 4 4 4 12 12 12 12 |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **One site.** On one site of each orbit the molecule is tilted and turned
   toward the neighboring sites. Orientations that the operations keeping the
   site carry into one another are one candidate.
2. **Two sites.** Two donor atoms fit two sites when the places they would take,
   a bond length above the surface, are as far apart as the donors are:
   $|d_\mathrm{sites} - d_\mathrm{donors}| \le 0.4$ A. Pairs of sites are reduced
   by the operations of the whole slab.
3. **Coverage.** Every choice of sites for $n$ adsorbates is listed, those with
   two nearer than a contact are left out, and the rest are reduced by the slab's
   operations $G$, a permutation of the sites each.
4. **Invariant.** Each candidate stands for as many arrangements as its orbit
   holds, $m = |G| / |G_\mathrm{candidate}|$, so
   $$\sum_\mathrm{candidates} m + n_\mathrm{too\ near} = n_\mathrm{all}.$$
   This is checked for every case.
5. **Relax and merge.** `relax_candidates` takes the candidates of each kind. It
   relaxes every one, pushes it off a saddle if it stops on one, and checks that
   no vibration of what is adsorbed is imaginary. Two results are one minimum when
   the same pieces are on the same sites, as far apart, within 10 meV, and no atom
   is more than 0.5 A from its partner once one is laid on the other.
6. **Whole.** What was put on the slab has to be there afterwards: the example
   fails when an adsorbate is in other pieces than it began in.

## Potentials

O is relaxed with EMT, which holds it in the hollows of Cu(100). EMT does not
know the bonds inside a molecule, so formate and ethylene are relaxed with a
model (`whole_molecule.py`): EMT for the copper, springs that hold the molecule
to its own shape $s$ however it is moved and turned, and a Morse function
$V$ between its atoms and the metal, attractive for the two donors only:
$$E = E_\mathrm{EMT} + \tfrac{k}{2} \sum_i |x_i - (R s_i + t)|^2
  + \sum_{i,\,\mathrm{metal}} V(r).$$

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.surfaces.adsorption_candidates` | keywords |
| 2 | `srxnkit.surfaces.bidentate_candidates` | `distance_tol_A`, `tilts_deg` |
| 3 | `srxnkit.surfaces.coverage_candidates` | `min_distance_A`, `crowded`, `limit` |
| 5 | `srxnkit.surfaces.relax_candidates` | `srxnkit.saddles.FollowingSettings` |
| 5 | `srxnkit.atoms.match_structures` | `rmsd_tol_A`, `max_tol_A`, `mirror` |

## Run

    python examples/02_adsorption_bidentate_and_coverage/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/02_adsorption_bidentate_and_coverage/output`),
`--quick` relaxes fewer starts, and no ethylene. It takes about 14 s, or 4 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/bidentate_*`, `coverage_*`: starts, with `multiplicity` and
  `sites`; `minimum_*`: the distinct minima, with their energy.
* `data/results.json`, `relaxed`: for every start whether it `converged`, is a
  `minimum` and is `whole`, and `molecule_strain_A`, the largest change of a
  distance inside the molecule.
* `fig1_symmetry_reduction`: all arrangements against the distinct ones. `4×54`
  is four candidates that stand for 54 arrangements each.
* `fig2_relaxed_spectrum`: the distinct minima and how many starts ended in each.

## Limits

The model of formate and ethylene is not fitted to anything. It keeps the
molecules whole and pulls the donors into hollows; which site they prefer on real
copper, and how strongly they bind, needs a better potential. Energies are
compared within one adsorbate only.
