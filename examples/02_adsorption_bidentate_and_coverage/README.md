# Adsorption on one site, on two, and coverage

How many ways there are to put molecules on Cu(111) and Cu(100), how few of
them differ, and which of those are still different after relaxation (EMT).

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
5. **Relax and merge.** Every candidate is relaxed. A result is laid on each
   earlier one by the best motion of the slab with the best pairing of like
   atoms; it is the same minimum when the bonds agree, the root-mean-square
   displacement is at most 0.1 A and no atom is farther than 0.3 A.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.surfaces.adsorption_candidates` | keywords |
| 2 | `srxnkit.surfaces.bidentate_candidates` | `distance_tol_A`, `tilts_deg` |
| 3 | `srxnkit.surfaces.coverage_candidates` | `min_distance_A`, `crowded`, `limit` |
| 5 | `srxnkit.surfaces.relax_candidates` | `srxnkit.saddles.FollowingSettings` |
| 5 | `srxnkit.atoms.relax_to_minimum` | `srxnkit.saddles.FollowingSettings` |
| 5 | `srxnkit.atoms.match_structures` | `rmsd_tol_A`, `max_tol_A`, `mirror` |

`relax_candidates` takes the candidates of one molecule. The coverages are
relaxed here with `relax_to_minimum` and merged with `match_structures`.

## Run

    python examples/02_adsorption_bidentate_and_coverage/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/02_adsorption_bidentate_and_coverage/output`),
`--quick` relaxes fewer starts. It takes about 12 s, or 5 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/bidentate_*`, `coverage_*`: starts, with `multiplicity` and
  `sites`; `minimum_*`: the distinct minima, with energy and forces.
* `fig1_symmetry_reduction`: all arrangements against the distinct ones. `4×54`
  is four candidates that stand for 54 arrangements each.
* `fig2_relaxed_spectrum`: the distinct minima and how many starts ended in each.

## Limits

EMT is not made for these molecules: it splits CO on Cu(100) and takes H off
ethylene. The structures show the algorithm, not the chemistry.
