# Transitions that are found, computed and learned

Every distinct hop, exchange, opening of a dimer, adsorption and desorption on nine metal surfaces is
listed, computed with EMT and kept. A model learns the barriers and where the saddles are, and
chooses what to compute next. How good is it on steps it has not seen, and does it make the
searches cheaper?

<!-- results: fig2_starts_and_groups; Rounds -->
## Result

![Left: force calls of a search begun with a band, in the middle of the straight way, and where the model puts the saddle. Right: errors on a surface or an adsorbate that the training does not hold.](results/figures/fig2_starts_and_groups.png)

*Left: force calls of a search begun with a band, in the middle of the straight way, and where the model puts the saddle. Right: errors on a surface or an adsorbate that the training does not hold.*

**Rounds**

| round | computed | trusted | known | force_calls | held_out_mae_eV | within_2sd |
|---|---|---|---|---|---|---|
| 0 | 31 | 26 | 26 | 9208 | 0.059 | 0.957 |
| 1 | 31 | 17 | 43 | 17878 | 0.064 | 0.913 |
| 2 | 31 | 30 | 73 | 25538 | 0.047 | 0.870 |
| 3 | 31 | 31 | 104 | 32340 | 0.032 | 0.913 |

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **List.** `diffusion_moves` gives each distinct hop and exchange once, with its number of
   equivalent ways and its two structures.
2. **Without a saddle.** `measure_approach` lifts the adsorbate off. If the energy never rises above the
   far end, there is no barrier beyond the adsorption energy, and no saddle to look for. If it rises, the
   saddle is searched for; no adatom here needs that.
3. **Compute.** `measure_transition` relaxes the ends, finds the saddle, counts its imaginary modes
   and goes down both sides. Failures are kept with their reason.
4. **Learn.** `transition_descriptors` turns the two ends into 16 numbers. `BarrierModel` learns the
   barrier, and two more of them learn how far along and how high the saddle is.
5. **Choose.** `learn_transitions` runs the rounds. Half of the next one is what the model knows
   least, half what it expects to have the lowest barriers: here by the predicted barrier itself,
   by default by its lower confidence bound (`deviations` of `choose_steps`). A fifth of the steps is
   held out from the start.
6. **Compare.** The held-out steps are searched from a band, from the middle of the straight way,
   which needs no model, and from where the model puts the saddle. A search begun at a guess that
   fails goes on with the band, and both are counted.
7. **Hand on.** `write_event_catalog` writes the trusted steps as one checked file.

## What to look out for

- **How much a start from the model saves.** On 23 held-out steps with a saddle the median search took
  233 force calls instead of 353 with a band, the sum 5199 instead of 7989. With the eight steps for which
  no way found a trusted saddle it is 6956 against 9237: there a failed guess is paid for beside the band.
- **Most of that is the search, not the model.** A start in the middle of the straight way, which needs
  no model, has the same median, 234. The model is surer: its first try found all 23 saddles, the
  middle 21, and the two that it missed cost a band each.
- **Earlier results counted too little.** `force_calls` of a search from a guess left out a second
  relaxation of both ends. With it such a search was dearer than a band, not cheaper (C47 in
  `docs/CASE_LOG.md`).
- **More data, less error**, but not in every round: the second, chosen where the model knew least,
  made it slightly worse. Two standard deviations held 91 % of the held-out barriers, not 95 %.
- **Held-out steps are like the others.** With a whole surface left out the error is 0.06 eV, with a
  whole adsorbate 0.04 eV; the mean of the training errs by 0.26 and 0.24 eV. A line in the reaction
  energy alone is no better than the mean here: most hops join sites of nearly one energy.
- The counts leave out the relaxation of the two ends, the same in all three.
- One trusted step is not in the catalog, which lists it under `left_out` as `small_reverse_barrier`:
  a dimer that opens falls shut again over less than 0.03 eV.
- EMT is good for metals and poor for O, N and C on them. The barriers are not for use.
- With EMT, OH and NH fall apart as they are relaxed. `breaks` of `measure_transition` notices when
  the relaxed ends are no longer the step they were named for.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1 | `srxnkit.surfaces.diffusion_moves` | `kinds`, `max_jump_A`, `exchange` |
| 2 | `srxnkit.networks.measure_approach`, `srxnkit.surfaces.approach_profile` | `lift_A` |
| 3 | `srxnkit.networks.measure_transition` | `breaks`, `guess`, `band` |
| 4 | `srxnkit.atoms.transition_descriptors`, `srxnkit.atoms.guessed_saddle`, `srxnkit.surrogate.BarrierModel`, `srxnkit.surrogate.grouped_errors` | |
| 5 | `srxnkit.networks.learn_transitions`, `srxnkit.networks.choose_steps` | `first`, `rounds`, `choose`, `deviations` |
| 7 | `srxnkit.networks.TransitionStore`, `srxnkit.export.write_event_catalog` | |

## Run

```
python examples/studies/transition_learning/run.py [--out DIR] [--quick] [--processes N]
```

`--quick` takes two surfaces and two rounds.
