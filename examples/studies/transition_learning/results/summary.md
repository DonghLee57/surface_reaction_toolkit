# Transitions that are found, computed and learned

All checks passed: **yes**.

## Rounds

| round | computed | trusted | known | held_out_mae_eV | within_2sd |
|---|---|---|---|---|---|
| 0 | 31 | 26 | 26 | 0.059 | 0.957 |
| 1 | 31 | 17 | 43 | 0.064 | 0.913 |
| 2 | 31 | 31 | 74 | 0.047 | 0.870 |
| 3 | 31 | 31 | 105 | 0.032 | 0.913 |

## Force calls

| steps | band | middle | model |
|---|---|---|---|
| 23 with a saddle, median | 357.000 | 359.000 | 288.000 |
| 23 with a saddle, sum | 7981 | 8534 | 6837 |
| all 31, sum | 9219 | 10938 | 8812 |

## Groups left out

| left_out | by | n | mae | rmse | r2 | spearman | within_1sd | within_2sd |
|---|---|---|---|---|---|---|---|---|
| surface | model | 105 | 0.061 | 0.086 | 0.919 | 0.826 | 0.752 | 0.905 |
| surface | line | 105 | 0.260 | 0.339 | -0.256 | -0.369 | - | - |
| surface | mean | 105 | 0.261 | 0.334 | -0.222 | -0.615 | - | - |
| adsorbate | model | 105 | 0.037 | 0.051 | 0.971 | 0.893 | 0.762 | 0.924 |
| adsorbate | line | 105 | 0.234 | 0.312 | -0.063 | -0.196 | - | - |
| adsorbate | mean | 105 | 0.239 | 0.308 | -0.040 | -0.478 | - | - |

## Held-out searches

| step | band | middle | model | band_trusted | middle_first_try | model_first_try | same_barrier |
|---|---|---|---|---|---|---|---|
| Pt Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Ag Cu(211) hop | 445 | 374 | 423 | yes | yes | yes | yes |
| C Cu(100) hop | 400 | 468 | 337 | yes | yes | yes | yes |
| C Cu(211) hop | 368 | 359 | 286 | yes | yes | yes | yes |
| Pt Cu(211) hop | 507 | 705 | 378 | yes | no | yes | yes |
| C Cu(211) hop | 329 | 278 | 261 | yes | yes | yes | yes |
| O Cu(211) hop | 383 | 564 | 753 | no | no | no | no |
| Ag Pd(111) hop | 246 | 196 | 202 | yes | yes | yes | yes |
| N Cu(211) hop | 426 | 1021 | 293 | yes | no | yes | yes |
| C Cu(211) hop | 305 | 258 | 259 | yes | yes | yes | yes |
| Au Pd(111) hop | 275 | 206 | 190 | yes | yes | yes | yes |
| Ag Cu(100) hop | 349 | 441 | 328 | yes | yes | yes | yes |
| Pd Cu(100) exchange | 452 | 478 | 484 | yes | yes | yes | yes |
| Ni Pd(111) hop | 265 | 201 | 201 | yes | yes | yes | yes |
| Au Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Pt Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(100) hop | 382 | 478 | 352 | yes | yes | yes | yes |
| Ag Cu(211) hop | 369 | 359 | 361 | yes | yes | yes | yes |
| Pd Cu(111) hop | 262 | 200 | 203 | yes | yes | yes | yes |
| Au Cu(211) hop | 357 | 359 | 356 | yes | yes | yes | yes |
| O Pt(111) hop | 230 | 186 | 204 | yes | yes | yes | yes |
| C Ni(111) hop | 230 | 200 | 205 | yes | yes | yes | yes |
| Au Cu(211) hop | 430 | 1022 | 612 | no | no | no | no |
| Ni Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(211) hop | 413 | 416 | 288 | yes | yes | yes | yes |
| Ni Cu(100) hop | 357 | 448 | 333 | yes | yes | yes | yes |
| Pt Cu(211) hop | 425 | 818 | 610 | no | no | no | no |
| Ag Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Au Pt(111) hop | 241 | 200 | 197 | yes | yes | yes | yes |
| O Cu(211) hop | 300 | 268 | 270 | yes | yes | yes | yes |
| Cu Cu(211) hop | 473 | 435 | 426 | yes | yes | yes | yes |

## Kept and not

In the catalog: {'adsorption': 83, 'desorption': 83, 'diffusion': 123, 'decomp': 3}. Failed searches: {'barrierless': 10, 'same_minimum': 7, 'disconnected_descent': 2}. Trusted but left out: 2 {'small_reverse_barrier': 2}.

## Figures

![Left: barriers of steps the model has not seen. Right: their error after each round.](figures/fig1_learned_barriers.png)

*Left: barriers of steps the model has not seen. Right: their error after each round.*

![Left: force calls of a search begun with a band, in the middle of the straight way, and where the model puts the saddle. Right: errors on a surface or an adsorbate that the training does not hold.](figures/fig2_starts_and_groups.png)

*Left: force calls of a search begun with a band, in the middle of the straight way, and where the model puts the saddle. Right: errors on a surface or an adsorbate that the training does not hold.*

## Checks

| check | result | what |
|---|---|---|
| catalog.valid | PASS | the catalog passes its validation |
| catalog.size | PASS | trusted transitions in the catalog |
| model.error | PASS | the model errs less than the mean on held-out steps |
| starts.fewer | PASS | a start from the model takes fewer force calls than a band |
