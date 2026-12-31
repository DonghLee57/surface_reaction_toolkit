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
| 23 with a saddle, median | 353.000 | 359.000 | 289.000 |
| 23 with a saddle, sum | 7989 | 8539 | 7558 |
| all 31, sum | 9237 | 10953 | 9527 |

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
| Ag Cu(211) hop | 444 | 374 | 425 | yes | yes | yes | yes |
| C Cu(100) hop | 399 | 468 | 337 | yes | yes | yes | yes |
| C Cu(211) hop | 369 | 359 | 287 | yes | yes | yes | yes |
| Pt Cu(211) hop | 508 | 706 | 375 | yes | no | yes | yes |
| C Cu(211) hop | 326 | 278 | 262 | yes | yes | yes | yes |
| O Cu(211) hop | 384 | 565 | 748 | no | no | no | no |
| Ag Pd(111) hop | 248 | 196 | 202 | yes | yes | yes | yes |
| N Cu(211) hop | 430 | 1025 | 296 | yes | no | yes | yes |
| C Cu(211) hop | 300 | 258 | 259 | yes | yes | yes | yes |
| Au Pd(111) hop | 277 | 206 | 190 | yes | yes | yes | yes |
| Ag Cu(100) hop | 353 | 441 | 328 | yes | yes | yes | yes |
| Pd Cu(100) exchange | 444 | 478 | 1206 | yes | yes | no | yes |
| Ni Pd(111) hop | 258 | 201 | 201 | yes | yes | yes | yes |
| Au Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Pt Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(100) hop | 383 | 478 | 353 | yes | yes | yes | yes |
| Ag Cu(211) hop | 370 | 359 | 361 | yes | yes | yes | yes |
| Pd Cu(111) hop | 262 | 200 | 203 | yes | yes | yes | yes |
| Au Cu(211) hop | 358 | 359 | 353 | yes | yes | yes | yes |
| O Pt(111) hop | 234 | 186 | 204 | yes | yes | yes | yes |
| C Ni(111) hop | 237 | 200 | 205 | yes | yes | yes | yes |
| Au Cu(211) hop | 435 | 1027 | 612 | no | no | no | no |
| Ni Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(211) hop | 419 | 416 | 289 | yes | yes | yes | yes |
| Ni Cu(100) hop | 349 | 448 | 336 | yes | yes | yes | yes |
| Pt Cu(211) hop | 429 | 822 | 609 | no | no | no | no |
| Ag Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Au Pt(111) hop | 240 | 200 | 197 | yes | yes | yes | yes |
| O Cu(211) hop | 308 | 268 | 271 | yes | yes | yes | yes |
| Cu Cu(211) hop | 473 | 435 | 418 | yes | yes | yes | yes |

## Kept and not

In the catalog: {'adsorption': 83, 'desorption': 83, 'diffusion': 116, 'decomp': 3}. Failed searches: {'barrierless': 11, 'same_minimum': 7, 'disconnected_descent': 1}. Trusted but left out: 9 {'681fbfd139b8f5e9_0': ['handoff.connectivity_ok'], '701985ee05b7c805_0': ['handoff.connectivity_ok'], '5b6c9f88279ea8a7_0': ['handoff.reverse_barrier'], '078cdbc1d419842e_0': ['handoff.connectivity_ok'], '5e46055e8cc45a57_0': ['handoff.reverse_barrier'], '3b594dc8c1a1ae41_0': ['handoff.connectivity_ok'], '7a29cbdc34dd43f9_0': ['handoff.connectivity_ok'], 'ccdb9f966f17f0b4_0': ['handoff.connectivity_ok'], '699f9ce9a025fc1b_0': ['handoff.connectivity_ok']}.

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
