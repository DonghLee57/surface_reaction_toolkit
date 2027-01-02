# Transitions that are found, computed and learned

All checks passed: **yes**.

## Rounds

| round | computed | trusted | known | force_calls | held_out_mae_eV | within_2sd |
|---|---|---|---|---|---|---|
| 0 | 31 | 26 | 26 | 9208 | 0.059 | 0.957 |
| 1 | 31 | 17 | 43 | 17878 | 0.064 | 0.913 |
| 2 | 31 | 30 | 73 | 25538 | 0.047 | 0.870 |
| 3 | 31 | 31 | 104 | 32340 | 0.032 | 0.913 |

## Force calls

| steps | band | middle | model |
|---|---|---|---|
| 23 with a saddle, median | 353.000 | 234.000 | 233.000 |
| 23 with a saddle, sum | 7989 | 5710 | 5199 |
| all 31, sum | 9237 | 7317 | 6956 |

## Groups left out

| left_out | by | n | mae | rmse | r2 | spearman | within_1sd | within_2sd |
|---|---|---|---|---|---|---|---|---|
| surface | model | 104 | 0.062 | 0.088 | 0.915 | 0.813 | 0.750 | 0.913 |
| surface | line | 104 | 0.263 | 0.342 | -0.265 | -0.379 | - | - |
| surface | mean | 104 | 0.263 | 0.336 | -0.226 | -0.621 | - | - |
| adsorbate | model | 104 | 0.036 | 0.051 | 0.971 | 0.895 | 0.769 | 0.923 |
| adsorbate | line | 104 | 0.236 | 0.314 | -0.067 | -0.235 | - | - |
| adsorbate | mean | 104 | 0.240 | 0.310 | -0.040 | -0.479 | - | - |

## Held-out searches

| step | band | middle | model | band_trusted | middle_first_try | model_first_try | same_barrier |
|---|---|---|---|---|---|---|---|
| Pt Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Ag Cu(211) hop | 444 | 264 | 293 | yes | yes | yes | yes |
| C Cu(100) hop | 399 | 265 | 319 | yes | yes | yes | yes |
| C Cu(211) hop | 369 | 224 | 236 | yes | yes | yes | yes |
| Pt Cu(211) hop | 508 | 566 | 249 | yes | no | yes | yes |
| C Cu(211) hop | 326 | 212 | 217 | yes | yes | yes | yes |
| O Cu(211) hop | 384 | 627 | 629 | no | no | no | no |
| Ag Pd(111) hop | 248 | 160 | 166 | yes | yes | yes | yes |
| N Cu(211) hop | 430 | 523 | 245 | yes | no | yes | yes |
| C Cu(211) hop | 300 | 218 | 208 | yes | yes | yes | yes |
| Au Pd(111) hop | 277 | 164 | 168 | yes | yes | yes | yes |
| Ag Cu(100) hop | 353 | 244 | 242 | yes | yes | yes | yes |
| Pd Cu(100) exchange | 444 | 261 | 262 | yes | yes | yes | yes |
| Ni Pd(111) hop | 258 | 167 | 168 | yes | yes | yes | yes |
| Au Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Pt Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(100) hop | 383 | 278 | 276 | yes | yes | yes | yes |
| Ag Cu(211) hop | 370 | 234 | 233 | yes | yes | yes | yes |
| Pd Cu(111) hop | 262 | 167 | 167 | yes | yes | yes | yes |
| Au Cu(211) hop | 358 | 235 | 217 | yes | yes | yes | yes |
| O Pt(111) hop | 234 | 176 | 179 | yes | yes | yes | yes |
| C Ni(111) hop | 237 | 182 | 180 | yes | yes | yes | yes |
| Au Cu(211) hop | 435 | 478 | 477 | no | no | no | no |
| Ni Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| O Cu(211) hop | 419 | 260 | 252 | yes | yes | yes | yes |
| Ni Cu(100) hop | 349 | 245 | 247 | yes | yes | yes | yes |
| Pt Cu(211) hop | 429 | 502 | 651 | no | no | no | no |
| Ag Cu(211) hop | 0 | 0 | 0 | no | no | no | no |
| Au Pt(111) hop | 240 | 171 | 174 | yes | yes | yes | yes |
| O Cu(211) hop | 308 | 215 | 210 | yes | yes | yes | yes |
| Cu Cu(211) hop | 473 | 279 | 291 | yes | yes | yes | yes |

## Kept and not

In the catalog: {'adsorption': 83, 'desorption': 83, 'diffusion': 123, 'decomp': 3}. Failed searches: {'barrierless': 12, 'same_minimum': 7, 'disconnected_descent': 1}. Trusted but left out: 1 {'small_reverse_barrier': 1}.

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
