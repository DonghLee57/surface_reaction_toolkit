# Barriers in fewer force calls

All checks passed: **yes**.

## Three ways

| hop | way | barrier_eV | force_calls | trusted |
|---|---|---|---|---|
| N, Cu(111) | dimer | 0.035 | 313 | yes |
| N, Cu(111) | surrogate | 0.035 | 282 | yes |
| N, Cu(111) | surrogate, quick descent | 0.035 | 182 | yes |
| O, Cu(111) | dimer | 0.029 | 312 | yes |
| O, Cu(111) | surrogate | 0.029 | 300 | yes |
| O, Cu(111) | surrogate, quick descent | 0.029 | 174 | yes |
| Cu, Cu(111) | dimer | 0.056 | 284 | yes |
| Cu, Cu(111) | surrogate | 0.056 | 261 | yes |
| Cu, Cu(111) | surrogate, quick descent | 0.056 | 190 | yes |

## Figures

![Left: all force calls of a search, from the band to the check of both ends. Right: the barrier each way gives; the marks lie on each other.](figures/fig1_force_calls.png)

*Left: all force calls of a search, from the band to the check of both ends. Right: the barrier each way gives; the marks lie on each other.*

![The saddles from above: Cu tan, N blue, O red.](figures/fig2_saddles.png)

*The saddles from above: Cu tan, N blue, O red.*

## Checks

| check | result | what |
|---|---|---|
| barrier.same N, Cu(111) | PASS | N, Cu(111): the three ways give one barrier |
| barrier.same O, Cu(111) | PASS | O, Cu(111): the three ways give one barrier |
| barrier.same Cu, Cu(111) | PASS | Cu, Cu(111): the three ways give one barrier |
| path.trusted | PASS | every saddle has one imaginary mode and leads down to both ends |
| calls.fewer N, Cu(111) | PASS | N, Cu(111): the third way takes fewer calls than the first |
| calls.fewer O, Cu(111) | PASS | O, Cu(111): the third way takes fewer calls than the first |
| calls.fewer Cu, Cu(111) | PASS | Cu, Cu(111): the third way takes fewer calls than the first |
