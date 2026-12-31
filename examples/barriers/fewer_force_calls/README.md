# Barriers in fewer force calls

The same three hops on Cu(111), searched in three ways that give the same barrier. With a DFT
code the force calls are the cost. EMT, so the barriers themselves are rough.

<!-- results: fig1_force_calls; Three ways -->
## Result

![Left: all force calls of a search, from the band to the check of both ends. Right: the barrier each way gives; the marks lie on each other.](results/figures/fig1_force_calls.png)

*Left: all force calls of a search, from the band to the check of both ends. Right: the barrier each way gives; the marks lie on each other.*

**Three ways**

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

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **Band.** `minimum_energy_path` relaxes a band of five images; this is the same in all ways.
2. **To the saddle.** `refine="dimer"`, the default, turns a pair of images onto the lowest mode.
   `refine="surrogate"` teaches a Gaussian process the forces of the band and searches on it, so
   that the calculator is asked only where the model led.
3. **Down again.** A barrier counts once the ways down from the saddle reach both ends.
   `descent_settings=QUICK_DESCENT` goes down with L-BFGS and tests the end by its lowest curvature
   alone instead of a whole Hessian.
4. **Same checks.** All ways have to show one imaginary mode and both ends (`trusted`), and the
   example fails when their barriers differ by 1 meV.

## What to look out for

- On systems this small the band is most of the cost, so the search for the saddle saves little.
  The larger comparison is in
  [studies/saddle_search_cost](../../studies/saddle_search_cost/README.md).
- `QUICK_DESCENT` is not the default: of 18 cases one, two molecules held loosely, came down to
  other minima with the same bonds (C41 in `docs/CASE_LOG.md`).
- The networks take `refine="surrogate"`, but not `descent_settings` yet.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1-4 | `srxnkit.atoms.minimum_energy_path` | `srxnkit.paths.NEBSettings`, `refine`, `descent_settings` |
| 3 | `srxnkit.atoms.QUICK_DESCENT` | |

## Run

```
python examples/barriers/fewer_force_calls/run.py [--out DIR] [--quick]
```

`--quick` searches one hop.
