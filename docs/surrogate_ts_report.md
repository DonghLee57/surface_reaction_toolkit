# Transition states on a Gaussian process

What `srxnkit.surrogate` computes, what was measured with it, and where it falls short.
Every number here is from `examples/studies/saddle_search_cost/bench_surrogate_ts.py`; section 4 says how to repeat it.

## Summary

- **Fewer evaluations.** Against CI-NEB, both to 0.01 eV/A, the two-stage search needs 9 to 59 times
  fewer (500 in one case, from a single start).  Part of that is the band: it converges every image, the search one point.  Against the
  strongest method already here, a loose band and then eigenvector following, the medians are 2.4 to 21
  times without a prior and 2.8 to 22 with one.
- **The target of 5 times is met for the search against CI-NEB in every case, and missed** against
  band + eigenvector following on Wolfe-Quapp in one step (2.4) and two steps (3.5), with a prior little better (2.8 and 3.7), and on the Pt
  exchange without one (4.8).  **With the order check counted for both, it is missed for every
  metal adatom**: 3.3 to 4.5 times against CI-NEB, 2.1 to 3.6 against the other.  The check is two
  calls for each free coordinate, 60 there, and by then most of the bill.
- **Nothing false was accepted.** In 461 searches on a surrogate, 444 ended at the right saddle; the 17
  others said `converged=False`.  Every one accepted has one negative curvature on the true surface
  and leads down to the energies of the two states beside it.
- **The two-stage search is not without failures**: one of 20 for the adatoms without a prior (Cu
  exchange, start 4).  With a prior, or on inverse distances, none.
- **A band on the surrogate alone is not reliable** where the saddle is narrow: 2 of 5 starts for LEPS in
  space, against 5 of 5 with the second stage.
- **It pays only for a costly potential.** On EMT, 6 ms a call, the search without a prior takes *longer*
  than the usual one: 3.4 s against 0.7 s for the Cu hop.  It breaks even at 23 to 63 ms a call there, at 3 to
  11 ms with a prior.

## 1. Equations

Units: coordinates A, energies eV, forces eV/A, curvatures eV/A^2.

**What is learned.** With a cheap prior surface `E_p` (zero if there is none), a constant `m`
and features `q(x)`,

    E(x) = E_p(x) + m + f(q(x)),    f ~ GP(0, s^2 g(u)),    u = |q - q'|^2 / l^2.

An evaluation gives an energy and `D` gradient components, both entered as differences to the
prior:

    y = [E - E_p,  -(F - F_p)].

Forces are minus gradients.  A test turns that sign and expects the fit to fail.

**Covariances.** With `d = (q - q') / l` and `J = dq/dx`,

    cov(f, f')          = s^2 g
    cov(df/dq_i, f')    = s^2 2 g' d_i / l
    cov(f, df'/dq'_j)   = -s^2 2 g' d_j / l
    cov(df/dq_i, df'/dq'_j) = -s^2 (4 g'' d_i d_j + 2 g' delta_ij) / l^2

and those by `x` follow with `J` on each side.  `g', g'', g'''` are derivatives by `u`:

| Kernel | `g` | `g'` | `g''` | `r g'''`, `r = sqrt(u)` |
|---|---|---|---|---|
| RBF | `exp(-u/2)` | `-g/2` | `g/4` | `-r g/8` |
| Matern-5/2 | `(1 + a r + 5u/3) e^(-a r)`, `a = sqrt 5` | `-(5/6)(1 + a r) e^(-a r)` | `(25/12) e^(-a r)` | `-(25 a/24) e^(-a r)` |

Only `g'''` of the Matern kernel is singular, as `1/r`.  It always comes with three factors
`d`, so `r g'''` is returned and multiplied by `d_i d_j (d_k/r)`; nothing is divided by a small
`r` and no large terms cancel.

**Posterior.** `C = K + noise`, `C = L L^T`, `1` the vector that is one at energies:

    m      = 1^T C^-1 y / 1^T C^-1 1
    alpha  = C^-1 (y - m 1)
    E(x)   = E_p(x) + m + k(x)^T alpha
    var    = k(x, x) - k^T C^-1 k + (1 - 1^T C^-1 k)^2 / (1^T C^-1 1)

The last term is the price of not knowing `m`.  The uncertainty of a force is the trace of the
3 x 3 block of its atom, its square root the number the settings are compared with.

**Hessian.**

    H = H_p + J^T (d2f/dq2) J + sum_k (df/dq_k) d2q_k/dx2

The last sum is zero only for Cartesian features.  Without it the Hessian on inverse distances
is wrong wherever the force is not zero.

**Hyperparameters.** `l` and `s` minimize
`1/2 r^T C^-1 r + sum log L_ii` plus log-normal priors (medians 1 A and 1 eV; standard deviations
of the logarithm 0.5 and 1), by L-BFGS-B with the analytic gradient.  With two or three
structures the likelihood alone runs to an edge.

**Inverse distances.** `q = f(r)/r`, `f` a quintic step to zero over the last 40 % of the
cutoff.  The pairs, periodic images included, are listed once from the first path, so no pair
changes image and no feature has a kink.  Pairs of a free and a held atom count.  These features
do not change under a reflection either: a structure and its mirror image are one to them.

## 2. The search

1. **Band.** Each round fits the surrogate, relaxes a climbing-image band on it and evaluates
   one image: the one stopped at the limit of what is known; else the one that could be highest,
   by energy plus two standard deviations; else one farther than 0.5 A from all data; else the
   climbing image.
2. **Saddle.** When the climbing image is known and nearly flat and no other image could be
   higher, each round walks to a saddle of the surrogate with its analytic Hessian (rational-function
   steps or a dimer) and evaluates where the walk ended.  A walk may go 0.3 A from the data;
   that shrinks when the force found is far from the one predicted.
3. **Check.** Below `fmax` *on the true surface* the true Hessian is differenced, two calls for
   each coordinate.  A saddle has one negative curvature, lies within 0.1 A of the stationary
   point of that Hessian, and is above both ends.  Otherwise the displaced structures are learned
   and the search goes on.  A search that ends in any other way says `converged=False` and why.

A band on a Gaussian process that computes one image a round, chosen by its uncertainty, is from
the literature [1-3], as are saddle searches on one without a band [4, 5] and covariances of
inverse distances [2, 5].  None of this is claimed as new.

## 3. Where this departs from the specification

| Asked for | Done | Why |
|---|---|---|
| one module | kernels, coordinates, regression, band, walk and search apart; ASE in `atoms` | the size limit and the layers of the package |
| zero mean | a constant is fitted; zero is an ablation | zero makes the result depend on the zero of energy (5.4) |
| largest force component | largest force on an atom | the measure of every other search here; never looser |
| trust by uncertainty | and a hard limit of distance | a length scale guessed too long is certain everywhere |
| clip high energies | cap 10 eV above the first structure, 30 eV/A, with noise of half the cap | clipped data taken as exact bends the surface around it |
| convergence by the true force | and by the true Hessian, the step to its stationary point, and both ends | a force is also small at minima and along a flat valley |
| inverse distances to shrink the matrix | they do not: it is `M (1 + D)` in any features | what helps is fewer active atoms, extending the factor, and fewer searches for hyperparameters |
| IDPP path | only for the first images | on the surrogate it has no meaning |
| EMT for molecules in the gas | not run | EMT is made for metals |

The check cannot replace the descents.  They are made by `atoms.surrogate_transition_state`
(`descend=True`), counted apart, and cost more than the search.

## 4. How it was measured

    python examples/studies/saddle_search_cost/bench_surrogate_ts.py --group GROUP --json FILE
    python examples/studies/saddle_search_cost/bench_surrogate_ts.py --tables FILE

Python 3.11, one thread a process.  **All seconds were taken under load**: two or three processes of this
benchmark or the tests, and three computations of others on the same computer.  Numbers of calls do not depend on
that.

- **The same for all**: first images, ends, 0.01 eV/A as the largest force on an atom, five starts (the
  plain path and four random bows).  `Calls` includes both ends.  A search on a surrogate stops at 80.
- **References** are roots of the analytic gradient sorted by their Hessian, not results of a search;
  for the adatoms the minimized symmetric structure.
- **Success**: the method says so itself, the true Hessian there has one negative curvature, and it is the
  saddle expected, within 0.05 A.  Medians are over successes, ratios over starts where both succeeded.
  The order check is what the search does itself and what the script adds to the others.
- **Descents** from both sides of each saddle, not in `Calls`: 70 to 282 (medians).  All ended at the energies of the two minima
  beside that saddle, for LEPS of its two flat valleys.  Where the path has two steps, that is the intermediate and
  not both ends of the path: only the highest saddle is searched for.
- **Overhead** is the time of regression and search, without the true surface.

**What was tuned on what.** Settings were chosen on Muller-Brown only, so its table is no evidence.  Three
things were changed after runs of the other cases had been seen, and those are not held out in the strict
sense: the tests for a flat valley and for an energy above both ends (F119), images taken back out of
a wall (F120), and the ends of LEPS, moved from 2.6 to 3.7 A because the first lay on a slope and made CI-NEB
look worse.  After the runs reported here nothing in the search was changed.

## 5. Results

### 5.1 Analytic surfaces

`GP-NEB` has the first stage only.  `Delta` learns the difference to the same surface shifted by 0.1 A with a
ripple of 0.2 eV, or to LEPS with other parameters.  In brackets: with the order check counted for both.

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| LEPS line | CI-NEB | 5/5 | 940 (870-1290) | 946 | 1.0 (1.0) | 0.2 (0.2) | 0.0008 | 2.0e-06 | - |
| LEPS line | band+dimer | 5/5 | 291 (223-408) | 297 | 3.5 (3.4) | 0.8 (0.8) | 0.0027 | 3.2e-06 | - |
| LEPS line | band+eigenvector | 5/5 | 221 (185-368) | 227 | 4.3 (4.2) | 1.0 (1.0) | 0.0005 | 4.6e-07 | - |
| LEPS line | GP-NEB | 5/5 | 29 (28-31) | 35 | 32.4 (27.0) | 7.6 (6.5) | 0.0037 | 7.2e-06 | 13 |
| LEPS line | Delta-GP-NEB | 5/5 | 26 (24-28) | 32 | 39.2 (31.5) | 9.2 (7.6) | 0.0021 | 5.2e-06 | 15 |
| LEPS line | GP two-stage | 5/5 | 29 (28-30) | 35 | 33.6 (27.8) | 7.9 (6.7) | 0.0043 | 6.7e-06 | 11 |
| LEPS line | Delta-GP two-stage | 5/5 | 26 (23-29) | 32 | 40.9 (32.6) | 9.6 (7.8) | 0.0011 | 1.2e-06 | 12 |
| LEPS space | CI-NEB | 1/5 | 11482 (11482-11482) | 11490 | 1.0 (1.0) | 0.0 (0.0) | 0.0011 | 7.0e-07 | - |
| LEPS space | band+dimer | 4/5 | 444 (362-513) | 452 | 22.4 (22.1) | 0.9 (0.9) | 0.0011 | 2.8e-05 | - |
| LEPS space | band+eigenvector | 5/5 | 448 (315-464) | 456 | 25.3 (24.9) | 1.0 (1.0) | 0.0007 | 1.0e-06 | - |
| LEPS space | GP-NEB | 2/5 | 22 (20-25) | 30 | - | 18.2 (13.6) | 0.0003 | 2.6e-07 | 73 |
| LEPS space | Delta-GP-NEB | 1/5 | 16 (16-16) | 24 | - | 29.0 (19.7) | 0.0010 | 3.4e-06 | 199 |
| LEPS space | GP two-stage | 5/5 | 18 (17-22) | 26 | 521.9 (383.0) | 20.6 (15.4) | 0.0003 | 4.7e-07 | 49 |
| LEPS space | Delta-GP two-stage | 5/5 | 16 (15-21) | 24 | 546.8 (396.2) | 21.6 (15.9) | 0.0009 | 3.2e-06 | 149 |
| WQ one step | CI-NEB | 5/5 | 345 (254-590) | 351 | 1.0 (1.0) | 0.1 (0.1) | 0.0030 | 2.6e-06 | - |
| WQ one step | band+dimer | 5/5 | 81 (46-141) | 87 | 4.2 (4.0) | 0.4 (0.4) | 0.0071 | 3.3e-05 | - |
| WQ one step | band+eigenvector | 5/5 | 19 (17-115) | 25 | 14.9 (11.3) | 1.0 (1.0) | 0.0093 | 4.3e-05 | - |
| WQ one step | GP-NEB | 5/5 | 9 (7-10) | 15 | 43.1 (23.8) | 2.4 (1.8) | 0.0053 | 1.4e-05 | 15 |
| WQ one step | Delta-GP-NEB | 5/5 | 6 (6-7) | 12 | 50.5 (27.0) | 2.8 (1.9) | 0.0036 | 4.0e-06 | 14 |
| WQ one step | GP two-stage | 5/5 | 9 (7-10) | 15 | 43.1 (23.8) | 2.4 (1.8) | 0.0054 | 1.4e-05 | 13 |
| WQ one step | Delta-GP two-stage | 5/5 | 6 (6-7) | 12 | 50.5 (27.0) | 2.8 (1.9) | 0.0036 | 4.0e-06 | 11 |
| WQ two steps | CI-NEB | 5/5 | 513 (457-520) | 519 | 1.0 (1.0) | 0.1 (0.1) | 0.0056 | 2.6e-05 | - |
| WQ two steps | band+dimer | 5/5 | 112 (97-185) | 118 | 4.6 (4.4) | 0.5 (0.5) | 0.0077 | 2.2e-05 | - |
| WQ two steps | band+eigenvector | 5/5 | 56 (33-151) | 62 | 9.2 (8.4) | 1.0 (1.0) | 0.0062 | 2.5e-05 | - |
| WQ two steps | GP-NEB | 5/5 | 16 (15-17) | 22 | 30.6 (22.9) | 3.5 (2.8) | 0.0031 | 4.5e-06 | 13 |
| WQ two steps | Delta-GP-NEB | 5/5 | 15 (14-15) | 21 | 34.2 (24.7) | 3.7 (3.0) | 0.0021 | 2.9e-06 | 13 |
| WQ two steps | GP two-stage | 5/5 | 15 (15-16) | 21 | 32.1 (23.6) | 3.5 (2.8) | 0.0008 | 3.1e-07 | 13 |
| WQ two steps | Delta-GP two-stage | 5/5 | 14 (14-15) | 20 | 34.2 (24.7) | 3.7 (3.0) | 0.0021 | 2.9e-06 | 15 |
| WQ bowed right | CI-NEB | 5/5 | 408 (373-506) | 414 | 1.0 (1.0) | 0.2 (0.3) | 0.0027 | 3.2e-06 | - |
| WQ bowed right | band+dimer | 5/5 | 123 (83-173) | 129 | 3.0 (2.9) | 0.8 (0.8) | 0.0091 | 3.7e-05 | - |
| WQ bowed right | band+eigenvector | 5/5 | 94 (80-150) | 100 | 4.1 (3.9) | 1.0 (1.0) | 0.0042 | 1.2e-05 | - |
| WQ bowed right | GP-NEB | 5/5 | 12 (11-13) | 18 | 34.0 (23.0) | 7.9 (5.6) | 0.0059 | 1.7e-05 | 11 |
| WQ bowed right | Delta-GP-NEB | 5/5 | 10 (9-11) | 16 | 43.6 (27.6) | 9.4 (6.1) | 0.0070 | 2.1e-05 | 13 |
| WQ bowed right | GP two-stage | 5/5 | 12 (11-13) | 18 | 34.0 (23.0) | 7.9 (5.6) | 0.0028 | 5.1e-06 | 11 |
| WQ bowed right | Delta-GP two-stage | 5/5 | 10 (9-11) | 16 | 43.6 (27.6) | 9.4 (6.1) | 0.0030 | 5.0e-06 | 12 |

CI-NEB failed on four starts of LEPS in space: after 2000 steps the climbing image still had 0.2 to 0.3 eV/A,
0.02 to 0.03 A from the saddle.  The ratio of 500 there is therefore one start and says little.

What the band had cost when its climbing image alone was converged, the fairer comparison:

- LEPS line: CI-NEB had 0.01 eV/A on its climbing image alone after 562 calls (373-618)
- LEPS space: CI-NEB had 0.01 eV/A on its climbing image alone after 11482 calls (11482-11482)
- WQ one step: CI-NEB had 0.01 eV/A on its climbing image alone after 177 calls (128-366)
- WQ two steps: CI-NEB had 0.01 eV/A on its climbing image alone after 289 calls (275-352)
- WQ bowed right: CI-NEB had 0.01 eV/A on its climbing image alone after 226 calls (212-310)

By that measure the two-stage search still needs 19 to 22 times fewer on the surfaces where CI-NEB converged.

Muller-Brown, on which the settings were chosen:

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| MB one step | CI-NEB | 5/5 | 639 (429-653) | 645 | 1.0 (1.0) | 0.3 (0.3) | 0.0026 | 3.4e-06 | - |
| MB one step | band+dimer | 5/5 | 204 (171-283) | 210 | 2.7 (2.6) | 0.7 (0.7) | 0.0075 | 2.5e-05 | - |
| MB one step | band+eigenvector | 5/5 | 151 (122-207) | 157 | 3.2 (3.1) | 1.0 (1.0) | 0.0016 | 6.7e-07 | - |
| MB one step | GP-NEB | 5/5 | 12 (9-12) | 18 | 53.2 (35.8) | 12.6 (8.7) | 0.0023 | 3.5e-06 | 21 |
| MB one step | Delta-GP-NEB | 5/5 | 10 (9-11) | 16 | 58.7 (38.4) | 15.2 (9.8) | 0.0010 | 6.0e-08 | 35 |
| MB one step | GP two-stage | 5/5 | 12 (9-12) | 18 | 53.2 (35.8) | 12.6 (8.7) | 0.0018 | 2.4e-06 | 16 |
| MB one step | Delta-GP two-stage | 5/5 | 10 (9-11) | 16 | 58.7 (38.4) | 15.2 (9.8) | 0.0010 | 8.5e-08 | 28 |
| MB two steps | CI-NEB | 5/5 | 597 (464-716) | 603 | 1.0 (1.0) | 0.3 (0.3) | 0.0020 | 1.1e-06 | - |
| MB two steps | band+dimer | 5/5 | 250 (173-299) | 256 | 2.6 (2.5) | 0.7 (0.7) | 0.0030 | 1.7e-06 | - |
| MB two steps | band+eigenvector | 5/5 | 195 (129-219) | 201 | 3.5 (3.4) | 1.0 (1.0) | 0.0015 | 1.8e-06 | - |
| MB two steps | GP-NEB | 5/5 | 14 (10-15) | 20 | 39.8 (28.7) | 13.9 (10.1) | 0.0076 | 3.0e-05 | 20 |
| MB two steps | Delta-GP-NEB | 5/5 | 12 (10-13) | 18 | 49.8 (33.5) | 16.8 (11.8) | 0.0005 | 2.5e-07 | 36 |
| MB two steps | GP two-stage | 5/5 | 14 (10-14) | 20 | 42.6 (30.1) | 13.9 (10.1) | 0.0014 | 5.2e-07 | 16 |
| MB two steps | Delta-GP two-stage | 5/5 | 12 (10-13) | 18 | 49.8 (33.5) | 16.8 (11.8) | 0.0005 | 9.2e-08 | 23 |

### 5.2 GP, Delta-GP and the second stage

- **The prior** saves 7 to 33 % of the calls on the analytic surfaces, and 40 to 53 % on the metals, though the Morse pair there
  was guessed and not fitted.
- **The second stage** changes little on the surfaces of two coordinates and decides LEPS in space.  There the climbing image
  goes back and forth across the narrow saddle.

How good must the prior be?  Its error times 0.5 to 4, and the surface *turned over* (hills for valleys,
half as high):

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| LEPS line | GP two-stage | 5/5 | 29 (28-30) | 35 | - | - | 0.0043 | 6.7e-06 | 12 |
| LEPS line | Delta 0.5 | 5/5 | 24 (22-25) | 30 | - | - | 0.0016 | 7.3e-06 | 11 |
| LEPS line | Delta 1 | 5/5 | 26 (23-29) | 32 | - | - | 0.0011 | 1.2e-06 | 12 |
| LEPS line | Delta 2 | 5/5 | 25 (25-28) | 31 | - | - | 0.0043 | 1.1e-05 | 13 |
| LEPS line | Delta 4 | 5/5 | 26 (24-28) | 32 | - | - | 0.0011 | 3.7e-06 | 15 |
| LEPS line | Delta turned over | 5/5 | 32 (29-39) | 38 | - | - | 0.0015 | 1.5e-06 | 27 |
| WQ one step | GP two-stage | 5/5 | 9 (7-10) | 15 | - | - | 0.0054 | 1.4e-05 | 11 |
| WQ one step | Delta 0.5 | 5/5 | 6 (5-7) | 12 | - | - | 0.0065 | 2.0e-05 | 11 |
| WQ one step | Delta 1 | 5/5 | 6 (6-7) | 12 | - | - | 0.0036 | 4.0e-06 | 11 |
| WQ one step | Delta 2 | 5/5 | 7 (6-8) | 13 | - | - | 0.0054 | 2.2e-05 | 13 |
| WQ one step | Delta 4 | 5/5 | 7 (7-9) | 13 | - | - | 0.0037 | 1.1e-05 | 13 |
| WQ one step | Delta turned over | 5/5 | 9 (8-10) | 15 | - | - | 0.0065 | 2.7e-05 | 14 |
| WQ bowed right | GP two-stage | 5/5 | 12 (11-13) | 18 | - | - | 0.0028 | 5.1e-06 | 13 |
| WQ bowed right | Delta 0.5 | 5/5 | 10 (9-11) | 16 | - | - | 0.0082 | 1.7e-05 | 10 |
| WQ bowed right | Delta 1 | 5/5 | 10 (9-11) | 16 | - | - | 0.0030 | 5.0e-06 | 9 |
| WQ bowed right | Delta 2 | 5/5 | 10 (9-12) | 16 | - | - | 0.0066 | 1.3e-05 | 9 |
| WQ bowed right | Delta 4 | 5/5 | 10 (10-11) | 16 | - | - | 0.0086 | 3.7e-05 | 10 |
| WQ bowed right | Delta turned over | 5/5 | 13 (11-13) | 19 | - | - | 0.0025 | 3.3e-06 | 13 |

Up to four times the error, the prior still helps.  The misleading one costs up to 10 % more calls than none and gives no wrong saddle.

### 5.3 Metal adatoms, EMT

An adatom on (100), 3 x 3 cell, the adatom and the first layer free: 10 atoms, 30 coordinates.  The specification
asked for 3 to 15 free atoms; only 10 was run here, and 3 in the tests.

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| Cu hop | CI-NEB | 5/5 | 247 (187-267) | 307 | 1.0 (1.0) | 0.6 (0.7) | 0.0110 | 5.5e-05 | - |
| Cu hop | band+dimer | 5/5 | 176 (135-181) | 236 | 1.4 (1.3) | 0.9 (0.9) | 0.0060 | 1.2e-04 | - |
| Cu hop | band+eigenvector | 5/5 | 120 (115-154) | 180 | 1.6 (1.5) | 1.0 (1.0) | 0.0019 | 2.6e-05 | - |
| Cu hop | GP-NEB | 5/5 | 17 (15-18) | 77 | 14.0 (4.0) | 8.0 (2.4) | 0.0050 | 2.9e-05 | 206 |
| Cu hop | Delta-GP-NEB | 5/5 | 8 (7-10) | 68 | 27.4 (4.5) | 15.4 (2.6) | 0.0104 | 4.1e-05 | 68 |
| Cu hop | GP two-stage | 5/5 | 17 (15-18) | 77 | 15.4 (4.0) | 8.0 (2.4) | 0.0047 | 3.2e-05 | 196 |
| Cu hop | Delta-GP two-stage | 5/5 | 8 (8-10) | 68 | 27.4 (4.5) | 15.0 (2.6) | 0.0078 | 3.9e-05 | 53 |
| Cu hop | GP two-stage inverse | 5/5 | 13 (12-13) | 73 | 20.5 (4.3) | 10.0 (2.5) | 0.0054 | 1.5e-05 | 124 |
| Cu hop | Delta-GP two-stage inverse | 5/5 | 8 (7-8) | 68 | 30.9 (4.5) | 15.0 (2.6) | 0.0040 | 3.9e-05 | 64 |
| Pt hop | CI-NEB | 5/5 | 252 (207-372) | 312 | 1.0 (1.0) | 0.7 (0.7) | 0.0141 | 6.4e-05 | - |
| Pt hop | band+dimer | 5/5 | 201 (168-236) | 261 | 1.3 (1.2) | 0.9 (0.9) | 0.0092 | 5.7e-05 | - |
| Pt hop | band+eigenvector | 5/5 | 190 (135-210) | 250 | 1.4 (1.3) | 1.0 (1.0) | 0.0015 | 6.3e-07 | - |
| Pt hop | GP-NEB | 5/5 | 29 (21-52) | 89 | 7.8 (3.2) | 6.6 (2.8) | 0.0044 | 4.0e-05 | 349 |
| Pt hop | Delta-GP-NEB | 5/5 | 10 (10-16) | 70 | 23.2 (4.5) | 14.6 (3.4) | 0.0083 | 1.3e-05 | 98 |
| Pt hop | GP two-stage | 5/5 | 23 (22-25) | 83 | 10.3 (3.7) | 7.6 (2.9) | 0.0026 | 2.6e-05 | 273 |
| Pt hop | Delta-GP two-stage | 5/5 | 11 (10-15) | 71 | 24.8 (4.5) | 14.6 (3.4) | 0.0031 | 2.6e-05 | 105 |
| Pt hop | GP two-stage inverse | 5/5 | 18 (18-20) | 78 | 13.3 (3.9) | 10.0 (3.2) | 0.0025 | 4.4e-05 | 260 |
| Pt hop | Delta-GP two-stage inverse | 5/5 | 11 (10-14) | 71 | 25.2 (4.5) | 19.0 (3.6) | 0.0019 | 1.7e-05 | 106 |
| Cu exchange | CI-NEB | 5/5 | 242 (232-317) | 302 | 1.0 (1.0) | 0.5 (0.6) | 0.0128 | 9.5e-05 | - |
| Cu exchange | band+dimer | 5/5 | 155 (137-186) | 215 | 1.7 (1.5) | 0.8 (0.9) | 0.0059 | 5.1e-05 | - |
| Cu exchange | band+eigenvector | 5/5 | 125 (110-135) | 185 | 1.9 (1.6) | 1.0 (1.0) | 0.0010 | 2.2e-06 | - |
| Cu exchange | GP-NEB | 4/5 | 20 (20-22) | 80 | 11.6 (3.7) | 6.2 (2.3) | 0.0062 | 2.7e-05 | 200 |
| Cu exchange | Delta-GP-NEB | 5/5 | 12 (11-13) | 72 | 20.6 (4.3) | 10.4 (2.6) | 0.0109 | 3.0e-05 | 128 |
| Cu exchange | GP two-stage | 4/5 | 20 (18-23) | 80 | 12.2 (3.7) | 6.7 (2.4) | 0.0096 | 5.8e-05 | 217 |
| Cu exchange | Delta-GP two-stage | 5/5 | 12 (11-13) | 72 | 20.6 (4.3) | 10.4 (2.6) | 0.0054 | 2.3e-05 | 116 |
| Cu exchange | GP two-stage inverse | 5/5 | 18 (15-19) | 78 | 14.2 (3.9) | 7.3 (2.4) | 0.0058 | 2.4e-05 | 188 |
| Cu exchange | Delta-GP two-stage inverse | 5/5 | 12 (11-12) | 72 | 20.6 (4.3) | 10.8 (2.6) | 0.0033 | 4.6e-06 | 115 |
| Pt exchange | CI-NEB | 5/5 | 227 (212-302) | 287 | 1.0 (1.0) | 0.6 (0.6) | 0.0131 | 8.6e-05 | - |
| Pt exchange | band+dimer | 5/5 | 154 (137-175) | 214 | 1.6 (1.4) | 0.8 (0.8) | 0.0120 | 6.5e-05 | - |
| Pt exchange | band+eigenvector | 5/5 | 121 (120-135) | 181 | 1.8 (1.6) | 1.0 (1.0) | 0.0034 | 5.9e-06 | - |
| Pt exchange | GP-NEB | 4/5 | 32 (26-39) | 92 | 7.3 (3.1) | 4.1 (2.1) | 0.0060 | 3.9e-05 | 306 |
| Pt exchange | Delta-GP-NEB | 5/5 | 12 (12-12) | 72 | 18.9 (4.0) | 10.1 (2.5) | 0.0061 | 3.8e-05 | 113 |
| Pt exchange | GP two-stage | 5/5 | 26 (23-39) | 86 | 8.7 (3.3) | 4.8 (2.1) | 0.0073 | 1.1e-04 | 267 |
| Pt exchange | Delta-GP two-stage | 5/5 | 13 (12-13) | 73 | 18.9 (4.0) | 9.6 (2.5) | 0.0038 | 3.0e-05 | 104 |
| Pt exchange | GP two-stage inverse | 5/5 | 23 (17-29) | 83 | 10.5 (3.7) | 5.2 (2.2) | 0.0024 | 1.7e-05 | 251 |
| Pt exchange | Delta-GP two-stage inverse | 5/5 | 12 (12-12) | 72 | 18.9 (4.0) | 10.1 (2.5) | 0.0048 | 2.6e-05 | 104 |

- Cu hop: CI-NEB had 0.01 eV/A on its climbing image alone after 247 calls (187-267)
- Pt hop: CI-NEB had 0.01 eV/A on its climbing image alone after 274 calls (177-317)
- Cu exchange: CI-NEB had 0.01 eV/A on its climbing image alone after 222 calls (187-257)
- Pt exchange: CI-NEB had 0.01 eV/A on its climbing image alone after 222 calls (202-297)

| Case | Method | Coordinates | Structures | Fit, s | Search, s | Calls of the prior | Break-even against CI-NEB, ms | against band+eigenvector, ms |
|---|---|---|---|---|---|---|---|---|
| Cu hop | GP two-stage | 30 | 17 | 2.99 | 0.06 | 0 | 12.6 | 22.6 |
| Cu hop | Delta-GP two-stage | 30 | 8 | 0.26 | 0.10 | 407 | 1.6 | 2.9 |
| Cu hop | GP two-stage inverse | 30 | 13 | 1.24 | 0.16 | 0 | 5.8 | 11.8 |
| Cu hop | Delta-GP two-stage inverse | 30 | 8 | 0.27 | 0.11 | 319 | 1.5 | 3.0 |
| Pt hop | GP two-stage | 30 | 23 | 6.18 | 0.10 | 0 | 20.9 | 38.3 |
| Pt hop | Delta-GP two-stage | 30 | 11 | 0.82 | 0.12 | 599 | 4.4 | 7.7 |
| Pt hop | GP two-stage inverse | 30 | 18 | 3.54 | 0.64 | 0 | 19.2 | 26.1 |
| Pt hop | Delta-GP two-stage inverse | 30 | 11 | 0.69 | 0.21 | 676 | 4.4 | 4.8 |
| Cu exchange | GP two-stage | 30 | 20 | 3.71 | 0.08 | 0 | 17.5 | 34.7 |
| Cu exchange | Delta-GP two-stage | 30 | 12 | 1.04 | 0.18 | 844 | 5.1 | 11.0 |
| Cu exchange | GP two-stage inverse | 30 | 18 | 2.79 | 0.22 | 0 | 13.5 | 27.1 |
| Cu exchange | Delta-GP two-stage inverse | 30 | 12 | 0.89 | 0.29 | 762 | 4.7 | 11.1 |
| Pt exchange | GP two-stage | 30 | 26 | 5.95 | 0.17 | 0 | 32.2 | 62.8 |
| Pt exchange | Delta-GP two-stage | 30 | 13 | 0.91 | 0.16 | 689 | 4.9 | 10.2 |
| Pt exchange | GP two-stage inverse | 30 | 23 | 5.24 | 0.54 | 0 | 24.5 | 60.6 |
| Pt exchange | Delta-GP two-stage inverse | 30 | 12 | 0.84 | 0.21 | 596 | 4.8 | 9.2 |

- **Inverse distances against Cartesian**, no prior: 10 to 25 % fewer calls, 5 of 5 where Cartesian had 4 of 5 for the
  Cu exchange, and less time.  With the prior they make no difference.  All barriers agree with the reference within
  1.1e-4 eV; 1e-3 was asked for.
- **On a free molecule** they are needed: Cartesian features know nothing of rotation, and failed on all five
  starts of LEPS in space (5.4).

### 5.4 Ablations

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| LEPS space | GP two-stage | 5/5 | 18 (17-22) | 26 | - | - | 0.0003 | 4.7e-07 | 55 |
| LEPS space | GP two-stage dimer | 5/5 | 18 (17-22) | 26 | - | - | 0.0004 | 4.7e-07 | 56 |
| LEPS space | GP two-stage matern52 | 5/5 | 18 (17-19) | 26 | - | - | 0.0003 | 3.3e-07 | 58 |
| LEPS space | GP two-stage zero mean | 5/5 | 22 (19-33) | 30 | - | - | 0.0005 | 3.0e-07 | 47 |
| LEPS space | GP two-stage, energies + 100 eV | 5/5 | 18 (17-24) | 26 | - | - | 0.0002 | 1.1e-07 | 50 |
| LEPS space | GP two-stage zero mean, energies + 100 eV | 3/5 | 47 (27-61) | 63 | - | - | 0.0004 | 2.1e-07 | 94 |
| LEPS space | GP two-stage Cartesian | 0/5 | - | - | - | - | - | - | - |
| WQ one step | GP two-stage | 5/5 | 9 (7-10) | 15 | - | - | 0.0054 | 1.4e-05 | 14 |
| WQ one step | GP two-stage dimer | 5/5 | 9 (7-10) | 15 | - | - | 0.0028 | 6.8e-06 | 16 |
| WQ one step | GP two-stage matern52 | 5/5 | 9 (8-10) | 15 | - | - | 0.0056 | 2.6e-05 | 11 |
| WQ one step | GP two-stage zero mean | 5/5 | 9 (6-10) | 15 | - | - | 0.0060 | 1.7e-05 | 10 |
| WQ one step | GP two-stage, energies + 100 eV | 5/5 | 9 (7-10) | 15 | - | - | 0.0054 | 1.4e-05 | 12 |
| WQ one step | GP two-stage zero mean, energies + 100 eV | 5/5 | 10 (8-11) | 16 | - | - | 0.0064 | 2.2e-05 | 12 |
| WQ one step | GP two-stage Cartesian | 5/5 | 9 (7-10) | 15 | - | - | 0.0054 | 1.4e-05 | 13 |
| WQ bowed right | GP two-stage | 5/5 | 12 (11-13) | 18 | - | - | 0.0028 | 5.1e-06 | 13 |
| WQ bowed right | GP two-stage dimer | 5/5 | 12 (11-13) | 18 | - | - | 0.0030 | 6.0e-06 | 12 |
| WQ bowed right | GP two-stage matern52 | 5/5 | 13 (10-13) | 19 | - | - | 0.0075 | 2.9e-05 | 11 |
| WQ bowed right | GP two-stage zero mean | 5/5 | 13 (12-14) | 19 | - | - | 0.0030 | 4.9e-06 | 12 |
| WQ bowed right | GP two-stage, energies + 100 eV | 5/5 | 12 (11-13) | 18 | - | - | 0.0028 | 5.1e-06 | 13 |
| WQ bowed right | GP two-stage zero mean, energies + 100 eV | 5/5 | 14 (10-15) | 20 | - | - | 0.0063 | 2.6e-05 | 15 |
| WQ bowed right | GP two-stage Cartesian | 5/5 | 12 (11-13) | 18 | - | - | 0.0028 | 5.1e-06 | 11 |

- **Zero mean** works while the energies happen to be near zero.  With 100 eV added it needs more calls everywhere and fails
  twice.  The fitted constant gives the same calls with and without the 100 eV, but for 2 of 15 starts.
- **Dimer or rational function, RBF or Matern-5/2**: no difference that five starts could show.

### 5.5 Starts through atoms

Three atoms 0.12 A from each other, a path over the wall of Muller-Brown, an adatom pushed into the layer:

| Case | Method | Success | Calls, median (range) | + order check | CI-NEB / this | band+eigenvector / this | Error, A | Error, eV | Overhead per round, ms |
|---|---|---|---|---|---|---|---|---|---|
| LEPS collision | CI-NEB | 0/1 | - | - | - | - | - | - | - |
| LEPS collision | GP two-stage | 1/1 | 23 (23-23) | 29 | - | - | 0.0001 | 5.7e-08 | 12 |
| LEPS collision | Delta-GP two-stage | 1/1 | 26 (26-26) | 32 | - | - | 0.0001 | 1.2e-08 | 15 |
| MB wall | CI-NEB | 0/1 | - | - | - | - | - | - | - |
| MB wall | GP two-stage | 1/1 | 21 (21-21) | 27 | - | - | 0.0008 | 1.7e-06 | 21 |
| MB wall | Delta-GP two-stage | 1/1 | 16 (16-16) | 22 | - | - | 0.0006 | 1.1e-06 | 24 |
| Cu into layer | CI-NEB | 0/1 | - | - | - | - | - | - | - |
| Cu into layer | GP two-stage | 1/1 | 26 (26-26) | 86 | - | - | 0.0018 | 1.9e-05 | 215 |
| Cu into layer | Delta-GP two-stage | 1/1 | 24 (24-24) | 84 | - | - | 0.0024 | 3.5e-05 | 251 |

One start each.  CI-NEB did not converge in 2000 steps on the first two; on the third it converged *without* a climbing image, with a
warning, on a path through the layer.

### 5.6 All failures

- failed: LEPS space, start 0, CI-NEB: order 1, 0.021 A off, converged False
- failed: LEPS space, start 2, CI-NEB: order 1, 0.028 A off, converged False
- failed: LEPS space, start 3, CI-NEB: order 1, 0.022 A off, converged False
- failed: LEPS space, start 4, CI-NEB: order 1, 0.020 A off, converged False
- failed: LEPS space, start 2, band+dimer: order 1, 0.260 A off, converged False
- failed: LEPS space, start 1, GP-NEB: order 0, 1.740 A off, converged False evaluation limit
- failed: LEPS space, start 2, GP-NEB: order 1, 0.096 A off, converged False evaluation limit
- failed: LEPS space, start 3, GP-NEB: order 1, 0.052 A off, converged False evaluation limit
- failed: LEPS space, start 0, Delta-GP-NEB: order 1, 0.003 A off, converged False evaluation limit
- failed: LEPS space, start 1, Delta-GP-NEB: order 1, 0.003 A off, converged False evaluation limit
- failed: LEPS space, start 2, Delta-GP-NEB: order 1, 0.053 A off, converged False evaluation limit
- failed: LEPS space, start 3, Delta-GP-NEB: order 1, 0.002 A off, converged False evaluation limit
- failed: Cu exchange, start 4, GP-NEB: order 5, 1.808 A off, converged False evaluation limit
- failed: Cu exchange, start 4, GP two-stage: order 5, 1.808 A off, converged False evaluation limit
- failed: Pt exchange, start 4, GP-NEB: order 8, 4.251 A off, converged False evaluation limit
- failed: LEPS space, start 1, GP two-stage zero mean, energies + 100 eV: order 1, 3.330 A off, converged False evaluation limit
- failed: LEPS space, start 2, GP two-stage zero mean, energies + 100 eV: order 0, 4.938 A off, converged False evaluation limit
- failed: LEPS space, start 0, GP two-stage Cartesian: order 0, 2.340 A off, converged False evaluation limit
- failed: LEPS space, start 1, GP two-stage Cartesian: order 0, 1.500 A off, converged False evaluation limit
- failed: LEPS space, start 2, GP two-stage Cartesian: order 1, 1.352 A off, converged False evaluation limit
- failed: LEPS space, start 3, GP two-stage Cartesian: order 0, 1.856 A off, converged False evaluation limit
- failed: LEPS space, start 4, GP two-stage Cartesian: order 1, 1.691 A off, converged False evaluation limit
- failed: LEPS collision, start 0, CI-NEB: order 1, 0.011 A off, converged False
- failed: MB wall, start 0, CI-NEB: order 1, 0.107 A off, converged False
- failed: Cu into layer, start 0, CI-NEB: order 1, 1.988 A off, converged True

On the Cu exchange, start 4, one image strays to where atoms overlap, 2 to 7 eV above the ends.  Each round computes it again,
0.5 A on.  That is below the cap of 10 eV, so it is not taken back (F121).  It is left as found: a remedy chosen on this case would no
longer be tested by it.

## 6. Cost

For `M` structures of `D` coordinates the matrix has `n = M (1 + D)` rows.  A Cholesky factor is `O(n^3)`, repeated some tens of
times in a search for hyperparameters; one structure more extends the factor in `O(n^2 D)`.  After that an energy with
forces is `O(M D)`, an uncertainty `O(n^2 D)`, a Hessian `O(M D^2)`.  Milliseconds, the least of three:

| M | D | M (1 + D) | Hyperparameters and fit | Fit, one structure more | Energy and forces of 7 images | Uncertainty of one | Hessian |
|---|---|---|---|---|---|---|---|
| 10 | 9 | 100 | 12 | 0.52 | 0.038 | 0.14 | 0.089 |
| 20 | 9 | 200 | 38 | 0.72 | 0.045 | 0.19 | 0.093 |
| 40 | 9 | 400 | 197 | 1.7 | 0.052 | 0.32 | 0.095 |
| 10 | 30 | 310 | 105 | 1.3 | 0.042 | 0.49 | 0.1 |
| 20 | 30 | 620 | 507 | 9.4 | 0.049 | 1.2 | 0.19 |
| 40 | 30 | 1240 | 3381 | 30 | 0.052 | 2.7 | 0.086 |
| 10 | 45 | 460 | 157 | 1.7 | 0.032 | 0.77 | 0.083 |
| 20 | 45 | 920 | 1114 | 12 | 0.074 | 3.1 | 0.15 |
| 40 | 45 | 1840 | 6890 | 46 | 0.046 | 8.1 | 0.1 |

The hyperparameters are the bill.  They are searched for in every round up to 15 structures and then after each fifth more.
Exact regression ends at a few thousand rows: 100 structures of 15 atoms are 4600.  Inverse distances do not change that.

**When it pays.** An evaluation must cost more than the overhead divided by the evaluations saved: under 10 ms on the
analytic surfaces, up to 63 ms for 30 coordinates without a prior, 11 ms with one.  Under load, and
rounded up, a tenth of a second.  For density-functional theory the overhead is nothing.

## 7. Limits

- Not run on density-functional theory or a machine-learned potential, whose noise may ask for larger noise terms.
- At most 30 coordinates, and all metal cases are one kind of surface.  No bond-breaking reaction of a molecule on a surface.
- Five starts tell 5 of 5 from 2 of 5, not from 4 of 5.
- The order check costs `2 D` calls and dominates from about ten atoms on.  A few curvatures along the lowest modes would be
  cheaper; that is not done, since they cannot exclude a second negative one.
- The highest saddle only; a path of several steps needs one search for each.

## 8. Tests

`PYTHONPATH="$PWD" python -m pytest -q -n 3`, 2026-12-28, Python 3.11 on Windows: **851 passed, 15 skipped**, no failure
and no warning, 284 s under load.  Skipped: 14 tests of the compiled loops, which are not built here, and one that needs
the right to make links.  `python -m ruff check srxnkit tests benchmarks`: clean.

| What | Held by |
|---|---|
| each derivative of a kernel, the chain rule, forces and Hessian against differences *of the analytic order below*, 1e-7 of the largest element and the rounding of the sum | `tests/surrogate/test_derivative_gp.py` |
| features under rigid motion to 1e-12 A^-1; energy and forces to 1e-12 of the sum of the weights, not of the value, which rounding does not allow | the same |
| variance against its definition; gradient for the hyperparameters | the same |
| saddles, a wall, a flat valley, a point of order two, evaluations that run out | `tests/surrogate/test_surrogate_ts.py` |
| a hop on EMT through the ASE interface | `tests/atoms/test_surrogate_path.py` |

Taking out the second term of the Hessian, the third derivative, the sign of the forces, the order check or the return from a
wall makes a test fail; each was tried.

## References

1. O.-P. Koistinen, F. B. Dagbjartsdottir, V. Asgeirsson, A. Vehtari, H. Jonsson, J. Chem. Phys. 147, 152720 (2017),
   doi:10.1063/1.4986787
2. O.-P. Koistinen, V. Asgeirsson, A. Vehtari, H. Jonsson, J. Chem. Theory Comput. 15, 6738 (2019),
   doi:10.1021/acs.jctc.9b00692
3. J. A. Garrido Torres, P. C. Jennings, M. H. Hansen, J. R. Boes, T. Bligaard, Phys. Rev. Lett. 122, 156001 (2019),
   doi:10.1103/PhysRevLett.122.156001
4. A. Denzel, J. Kastner, J. Chem. Theory Comput. 14, 5777 (2018), doi:10.1021/acs.jctc.8b00708
5. O.-P. Koistinen, V. Asgeirsson, A. Vehtari, H. Jonsson, J. Chem. Theory Comput. 16, 499 (2020),
   doi:10.1021/acs.jctc.9b01038
6. K. Muller, L. D. Brown, Theor. Chim. Acta 53, 75 (1979), doi:10.1007/BF00547608

The bibliographic data were checked at Crossref; the full papers were not read.
