# Four surrogates and three direct searches for a saddle

What the linear models of `srxnkit.surrogate` do beside its Gaussian process, and both beside
the searches on the surface itself.  Every table is printed by `examples/studies/saddle_search_cost/compare_ts_methods.py`.
The Gaussian process alone, its equations and its ablations are in `surrogate_ts_report.md`.

## Summary

- **The Gaussian process is the surrogate to take.**  With its second stage it found 59 of 60 saddles
  on surfaces no setting was chosen on, in 9 to 29 evaluations (medians).  On top of a cheap
  potential it found all 60, in 5 to 26.
- **The linear models fail beyond a few coordinates at the size that makes them cheap.**  In 3 and 9 coordinates
  they found 72 of 75.  With 600 functions, random Fourier features found none of the saddles in
  30 and 60 coordinates and none of the metal adatoms; splines with products of two coordinates none from 10
  coordinates on; 200 frozen neurons none of the adatoms.
- **For Fourier features and the last layer size is the reason.**  With 2400, Fourier features found all five saddles in 30
  coordinates and three of five for the copper hop; with 800 neurons the last layer found five and four.
  At that size they take longer than the process does: 6.8 s against 1.5 s for the copper hop.
- **`O(K^2)` against `O(M^3 D^3)` is the wrong comparison here.**  A search ends after 5 to 30 structures.
  The process is slower than 600 functions for one structure more from about 50 structures in 10
  coordinates, 15 in 30 and 7 in 60, but those 600 functions no longer describe the
  surface.
- **The strongest direct search is eigenvector following from the highest of the first images**, 17 to
  144 evaluations, 60 of 60 found: 1.6 to 20 times fewer than CI-NEB, leaving out LEPS in space, where CI-NEB seldom converged.  Savings quoted against CI-NEB alone
  flatter a surrogate.  Against this search the process without a cheap potential needs 1.7 to 12 times
  fewer.
- **What to use**, by the cost of an evaluation: at 1 ms eigenvector following, or a loose band before it; at 1 s and at
  300 s the process, on a cheap potential if there is one; on LEPS the last layer was level with that.  The two are level at 3 to 30 ms, on a cheap potential at 1 to 9 ms (30 in one case).
- **No wrong saddle was accepted** in 540 searches on a surrogate, those of 5.4 and 5.5 included; 151 said `converged=False`.  One
  direct dimer search ended on a point of order two and called itself converged: it has no such check.

## 1. Models

`x` are the `D` coordinates that move, A; energies eV, forces eV/A.  All models learn
`E(x) - E_low(x)` from energies and gradients together, `E_low = 0` if there is no cheap potential.
All have `update(x, energy, forces)` and `predict(x)`, which returns energy, forces, their variances and
the Hessian, and all are objectives, `x -> (energy, forces)`.

| Model | Class | `E(x) - E_low(x)` |
|---|---|---|
| derivative Gaussian process | `SurrogateSurface` | `m + f(q(x))`, covariance `s^2 g(abs(q - q')^2 / l^2)`, RBF or Matern-5/2 |
| random Fourier features | `RandomFourierRegression` | `a sum_k w_k sqrt(2/K) cos(W_k q(x) / l + b_k)` |
| splines and products | `SplineRegression` | all products of cubic B-splines of up to three changing coordinates; of more, `sum_i s_i(q_i) + sum_(i<j) c_ij q_i q_j` |
| last-layer correction | `LastLayerCorrection` | `dw^T h(x)`, `h` a frozen layer of a network |

**The process.**  Energy and gradient at `M` structures have the covariance

    K = [ k          dk/dx'       ]
        [ dk/dx      d2k/dx dx'   ]

of side `M (1 + D)`, factored by Cholesky, a structure more extending the factor.

**The linear models.**  With `Phi` the values and gradients of the `K` functions (rows) divided by their noise,

    A = Phi^T Phi + 1/a^2,   w = A^-1 Phi^T y,   var E(x) = phi(x)^T A^-1 phi(x)
    F(x) = F_low(x) - J^T w,   H(x) = H_low(x) + sum_k w_k d2 phi_k / dx2,   J = d phi / dx.

The last sum has the curvature of the coordinates in it, `sum_q (dE/dq) d2q/dx2`, for inverse distances.

A structure is `1 + D` changes of rank one.  They are worked into the Cholesky factor of `A` by orthogonal
rotations, `O((1 + D) K^2)`, and `A` is not formed.  This is the Sherman-Morrison update in another
form, chosen for its accuracy at the noise used, 1e-4 eV and 1e-3 eV/A.  Largest relative difference of the weights:

| Noise of a force, eV/A | Condition number of `A` | update - `np.linalg.solve` | update - least squares | `np.linalg.solve` - least squares |
|---|---|---|---|---|
| 0.03 | 1e6 | 2e-13 to 7e-12 | 1e-14 to 4e-14 | 2e-13 to 7e-12 |
| 0.001 | 1e11 | 8e-11 to 3e-7 | 2e-13 to 3e-11 | 8e-11 to 3e-7 |

At the second noise it is the whole solve that is wrong in the eighth digit.  The asked 1e-10 against it is therefore
tested at the first, and against least squares, which does not form `A`, at the second.

What `K` functions cannot follow has nowhere to go but into the noise.  A common factor on the noise, the
*misfit*, is found with the amplitude `a` by the marginal likelihood.  It is 1 where the functions are enough,
and the tables give it as the sign that they are not.

## 2. Searches

`surrogate_saddle_search(..., model=...)` takes any of the models.  Both searches asked for were there:

- **band**: a climbing-image band relaxed on the surrogate, no evaluation, until an image is about to go farther
  than 0.5 A from every evaluated structure; then **one** image is evaluated.
- **hybrid**: the band, then rational-function steps on the analytic Hessian of the surrogate from its top.

Forces of the band, its climbing image, FIRE and the steps to the saddle are those of `srxnkit.paths` and
`srxnkit.saddles`.  Their outer loops are not, since neither stops where the surrogate stops being known.
A saddle counts when the true force is below 0.01 eV/A on every atom, the true Hessian has one negative
curvature, its stationary point is within 0.1 A and the energy is above both ends.

## 3. What was asked and what was done otherwise

| Asked | Done | Why |
|---|---|---|
| a package `surrogates` | the layer `surrogate` that was there | one place for one thing |
| `derivative_gp.py` | the process that was there, its file renamed | the same |
| Sherman-Morrison or rank-one Cholesky | the second, by rotations, `1 + D` rows at once | accuracy, section 1 |
| 1e-10 against `np.linalg.solve` | at 0.03 eV/A; against least squares at 0.001 | section 1 |
| D = 10 | 10 coupled coordinates and 2 idle ones | an objective has `3 n` coordinates |
| a B-spline basis | all products for up to 3 coordinates, products of two above | 10 splines each for 30 coordinates are 10^30 products |
| a trained potential's last layer | 200 neurons fitted to energies of the cheap surface | no such potential was to be run |
| direct dimer and eigenvector searches | from the highest of the first images; the second also after a loose band | they need a start, and this is the cheapest fair one |
| `.venv` | the system's Python 3.11 | there is none |

## 4. How it was measured

    python examples/studies/saddle_search_cost/compare_ts_methods.py --group analytic coupled emt size --json FILE
    python examples/studies/saddle_search_cost/compare_ts_methods.py --group learning scaling
    python examples/studies/saddle_search_cost/compare_ts_methods.py --tables FILE

- **Surfaces**: Wolfe-Quapp (3 paths) and LEPS on a line (three coordinates, one of them a spring) and in space (9);
  a double well whose valley bends through 10, 30 and 60 coordinates, `E = 0.5 (s^2 - 1)^2 + sum_i k_i (y_i - c_i s^2)^2 / 2`,
  turned so that no coordinate is special, saddle at the origin; Cu and Pt adatoms on (100) by a hop and by an exchange, 10 free
  atoms, ASE EMT.
- **The same for all**: first images, five starts (the plain path and four random bows), 0.01 eV/A.  Calls include both
  ends.  A surrogate has 80 at most.
- **Success**: the method says so, the true Hessian has one negative curvature, and the known saddle is within 0.05 A on every
  atom.  Medians are over successes; errors are the largest.  The position error is the norm over all coordinates, for LEPS in space
  the largest error of a distance.
- **Order check**: `2 D` calls, for each method, in its own column.
- **Own time** is that of model and search with the cheap potential, without the true surface.  One thread; three processes at a
  time for the searches, one for section 7.  Seconds hold for this computer.
- **The cheap potential** of the last two surrogates is the same surface displaced and rippled, with other parameters, softer and out of place, or for
  the adatoms a Morse pair potential that was guessed.  Compare them with each other, not with models that have none.
- **Settings were chosen on Muller-Brown only**, so its table is no evidence.  One defect was found there and mended:
  splines are continued to structures beyond their knots (F123).  Nothing was changed after the other surfaces had been run.

## 5. Results

### 5.1 Analytic surfaces, 3 and 9 coordinates

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| WQ one step | CI-NEB | 5/5 | 0 | 345 (254-590) | 351 | 1.0 | 0.0030 | 2.6e-06 | 0.008 |
| WQ one step | dimer | 5/5 | 0 | 80 (44-86) | 86 | 4.3 | 0.0059 | 2.1e-05 | 0.002 |
| WQ one step | eigenvector | 5/5 | 0 | 17 (16-21) | 23 | 20.3 | 0.0023 | 4.5e-06 | 0.001 |
| WQ one step | band+eigenvector | 5/5 | 0 | 19 (17-115) | 25 | 18.2 | 0.0093 | 4.3e-05 | 0.001 |
| WQ one step | GP / band | 5/5 | 0 | 9 (7-10) | 15 | 38.3 | 0.0053 | 1.4e-05 | 0.054 |
| WQ one step | GP / hybrid | 5/5 | 0 | 9 (7-10) | 15 | 38.3 | 0.0054 | 1.4e-05 | 0.038 |
| WQ one step | Fourier / hybrid | 5/5 | 0 | 10 (9-10) | 16 | 34.5 | 0.0022 | 2.0e-06 | 0.066 |
| WQ one step | spline / hybrid | 5/5 | 0 | 14 (9-15) | 20 | 24.6 | 0.0069 | 2.3e-05 | 0.346 |
| WQ one step | Delta-GP / hybrid | 5/5 | 0 | 6 (6-7) | 12 | 57.5 | 0.0036 | 4.0e-06 | 0.026 |
| WQ one step | last layer / hybrid | 5/5 | 0 | 7 (6-8) | 13 | 49.3 | 0.0046 | 1.7e-05 | 0.189 |
| WQ two steps | CI-NEB | 5/5 | 0 | 513 (457-520) | 519 | 1.0 | 0.0056 | 2.6e-05 | 0.011 |
| WQ two steps | dimer | 4/5 | 1 | 103 (95-128) | 109 | 5.0 | 0.0071 | 2.5e-05 | 0.002 |
| WQ two steps | eigenvector | 5/5 | 0 | 36 (32-40) | 42 | 14.2 | 0.0037 | 1.1e-05 | 0.001 |
| WQ two steps | band+eigenvector | 5/5 | 0 | 56 (33-151) | 62 | 9.2 | 0.0062 | 2.5e-05 | 0.002 |
| WQ two steps | GP / band | 5/5 | 0 | 16 (15-17) | 22 | 32.1 | 0.0031 | 4.5e-06 | 0.106 |
| WQ two steps | GP / hybrid | 5/5 | 0 | 15 (15-16) | 21 | 34.2 | 0.0008 | 3.1e-07 | 0.090 |
| WQ two steps | Fourier / hybrid | 5/5 | 0 | 16 (15-16) | 22 | 32.1 | 0.0088 | 3.8e-05 | 0.146 |
| WQ two steps | spline / hybrid | 5/5 | 0 | 20 (16-22) | 26 | 25.6 | 0.0048 | 1.7e-05 | 1.732 |
| WQ two steps | Delta-GP / hybrid | 5/5 | 0 | 14 (14-15) | 20 | 36.6 | 0.0021 | 2.9e-06 | 0.101 |
| WQ two steps | last layer / hybrid | 5/5 | 0 | 14 (14-16) | 20 | 36.6 | 0.0033 | 4.3e-06 | 0.226 |
| WQ bowed right | CI-NEB | 5/5 | 0 | 408 (373-506) | 414 | 1.0 | 0.0027 | 3.2e-06 | 0.010 |
| WQ bowed right | dimer | 5/5 | 0 | 83 (77-86) | 89 | 4.9 | 0.0071 | 2.5e-05 | 0.002 |
| WQ bowed right | eigenvector | 5/5 | 0 | 20 (15-107) | 26 | 20.4 | 0.0062 | 7.5e-06 | 0.001 |
| WQ bowed right | band+eigenvector | 5/5 | 0 | 94 (80-150) | 100 | 4.3 | 0.0042 | 1.2e-05 | 0.002 |
| WQ bowed right | GP / band | 5/5 | 0 | 12 (11-13) | 18 | 34.0 | 0.0059 | 1.7e-05 | 0.061 |
| WQ bowed right | GP / hybrid | 5/5 | 0 | 12 (11-13) | 18 | 34.0 | 0.0028 | 5.1e-06 | 0.061 |
| WQ bowed right | Fourier / hybrid | 5/5 | 0 | 12 (11-13) | 18 | 34.0 | 0.0060 | 1.8e-05 | 0.090 |
| WQ bowed right | spline / hybrid | 5/5 | 0 | 17 (13-18) | 23 | 24.0 | 0.0064 | 2.4e-05 | 1.374 |
| WQ bowed right | Delta-GP / hybrid | 5/5 | 0 | 10 (9-11) | 16 | 40.8 | 0.0030 | 5.0e-06 | 0.045 |
| WQ bowed right | last layer / hybrid | 5/5 | 0 | 10 (9-11) | 16 | 40.8 | 0.0073 | 2.3e-05 | 0.187 |
| LEPS line | CI-NEB | 5/5 | 0 | 940 (870-1290) | 946 | 1.0 | 0.0008 | 2.0e-06 | 0.024 |
| LEPS line | dimer | 5/5 | 0 | 149 (118-168) | 155 | 6.3 | 0.0073 | 2.3e-05 | 0.003 |
| LEPS line | eigenvector | 5/5 | 0 | 60 (57-60) | 66 | 15.7 | 0.0013 | 4.1e-06 | 0.003 |
| LEPS line | band+eigenvector | 5/5 | 0 | 221 (185-368) | 227 | 4.3 | 0.0005 | 4.6e-07 | 0.005 |
| LEPS line | GP / band | 5/5 | 0 | 29 (28-31) | 35 | 32.4 | 0.0037 | 7.2e-06 | 0.183 |
| LEPS line | GP / hybrid | 5/5 | 0 | 29 (28-30) | 35 | 32.4 | 0.0043 | 6.7e-06 | 0.152 |
| LEPS line | Fourier / hybrid | 2/5 | 0 | 42 (41-42) | 48 | 22.7 | 0.0026 | 6.3e-06 | 0.351 |
| LEPS line | spline / hybrid | 5/5 | 0 | 30 (29-37) | 36 | 31.3 | 0.0028 | 3.6e-06 | 2.212 |
| LEPS line | Delta-GP / hybrid | 5/5 | 0 | 26 (23-29) | 32 | 36.2 | 0.0011 | 1.2e-06 | 0.152 |
| LEPS line | last layer / hybrid | 5/5 | 0 | 25 (23-28) | 31 | 37.6 | 0.0019 | 6.4e-06 | 0.264 |
| LEPS space | CI-NEB | 1/5 | 0 | 11482 (11482-11482) | 11490 | 1.0 | 0.0011 | 7.0e-07 | 1.326 |
| LEPS space | dimer | 5/5 | 0 | 129 (100-161) | 137 | 89.0 | 0.0010 | 3.8e-05 | 0.024 |
| LEPS space | eigenvector | 5/5 | 0 | 56 (54-72) | 64 | 205.0 | 0.0005 | 2.4e-06 | 0.010 |
| LEPS space | band+eigenvector | 5/5 | 0 | 448 (315-464) | 456 | 25.6 | 0.0007 | 1.0e-06 | 0.048 |
| LEPS space | GP / band | 2/5 | 0 | 22 (20-25) | 30 | 510.3 | 0.0003 | 1.8e-07 | 0.854 |
| LEPS space | GP / hybrid | 5/5 | 0 | 19 (17-24) | 27 | 604.3 | 0.0002 | 1.1e-07 | 0.444 |
| LEPS space | Fourier / hybrid | 5/5 | 0 | 28 (19-33) | 36 | 410.1 | 0.0010 | 5.9e-07 | 1.215 |
| LEPS space | spline / hybrid | 5/5 | 0 | 31 (30-44) | 39 | 370.4 | 0.0009 | 1.5e-06 | 2.512 |
| LEPS space | Delta-GP / hybrid | 5/5 | 0 | 16 (15-20) | 24 | 717.6 | 0.0003 | 2.4e-07 | 1.212 |
| LEPS space | last layer / hybrid | 5/5 | 0 | 16 (15-24) | 24 | 717.6 | 0.0004 | 2.7e-07 | 1.011 |

CI-NEB converged from one start of five for LEPS in space, so its ratio there says little.  It also converges every
image, the others one point.

### 5.2 A valley through 10, 30 and 60 coordinates

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| coupled 10 | CI-NEB | 5/5 | 0 | 303 (275-331) | 327 | 1.0 | 0.0077 | 3.9e-05 | 0.007 |
| coupled 10 | dimer | 5/5 | 0 | 139 (136-178) | 163 | 2.2 | 0.0097 | 7.4e-05 | 0.003 |
| coupled 10 | eigenvector | 5/5 | 0 | 38 (38-41) | 62 | 8.0 | 0.0078 | 2.2e-05 | 0.001 |
| coupled 10 | band+eigenvector | 5/5 | 0 | 134 (127-141) | 158 | 2.3 | 0.0019 | 2.5e-06 | 0.003 |
| coupled 10 | GP / band | 5/5 | 0 | 10 (9-11) | 34 | 30.3 | 0.0058 | 3.2e-05 | 0.436 |
| coupled 10 | GP / hybrid | 5/5 | 0 | 10 (9-11) | 34 | 30.3 | 0.0060 | 3.4e-05 | 0.085 |
| coupled 10 | Fourier / hybrid | 5/5 | 0 | 14 (12-15) | 38 | 21.6 | 0.0100 | 5.3e-05 | 0.240 |
| coupled 10 | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| coupled 10 | Delta-GP / hybrid | 5/5 | 0 | 6 (6-6) | 30 | 50.5 | 0.0035 | 1.5e-05 | 0.038 |
| coupled 10 | last layer / hybrid | 5/5 | 0 | 8 (7-8) | 32 | 37.9 | 0.0084 | 3.8e-05 | 0.216 |
| coupled 30 | CI-NEB | 5/5 | 0 | 289 (282-289) | 349 | 1.0 | 0.0104 | 6.5e-05 | 0.007 |
| coupled 30 | dimer | 5/5 | 0 | 155 (152-169) | 215 | 1.9 | 0.0095 | 6.7e-05 | 0.003 |
| coupled 30 | eigenvector | 5/5 | 0 | 75 (74-78) | 135 | 3.9 | 0.0075 | 5.4e-05 | 0.002 |
| coupled 30 | band+eigenvector | 5/5 | 0 | 169 (114-176) | 229 | 1.7 | 0.0124 | 1.0e-04 | 0.004 |
| coupled 30 | GP / band | 5/5 | 0 | 11 (11-12) | 71 | 26.3 | 0.0047 | 3.0e-05 | 0.455 |
| coupled 30 | GP / hybrid | 5/5 | 0 | 11 (11-12) | 71 | 26.3 | 0.0038 | 2.6e-05 | 0.449 |
| coupled 30 | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| coupled 30 | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| coupled 30 | Delta-GP / hybrid | 5/5 | 0 | 5 (5-6) | 65 | 57.8 | 0.0060 | 3.1e-05 | 0.050 |
| coupled 30 | last layer / hybrid | 5/5 | 0 | 9 (7-11) | 69 | 32.1 | 0.0091 | 8.9e-05 | 0.297 |
| coupled 60 | CI-NEB | 5/5 | 0 | 282 (268-324) | 402 | 1.0 | 0.0148 | 1.6e-04 | 0.007 |
| coupled 60 | dimer | 5/5 | 0 | 140 (136-142) | 260 | 2.0 | 0.0197 | 2.5e-04 | 0.003 |
| coupled 60 | eigenvector | 5/5 | 0 | 134 (133-134) | 254 | 2.1 | 0.0126 | 1.5e-04 | 0.003 |
| coupled 60 | band+eigenvector | 5/5 | 0 | 222 (167-229) | 342 | 1.3 | 0.0170 | 2.3e-04 | 0.004 |
| coupled 60 | GP / band | 5/5 | 0 | 11 (11-12) | 131 | 25.6 | 0.0063 | 5.5e-05 | 2.311 |
| coupled 60 | GP / hybrid | 5/5 | 0 | 11 (11-12) | 131 | 25.6 | 0.0053 | 3.7e-05 | 2.422 |
| coupled 60 | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| coupled 60 | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| coupled 60 | Delta-GP / hybrid | 5/5 | 0 | 5 (5-5) | 125 | 56.4 | 0.0060 | 3.8e-05 | 0.118 |
| coupled 60 | last layer / hybrid | 1/5 | 0 | 38 (38-38) | 158 | 7.4 | 0.0115 | 1.1e-04 | 0.669 |

### 5.3 Metal adatoms, EMT, 30 coordinates

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| Cu hop | CI-NEB | 5/5 | 0 | 247 (187-267) | 307 | 1.0 | 0.0115 | 5.5e-05 | 0.009 |
| Cu hop | dimer | 5/5 | 0 | 163 (160-200) | 223 | 1.5 | 0.0090 | 2.6e-05 | 0.007 |
| Cu hop | eigenvector | 5/5 | 0 | 133 (74-142) | 193 | 1.9 | 0.0088 | 2.1e-05 | 0.004 |
| Cu hop | band+eigenvector | 5/5 | 0 | 120 (115-154) | 180 | 2.1 | 0.0034 | 2.6e-05 | 0.004 |
| Cu hop | GP / band | 5/5 | 0 | 17 (15-18) | 77 | 14.5 | 0.0065 | 2.9e-05 | 1.614 |
| Cu hop | GP / hybrid | 5/5 | 0 | 17 (15-18) | 77 | 14.5 | 0.0066 | 3.2e-05 | 1.546 |
| Cu hop | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | Delta-GP / hybrid | 5/5 | 0 | 8 (8-10) | 68 | 30.9 | 0.0094 | 3.9e-05 | 0.165 |
| Cu hop | last layer / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt hop | CI-NEB | 5/5 | 0 | 252 (207-372) | 312 | 1.0 | 0.0143 | 6.4e-05 | 0.010 |
| Pt hop | dimer | 5/5 | 0 | 187 (89-218) | 247 | 1.3 | 0.0132 | 3.9e-05 | 0.007 |
| Pt hop | eigenvector | 5/5 | 0 | 144 (136-160) | 204 | 1.8 | 0.0046 | 3.7e-05 | 0.005 |
| Pt hop | band+eigenvector | 5/5 | 0 | 190 (135-210) | 250 | 1.3 | 0.0016 | 6.3e-07 | 0.006 |
| Pt hop | GP / band | 5/5 | 0 | 29 (21-52) | 89 | 8.7 | 0.0062 | 4.0e-05 | 5.267 |
| Pt hop | GP / hybrid | 5/5 | 0 | 23 (22-25) | 83 | 11.0 | 0.0039 | 2.6e-05 | 3.343 |
| Pt hop | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt hop | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt hop | Delta-GP / hybrid | 5/5 | 0 | 11 (10-15) | 71 | 22.9 | 0.0052 | 2.6e-05 | 0.439 |
| Pt hop | last layer / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Cu exchange | CI-NEB | 5/5 | 0 | 242 (232-317) | 302 | 1.0 | 0.0180 | 9.5e-05 | 0.009 |
| Cu exchange | dimer | 5/5 | 0 | 171 (141-184) | 231 | 1.4 | 0.0145 | 1.0e-04 | 0.007 |
| Cu exchange | eigenvector | 5/5 | 0 | 80 (70-145) | 140 | 3.0 | 0.0044 | 2.3e-05 | 0.004 |
| Cu exchange | band+eigenvector | 5/5 | 0 | 125 (110-135) | 185 | 1.9 | 0.0013 | 2.2e-06 | 0.004 |
| Cu exchange | GP / band | 4/5 | 0 | 20 (20-22) | 80 | 11.8 | 0.0080 | 2.7e-05 | 1.941 |
| Cu exchange | GP / hybrid | 4/5 | 0 | 20 (18-23) | 80 | 12.4 | 0.0148 | 5.8e-05 | 1.843 |
| Cu exchange | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Cu exchange | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Cu exchange | Delta-GP / hybrid | 5/5 | 0 | 12 (11-13) | 72 | 20.2 | 0.0078 | 2.3e-05 | 0.609 |
| Cu exchange | last layer / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt exchange | CI-NEB | 5/5 | 0 | 227 (212-302) | 287 | 1.0 | 0.0185 | 8.6e-05 | 0.009 |
| Pt exchange | dimer | 5/5 | 0 | 184 (160-216) | 244 | 1.2 | 0.0170 | 8.1e-05 | 0.007 |
| Pt exchange | eigenvector | 5/5 | 0 | 141 (71-145) | 201 | 1.6 | 0.0032 | 1.2e-05 | 0.005 |
| Pt exchange | band+eigenvector | 5/5 | 0 | 121 (120-135) | 181 | 1.9 | 0.0050 | 5.9e-06 | 0.004 |
| Pt exchange | GP / band | 4/5 | 0 | 32 (26-39) | 92 | 7.1 | 0.0095 | 3.9e-05 | 5.359 |
| Pt exchange | GP / hybrid | 5/5 | 0 | 26 (23-39) | 86 | 8.7 | 0.0127 | 1.1e-04 | 3.093 |
| Pt exchange | Fourier / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt exchange | spline / hybrid | 0/5 | 0 | - | - | - | - | - | - |
| Pt exchange | Delta-GP / hybrid | 5/5 | 0 | 13 (12-13) | 73 | 17.5 | 0.0069 | 3.0e-05 | 0.517 |
| Pt exchange | last layer / hybrid | 0/5 | 0 | - | - | - | - | - | - |

### 5.4 How many functions a linear model needs

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| WQ one step | Fourier / hybrid, 150 | 5/5 | 0 | 9 (9-10) | 15 | - | 0.0038 | 1.0e-05 | 0.028 |
| WQ one step | Fourier / hybrid, 300 | 5/5 | 0 | 10 (9-11) | 16 | - | 0.0065 | 1.9e-05 | 0.036 |
| WQ one step | Fourier / hybrid, 1200 | 5/5 | 0 | 9 (8-9) | 15 | - | 0.0063 | 8.9e-06 | 0.451 |
| WQ one step | Fourier / hybrid, 2400 | 5/5 | 0 | 8 (8-10) | 14 | - | 0.0054 | 2.2e-05 | 1.508 |
| WQ one step | last layer / hybrid, 50 | 5/5 | 0 | 6 (6-7) | 12 | - | 0.0057 | 1.7e-05 | 0.066 |
| WQ one step | last layer / hybrid, 800 | 5/5 | 0 | 6 (6-8) | 12 | - | 0.0079 | 3.2e-05 | 0.971 |
| coupled 10 | Fourier / hybrid, 150 | 0/5 | 0 | - | - | - | - | - | - |
| coupled 10 | Fourier / hybrid, 300 | 1/5 | 0 | 26 (26-26) | 50 | - | 0.0063 | 3.1e-05 | 0.353 |
| coupled 10 | Fourier / hybrid, 1200 | 5/5 | 0 | 12 (11-12) | 36 | - | 0.0124 | 8.1e-05 | 0.692 |
| coupled 10 | Fourier / hybrid, 2400 | 5/5 | 0 | 12 (11-12) | 36 | - | 0.0090 | 5.0e-05 | 2.330 |
| coupled 10 | last layer / hybrid, 50 | 0/5 | 0 | - | - | - | - | - | - |
| coupled 10 | last layer / hybrid, 800 | 5/5 | 0 | 7 (6-7) | 31 | - | 0.0056 | 2.9e-05 | 0.912 |
| coupled 30 | Fourier / hybrid, 150 | 0/5 | 0 | - | - | - | - | - | - |
| coupled 30 | Fourier / hybrid, 300 | 0/5 | 0 | - | - | - | - | - | - |
| coupled 30 | Fourier / hybrid, 1200 | 4/5 | 0 | 16 (16-16) | 76 | - | 0.0078 | 5.0e-05 | 1.867 |
| coupled 30 | Fourier / hybrid, 2400 | 5/5 | 0 | 14 (13-14) | 74 | - | 0.0103 | 7.3e-05 | 3.739 |
| coupled 30 | last layer / hybrid, 50 | 0/5 | 0 | - | - | - | - | - | - |
| coupled 30 | last layer / hybrid, 800 | 5/5 | 0 | 6 (6-7) | 66 | - | 0.0051 | 2.1e-05 | 1.223 |

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| Cu hop | Fourier / hybrid, 150 | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | Fourier / hybrid, 300 | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | Fourier / hybrid, 1200 | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | Fourier / hybrid, 2400 | 3/5 | 0 | 23 (19-27) | 83 | - | 0.0093 | 5.9e-05 | 6.785 |
| Cu hop | last layer / hybrid, 50 | 0/5 | 0 | - | - | - | - | - | - |
| Cu hop | last layer / hybrid, 800 | 4/5 | 0 | 18 (14-21) | 78 | - | 0.0107 | 5.4e-05 | 1.796 |

### 5.5 Muller-Brown, where the settings were chosen

| Case | Method | Found | Wrong claims | Calls (range) | + order check | CI-NEB / this | Position error, A | Barrier error, eV | Own time, s |
|---|---|---|---|---|---|---|---|---|---|
| MB one step | CI-NEB | 5/5 | 0 | 639 (429-653) | 645 | 1.0 | 0.0026 | 3.4e-06 | 0.014 |
| MB one step | dimer | 5/5 | 0 | 130 (102-167) | 136 | 4.9 | 0.0095 | 4.5e-05 | 0.003 |
| MB one step | eigenvector | 5/5 | 0 | 35 (32-40) | 41 | 18.3 | 0.0010 | 1.1e-06 | 0.002 |
| MB one step | band+eigenvector | 5/5 | 0 | 151 (122-207) | 157 | 4.2 | 0.0016 | 6.7e-07 | 0.004 |
| MB one step | GP / band | 5/5 | 0 | 12 (9-12) | 18 | 53.2 | 0.0023 | 3.5e-06 | 0.431 |
| MB one step | GP / hybrid | 5/5 | 0 | 12 (9-12) | 18 | 53.2 | 0.0018 | 2.4e-06 | 0.109 |
| MB one step | Fourier / hybrid | 5/5 | 0 | 15 (9-60) | 21 | 42.6 | 0.0023 | 2.3e-06 | 0.236 |
| MB one step | spline / hybrid | 5/5 | 0 | 13 (11-14) | 19 | 49.2 | 0.0025 | 5.5e-06 | 0.314 |
| MB one step | Delta-GP / hybrid | 5/5 | 0 | 10 (9-11) | 16 | 63.9 | 0.0010 | 8.5e-08 | 0.109 |
| MB one step | last layer / hybrid | 5/5 | 0 | 11 (10-12) | 17 | 58.1 | 0.0082 | 3.5e-05 | 0.265 |
| MB two steps | CI-NEB | 5/5 | 0 | 597 (464-716) | 603 | 1.0 | 0.0020 | 1.1e-06 | 0.014 |
| MB two steps | dimer | 5/5 | 0 | 116 (109-189) | 122 | 5.1 | 0.0066 | 2.2e-05 | 0.003 |
| MB two steps | eigenvector | 5/5 | 0 | 31 (29-40) | 37 | 19.3 | 0.0056 | 1.7e-05 | 0.001 |
| MB two steps | band+eigenvector | 5/5 | 0 | 195 (129-219) | 201 | 3.1 | 0.0015 | 1.8e-06 | 0.006 |
| MB two steps | GP / band | 5/5 | 0 | 14 (10-15) | 20 | 42.6 | 0.0076 | 3.0e-05 | 0.154 |
| MB two steps | GP / hybrid | 5/5 | 0 | 14 (10-14) | 20 | 42.6 | 0.0014 | 5.2e-07 | 0.121 |
| MB two steps | Fourier / hybrid | 5/5 | 0 | 12 (11-17) | 18 | 49.8 | 0.0012 | 1.7e-06 | 0.175 |
| MB two steps | spline / hybrid | 5/5 | 0 | 15 (11-26) | 21 | 39.8 | 0.0033 | 5.0e-06 | 0.700 |
| MB two steps | Delta-GP / hybrid | 5/5 | 0 | 12 (10-13) | 18 | 49.8 | 0.0005 | 9.2e-08 | 0.125 |
| MB two steps | last layer / hybrid | 5/5 | 0 | 13 (12-17) | 19 | 45.9 | 0.0068 | 2.4e-05 | 0.249 |

## 6. When each pays

`T = N t + t_own`, for an evaluation of `t` = 1 ms (EMT), 1 s (a machine-learned potential) and 300 s (density-functional
theory).  Only methods that found the saddle from all five starts.  The order check adds the same `2 D t` to each and changes no order.

| Case | Least time at 0.001 s a call, s | Least time at 1 s a call, s | Least time at 300 s a call, s | No other better in both (calls, own time) | Cost of a call where neighbors on that list are level, ms |
|---|---|---|---|---|---|
| WQ one step | eigenvector 0.0176; then band+eigenvector 0.0198 | Delta-GP / hybrid 6.03; then last layer / hybrid 7.19 | Delta-GP / hybrid 1.8e+03; then last layer / hybrid 2.1e+03 | Delta-GP / hybrid (6, 0.026 s), eigenvector (17, 0.00057 s) | 2.34 |
| WQ two steps | eigenvector 0.0374; then band+eigenvector 0.0581 | Delta-GP / hybrid 14.1; then last layer / hybrid 14.2 | Delta-GP / hybrid 4.2e+03; then last layer / hybrid 4.2e+03 | Delta-GP / hybrid (14, 0.1 s), GP / hybrid (15, 0.09 s), eigenvector (36, 0.0014 s) | 10.9, 4.21 |
| WQ bowed right | eigenvector 0.0207; then Delta-GP / hybrid 0.0546 | Delta-GP / hybrid 10; then last layer / hybrid 10.2 | Delta-GP / hybrid 3e+03; then last layer / hybrid 3e+03 | Delta-GP / hybrid (10, 0.045 s), eigenvector (20, 0.00071 s) | 4.39 |
| LEPS line | eigenvector 0.0626; then dimer 0.152 | last layer / hybrid 25.3; then Delta-GP / hybrid 26.2 | last layer / hybrid 7.5e+03; then Delta-GP / hybrid 7.8e+03 | last layer / hybrid (25, 0.26 s), Delta-GP / hybrid (26, 0.15 s), GP / hybrid (29, 0.15 s), eigenvector (60, 0.0026 s) | 112, 0.012, 4.82 |
| LEPS space | eigenvector 0.0661; then dimer 0.153 | last layer / hybrid 17; then Delta-GP / hybrid 17.2 | last layer / hybrid 4.8e+03; then Delta-GP / hybrid 4.8e+03 | last layer / hybrid (16, 1 s), GP / hybrid (19, 0.44 s), eigenvector (56, 0.01 s) | 189, 11.7 |
| coupled 10 | eigenvector 0.0389; then Delta-GP / hybrid 0.0438 | Delta-GP / hybrid 6.04; then last layer / hybrid 8.22 | Delta-GP / hybrid 1.8e+03; then last layer / hybrid 2.4e+03 | Delta-GP / hybrid (6, 0.038 s), eigenvector (38, 0.00095 s) | 1.15 |
| coupled 30 | Delta-GP / hybrid 0.0552; then eigenvector 0.0767 | Delta-GP / hybrid 5.05; then last layer / hybrid 9.3 | Delta-GP / hybrid 1.5e+03; then last layer / hybrid 2.7e+03 | Delta-GP / hybrid (5, 0.05 s), eigenvector (75, 0.0017 s) | 0.692 |
| coupled 60 | Delta-GP / hybrid 0.123; then eigenvector 0.137 | Delta-GP / hybrid 5.12; then GP / band 13.3 | Delta-GP / hybrid 1.5e+03; then GP / band 3.3e+03 | Delta-GP / hybrid (5, 0.12 s), eigenvector (134, 0.0032 s) | 0.889 |
| Cu hop | band+eigenvector 0.124; then eigenvector 0.137 | Delta-GP / hybrid 8.17; then GP / hybrid 18.5 | Delta-GP / hybrid 2.4e+03; then GP / hybrid 5.1e+03 | Delta-GP / hybrid (8, 0.17 s), band+eigenvector (120, 0.0038 s) | 1.44 |
| Pt hop | eigenvector 0.149; then dimer 0.194 | Delta-GP / hybrid 11.4; then GP / hybrid 26.3 | Delta-GP / hybrid 3.3e+03; then GP / hybrid 6.9e+03 | Delta-GP / hybrid (11, 0.44 s), eigenvector (144, 0.0051 s) | 3.27 |
| Cu exchange | eigenvector 0.0836; then band+eigenvector 0.129 | Delta-GP / hybrid 12.6; then eigenvector 80 | Delta-GP / hybrid 3.6e+03; then eigenvector 2.4e+04 | Delta-GP / hybrid (12, 0.61 s), eigenvector (80, 0.0036 s) | 8.91 |
| Pt exchange | band+eigenvector 0.125; then eigenvector 0.146 | Delta-GP / hybrid 13.5; then GP / hybrid 29.1 | Delta-GP / hybrid 3.9e+03; then GP / hybrid 7.8e+03 | Delta-GP / hybrid (13, 0.52 s), band+eigenvector (121, 0.0037 s) | 4.75 |

By coordinates, without a cheap potential, on the valley of 5.2 (the process against eigenvector following):

| Coordinates | 1 ms, s | 1 s, s | 300 s, h | Level at |
|---|---|---|---|---|
| 10 | 0.09 : 0.04 | 10 : 38 | 0.83 : 3.17 | 3 ms |
| 30 | 0.46 : 0.08 | 11 : 75 | 0.92 : 6.25 | 7 ms |
| 60 | 2.43 : 0.14 | 13 : 134 | 0.92 : 11.17 | 20 ms |

- **1 ms**: direct eigenvector following, or a loose band before it; the overhead of a surrogate is more than the search.
  The process on a cheap potential is as fast on the valley of 30 and 60 coordinates, where that potential costs nothing.
- **1 s and more**: the process.  Its seconds are gone in the first few evaluations saved.
- **300 s**: only the number of evaluations counts.  With 10 free atoms the order check, 60 calls, is then most of the bill,
  whatever the search.

## 7. Cost and accuracy of the models alone

| Step | Gaussian process | Linear, `K` functions |
|---|---|---|
| one structure more | `O(M^2 D^3)` | `O(D K^2)` |
| hyperparameters | `O(M^3 D^3)`, tens of times | `O(M D K min(M D, K))`, once for each length tried |
| energy and forces | `O(M D)` | `O(K D)` |
| variance of energy and forces | `O(M^2 D^3)` | `O(D K^2)` |
| Hessian | `O(M D^2)` | `O(K D^2)` |
| memory | `O(M^2 D^2)` | `O(K^2)`, and `O(M D K)` for the hyperparameters |

| D | Model | Unknowns | Structures | One structure more, ms | Energy and forces of 7, ms | Prediction with variances and Hessian, ms | Hyperparameters, ms |
|---|---|---|---|---|---|---|---|
| 10 | GP | 65 | 5 | 0.369 | 0.0254 | 0.177 | 173 |
| 10 | GP | 130 | 10 | 0.381 | 0.0269 | 0.206 | 11.7 |
| 10 | GP | 260 | 20 | 0.601 | 0.0279 | 0.291 | 32.5 |
| 10 | GP | 520 | 40 | 1.5 | 0.0323 | 0.394 | 179 |
| 10 | GP | 1040 | 80 | 8.32 | 0.0414 | 0.837 | 1.4e+03 |
| 10 | Fourier 600 | 600 | 5 | 1.51 | 0.102 | 0.58 | 9.69 |
| 10 | Fourier 600 | 600 | 10 | 1.9 | 0.103 | 0.579 | 16.5 |
| 10 | Fourier 600 | 600 | 20 | 1.72 | 0.102 | 0.583 | 32 |
| 10 | Fourier 600 | 600 | 40 | 2.13 | 0.104 | 0.609 | 131 |
| 10 | Fourier 600 | 600 | 80 | 2.43 | 0.106 | 0.565 | 257 |
| 10 | Fourier 2400 | 2400 | 5 | 32.5 | 0.481 | 18.7 | 95.2 |
| 10 | Fourier 2400 | 2400 | 10 | 32.6 | 0.48 | 19.2 | 106 |
| 10 | Fourier 2400 | 2400 | 20 | 33.1 | 0.496 | 19.4 | 193 |
| 10 | Fourier 2400 | 2400 | 40 | 33.7 | 0.473 | 19.6 | 411 |
| 10 | Fourier 2400 | 2400 | 80 | 34.4 | 0.477 | 18.9 | 1.06e+03 |
| 10 | spline | 184 | 5 | 0.451 | 0.2 | 0.389 | 1.39 |
| 10 | spline | 184 | 10 | 0.389 | 0.189 | 0.355 | 2.39 |
| 10 | spline | 184 | 20 | 0.422 | 0.189 | 0.351 | 2.92 |
| 10 | spline | 184 | 40 | 0.531 | 0.186 | 0.348 | 3.39 |
| 10 | spline | 184 | 80 | 0.684 | 0.188 | 0.36 | 4.66 |
| 10 | last layer 200 | 200 | 5 | 0.33 | 0.118 | 0.441 | 1.57 |
| 10 | last layer 200 | 200 | 10 | 0.373 | 0.116 | 0.469 | 2.98 |
| 10 | last layer 200 | 200 | 20 | 0.38 | 0.116 | 0.45 | 3.78 |
| 10 | last layer 200 | 200 | 40 | 0.494 | 0.114 | 0.44 | 4.63 |
| 10 | last layer 200 | 200 | 80 | 0.67 | 0.117 | 0.435 | 6.03 |
| 30 | GP | 155 | 5 | 0.504 | 0.0251 | 0.294 | 24.8 |
| 30 | GP | 310 | 10 | 0.946 | 0.0271 | 0.437 | 107 |
| 30 | GP | 620 | 20 | 3.26 | 0.0411 | 0.785 | 482 |
| 30 | GP | 1240 | 40 | 13.7 | 0.0413 | 1.95 | 2.6e+03 |
| 30 | GP | 2480 | 80 | 58.7 | 0.0647 | 8.41 | - |
| 30 | Fourier 600 | 600 | 5 | 1.83 | 0.114 | 0.788 | 27.9 |
| 30 | Fourier 600 | 600 | 10 | 2.04 | 0.119 | 1.16 | 80.5 |
| 30 | Fourier 600 | 600 | 20 | 2.29 | 0.122 | 0.793 | 200 |
| 30 | Fourier 600 | 600 | 40 | 2.81 | 0.119 | 1.18 | 207 |
| 30 | Fourier 600 | 600 | 80 | 4.91 | 0.363 | 1.47 | 276 |
| 30 | Fourier 2400 | 2400 | 5 | 37.8 | 0.524 | 22 | 154 |
| 30 | Fourier 2400 | 2400 | 10 | 38.1 | 0.524 | 21.6 | 254 |
| 30 | Fourier 2400 | 2400 | 20 | 38.8 | 0.529 | 22.1 | 439 |
| 30 | Fourier 2400 | 2400 | 40 | 40.8 | 0.8 | 22.2 | 1.32e+03 |
| 30 | Fourier 2400 | 2400 | 80 | 46 | 0.672 | 21.9 | 6.8e+03 |
| 30 | spline | 721 | 5 | 2.74 | 0.442 | 1.31 | 12.9 |
| 30 | spline | 721 | 10 | 3.41 | 0.447 | 1.49 | 25.1 |
| 30 | spline | 721 | 20 | 4.46 | 0.445 | 1.3 | 73.4 |
| 30 | spline | 721 | 40 | 3.75 | 0.439 | 1.32 | 87.8 |
| 30 | spline | 721 | 80 | 6.14 | 0.492 | 2.05 | 131 |
| 30 | last layer 200 | 200 | 5 | 0.401 | 0.125 | 0.907 | 4.39 |
| 30 | last layer 200 | 200 | 10 | 0.478 | 0.125 | 0.879 | 5.41 |
| 30 | last layer 200 | 200 | 20 | 0.475 | 0.12 | 0.895 | 5.14 |
| 30 | last layer 200 | 200 | 40 | 0.604 | 0.119 | 0.895 | 6.94 |
| 30 | last layer 200 | 200 | 80 | 1.26 | 0.123 | 0.899 | 12.7 |
| 60 | GP | 305 | 5 | 1.75 | 0.0274 | 0.827 | 157 |
| 60 | GP | 610 | 10 | 4.77 | 0.0329 | 1.84 | 476 |
| 60 | GP | 1220 | 20 | 16.5 | 0.135 | 5.59 | 3.19e+03 |
| 60 | GP | 2440 | 40 | 64.6 | 0.0604 | 14.3 | - |
| 60 | GP | 4880 | 80 | 311 | 0.079 | 43.5 | - |
| 60 | Fourier 600 | 600 | 5 | 2.91 | 0.152 | 1.27 | 129 |
| 60 | Fourier 600 | 600 | 10 | 2.77 | 0.143 | 1.25 | 210 |
| 60 | Fourier 600 | 600 | 20 | 3.55 | 0.144 | 1.32 | 274 |
| 60 | Fourier 600 | 600 | 40 | 4.43 | 0.142 | 1.32 | 354 |
| 60 | Fourier 600 | 600 | 80 | 6.53 | 0.139 | 1.65 | 515 |
| 60 | Fourier 2400 | 2400 | 5 | 45 | 0.66 | 26.8 | 297 |
| 60 | Fourier 2400 | 2400 | 10 | 46 | 0.698 | 25.5 | 618 |
| 60 | Fourier 2400 | 2400 | 20 | 52.9 | 0.67 | 27.3 | 1.49e+03 |
| 60 | Fourier 2400 | 2400 | 40 | 49.2 | 0.711 | 25.4 | 5.46e+03 |
| 60 | Fourier 2400 | 2400 | 80 | 55.4 | 0.679 | 25.1 | 6.81e+03 |
| 60 | spline | 2325 | 5 | 42.4 | 1.05 | 30.4 | 209 |
| 60 | spline | 2325 | 10 | 44.8 | 1.01 | 27.6 | 297 |
| 60 | spline | 2325 | 20 | 47.8 | 1.69 | 28.1 | 685 |
| 60 | spline | 2325 | 40 | 49.2 | 0.982 | 26.3 | 2e+03 |
| 60 | spline | 2325 | 80 | 53.3 | 1.01 | 26.4 | 2.8e+03 |
| 60 | last layer 200 | 200 | 5 | 0.482 | 0.139 | 1.74 | 4.18 |
| 60 | last layer 200 | 200 | 10 | 0.501 | 0.14 | 1.73 | 5.22 |
| 60 | last layer 200 | 200 | 20 | 0.626 | 0.15 | 1.75 | 7.85 |
| 60 | last layer 200 | 200 | 40 | 1.22 | 0.136 | 1.73 | 12.8 |
| 60 | last layer 200 | 200 | 80 | 2.16 | 0.165 | 1.74 | 24 |

"Unknowns" are the rows of the matrix of the process and the functions of a linear model.  One structure more costs the process
more than 600 functions from about 50 structures in 10 coordinates, 15 in 30 and 7 in 60; more than 2400
functions beyond 80, from about 65 and from about 35.  In a search most of the time goes into the
hyperparameters, where the process loses earlier.  The first number of the table, 173 ms, includes loading a library.

Root mean square error of a force component, eV/A, on 50 structures near the path that were not learned (in brackets the misfit):

| D | Model | 5 structures: error (misfit) | 10 structures: error (misfit) | 20 structures: error (misfit) | 40 structures: error (misfit) |
|---|---|---|---|---|---|
| 10 | GP | 0.258 (1) | 0.146 (1) | 0.042 (1) | 0.0197 (1) |
| 10 | Fourier 600 | 0.259 (1) | 0.155 (68.1) | 0.0671 (31.6) | 0.0486 (21.5) |
| 10 | Fourier 2400 | 0.25 (1) | 0.134 (31.6) | 0.0533 (21.5) | 0.0231 (14.7) |
| 10 | spline | 0.383 (316) | 0.369 (316) | 0.288 (316) | 0.273 (316) |
| 10 | last layer 200 | 0.0388 (21.5) | 0.0334 (31.6) | 0.0266 (21.5) | 0.027 (21.5) |
| 30 | GP | 0.207 (1) | 0.153 (1) | 0.0796 (1) | 0.0474 (1) |
| 30 | Fourier 600 | 0.246 (1) | 0.211 (100) | 0.148 (100) | 0.137 (100) |
| 30 | Fourier 2400 | 0.214 (1) | 0.168 (1) | 0.0981 (21.5) | 0.0658 (31.6) |
| 30 | spline | 0.296 (215) | 0.266 (215) | 0.174 (147) | 0.181 (147) |
| 30 | last layer 200 | 0.0452 (46.4) | 0.0379 (46.4) | 0.0331 (31.6) | 0.0342 (46.4) |
| 60 | GP | 0.228 (1) | 0.165 (1) | 0.119 (1) | - |
| 60 | Fourier 600 | 0.302 (147) | 0.264 (215) | 0.238 (215) | 0.228 (215) |
| 60 | Fourier 2400 | 0.252 (1) | 0.205 (46.4) | 0.172 (68.1) | 0.146 (100) |
| 60 | spline | 0.305 (215) | 0.271 (215) | 0.217 (147) | 0.193 (147) |
| 60 | last layer 200 | 0.0596 (46.4) | 0.0514 (46.4) | 0.0482 (46.4) | 0.0488 (68.1) |

For equal structures 600 functions have 1 to 3 times the error of the process, 2400 up to 1.5 times.  The splines
improve slowly: `y s^2` is not among their products.  The last layer is best with few structures, since it starts from
the cheap potential, and stops improving at 200 neurons.

## 8. How searches fail

- **Too few functions.**  A structure brings `1 + D` numbers.  Six hundred functions are used up after 20 structures of 30 coordinates.
  Then no weights give all forces to 0.001 eV/A, the misfit grows to 100 to 2000, the surface is wrong at the very
  structures it was learned from, and the walk circles the saddle or leaves it.  The failures 0.03 to 0.1 A from the saddle are of this kind.
- **The wrong functions.**  More structures do not help the splines: a valley that bends across coordinates is not in the basis.
- **Just short of the limit.**  The last layer in 60 coordinates came within 0.005 to 0.007 A in four starts and stayed above 0.01 eV/A.
- **One process, one start** (Cu exchange, start 4, F121): an image strays to where atoms overlap, as in the
  earlier report.  With a cheap potential it does not.
- **LEPS on a line, Fourier features**, 3 of 5 starts: the walls of the surface in a model of one length scale; misfit 46 to 215.
- **Dimer**, Wolfe-Quapp in two steps, start 1: a point of order two, reported as converged.

What was not tried: weighting the structures near the saddle more, which may let a small model converge there.

All failures of the groups above:

- WQ two steps, start 1, dimer: 83 calls, order 2, 0.874 A off, converged True, misfit 1
- LEPS line, start 2, Fourier / hybrid: 63 calls, order 1, 0.002 A off, converged False, misfit 46.4 no saddle where the band led, four times
- LEPS line, start 3, Fourier / hybrid: 57 calls, order 1, 0.010 A off, converged False, misfit 100 no saddle where the band led, four times
- LEPS line, start 4, Fourier / hybrid: 65 calls, order 1, 0.015 A off, converged False, misfit 215 no saddle where the band led, four times
- LEPS space, start 0, CI-NEB: 14009 calls, order 1, 0.021 A off, converged False, misfit 1
- LEPS space, start 2, CI-NEB: 14009 calls, order 1, 0.028 A off, converged False, misfit 1
- LEPS space, start 3, CI-NEB: 14009 calls, order 1, 0.022 A off, converged False, misfit 1
- LEPS space, start 4, CI-NEB: 14009 calls, order 1, 0.020 A off, converged False, misfit 1
- LEPS space, start 1, GP / band: 80 calls, order 1, 0.068 A off, converged False, misfit 1 evaluation limit
- LEPS space, start 2, GP / band: 80 calls, order 3, 0.130 A off, converged False, misfit 1 evaluation limit
- LEPS space, start 3, GP / band: 80 calls, order 1, 0.005 A off, converged False, misfit 1 evaluation limit
- coupled 10, start 0, spline / hybrid: 80 calls, order 1, 0.191 A off, converged False, misfit 316 evaluation limit
- coupled 10, start 1, spline / hybrid: 80 calls, order 0, 4.608 A off, converged False, misfit 1e+03 evaluation limit
- coupled 10, start 2, spline / hybrid: 80 calls, order 0, 0.875 A off, converged False, misfit 1e+03 evaluation limit
- coupled 10, start 3, spline / hybrid: 80 calls, order 0, 2.388 A off, converged False, misfit 1.47e+03 evaluation limit
- coupled 10, start 4, spline / hybrid: 80 calls, order 0, 4.652 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 0, Fourier / hybrid: 80 calls, order 0, 0.773 A off, converged False, misfit 464 evaluation limit
- coupled 30, start 1, Fourier / hybrid: 80 calls, order 1, 0.194 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 2, Fourier / hybrid: 80 calls, order 0, 2.112 A off, converged False, misfit 681 evaluation limit
- coupled 30, start 3, Fourier / hybrid: 80 calls, order 0, 1.297 A off, converged False, misfit 681 evaluation limit
- coupled 30, start 4, Fourier / hybrid: 80 calls, order 0, 2.329 A off, converged False, misfit 316 evaluation limit
- coupled 30, start 0, spline / hybrid: 80 calls, order 0, 2.165 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 1, spline / hybrid: 80 calls, order 0, 0.654 A off, converged False, misfit 681 evaluation limit
- coupled 30, start 2, spline / hybrid: 80 calls, order 0, 0.972 A off, converged False, misfit 681 evaluation limit
- coupled 30, start 3, spline / hybrid: 80 calls, order 1, 1.314 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 4, spline / hybrid: 80 calls, order 1, 0.565 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 0, Fourier / hybrid: 80 calls, order 0, 3.571 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 1, Fourier / hybrid: 80 calls, order 0, 0.394 A off, converged False, misfit 1e+03 evaluation limit
- coupled 60, start 2, Fourier / hybrid: 80 calls, order 0, 0.429 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 3, Fourier / hybrid: 80 calls, order 1, 0.867 A off, converged False, misfit 1e+03 evaluation limit
- coupled 60, start 4, Fourier / hybrid: 80 calls, order 0, 3.923 A off, converged False, misfit 464 evaluation limit
- coupled 60, start 0, spline / hybrid: 80 calls, order 1, 1.780 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 1, spline / hybrid: 80 calls, order 0, 0.843 A off, converged False, misfit 464 evaluation limit
- coupled 60, start 2, spline / hybrid: 80 calls, order 0, 0.712 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 3, spline / hybrid: 80 calls, order 1, 0.679 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 4, spline / hybrid: 80 calls, order 1, 0.717 A off, converged False, misfit 681 evaluation limit
- coupled 60, start 0, last layer / hybrid: 42 calls, order 1, 0.007 A off, converged False, misfit 21.5 no saddle where the band led, four times
- coupled 60, start 1, last layer / hybrid: 41 calls, order 1, 0.007 A off, converged False, misfit 21.5 no saddle where the band led, four times
- coupled 60, start 2, last layer / hybrid: 39 calls, order 1, 0.005 A off, converged False, misfit 21.5 no saddle where the band led, four times
- coupled 60, start 3, last layer / hybrid: 41 calls, order 1, 0.005 A off, converged False, misfit 21.5 no saddle where the band led, four times
- Cu hop, start 0, Fourier / hybrid: 80 calls, order 1, 10.691 A off, converged False, misfit 1e+03 evaluation limit
- Cu hop, start 1, Fourier / hybrid: 80 calls, order 6, 3.937 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 2, Fourier / hybrid: 80 calls, order 1, 0.073 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 3, Fourier / hybrid: 80 calls, order 8, 2.874 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 4, Fourier / hybrid: 80 calls, order 2, 0.761 A off, converged False, misfit 316 evaluation limit
- Cu hop, start 0, spline / hybrid: 50 calls, order 1, 0.042 A off, converged False, misfit 215 no saddle where the band led, four times
- Cu hop, start 1, spline / hybrid: 72 calls, order 1, 0.042 A off, converged False, misfit 215 no saddle where the band led, four times
- Cu hop, start 2, spline / hybrid: 66 calls, order 1, 0.043 A off, converged False, misfit 215 no saddle where the band led, four times
- Cu hop, start 3, spline / hybrid: 57 calls, order 1, 0.053 A off, converged False, misfit 147 no saddle where the band led, four times
- Cu hop, start 4, spline / hybrid: 80 calls, order 1, 0.048 A off, converged False, misfit 316 evaluation limit
- Cu hop, start 0, last layer / hybrid: 80 calls, order 3, 1.465 A off, converged False, misfit 681 evaluation limit
- Cu hop, start 1, last layer / hybrid: 80 calls, order 0, 3.287 A off, converged False, misfit 681 evaluation limit
- Cu hop, start 2, last layer / hybrid: 80 calls, order 1, 0.081 A off, converged False, misfit 215 evaluation limit
- Cu hop, start 3, last layer / hybrid: 80 calls, order 1, 0.373 A off, converged False, misfit 681 evaluation limit
- Cu hop, start 4, last layer / hybrid: 80 calls, order 1, 0.208 A off, converged False, misfit 464 evaluation limit
- Pt hop, start 0, Fourier / hybrid: 80 calls, order 7, 7.710 A off, converged False, misfit 2.15e+03 evaluation limit
- Pt hop, start 1, Fourier / hybrid: 80 calls, order 1, 0.083 A off, converged False, misfit 1e+03 evaluation limit
- Pt hop, start 2, Fourier / hybrid: 80 calls, order 8, 2.132 A off, converged False, misfit 2.15e+03 evaluation limit
- Pt hop, start 3, Fourier / hybrid: 80 calls, order 3, 1.307 A off, converged False, misfit 1e+03 evaluation limit
- Pt hop, start 4, Fourier / hybrid: 80 calls, order 2, 1.551 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt hop, start 0, spline / hybrid: 80 calls, order 1, 0.176 A off, converged False, misfit 681 evaluation limit
- Pt hop, start 1, spline / hybrid: 80 calls, order 1, 0.162 A off, converged False, misfit 681 evaluation limit
- Pt hop, start 2, spline / hybrid: 80 calls, order 1, 0.200 A off, converged False, misfit 681 evaluation limit
- Pt hop, start 3, spline / hybrid: 63 calls, order 1, 0.076 A off, converged False, misfit 464 no saddle where the band led, four times
- Pt hop, start 4, spline / hybrid: 80 calls, order 1, 0.128 A off, converged False, misfit 681 evaluation limit
- Pt hop, start 0, last layer / hybrid: 80 calls, order 1, 0.073 A off, converged False, misfit 316 evaluation limit
- Pt hop, start 1, last layer / hybrid: 80 calls, order 1, 0.038 A off, converged False, misfit 215 evaluation limit
- Pt hop, start 2, last layer / hybrid: 80 calls, order 1, 0.078 A off, converged False, misfit 464 evaluation limit
- Pt hop, start 3, last layer / hybrid: 56 calls, order 1, 0.042 A off, converged False, misfit 215 no saddle where the band led, four times
- Pt hop, start 4, last layer / hybrid: 61 calls, order 1, 0.079 A off, converged False, misfit 100 no saddle where the band led, four times
- Cu exchange, start 4, GP / band: 80 calls, order 5, 1.808 A off, converged False, misfit 1 evaluation limit
- Cu exchange, start 4, GP / hybrid: 80 calls, order 5, 1.808 A off, converged False, misfit 1 evaluation limit
- Cu exchange, start 0, Fourier / hybrid: 80 calls, order 4, 1.274 A off, converged False, misfit 464 evaluation limit
- Cu exchange, start 1, Fourier / hybrid: 80 calls, order 11, 5.182 A off, converged False, misfit 1e+03 evaluation limit
- Cu exchange, start 2, Fourier / hybrid: 80 calls, order 2, 2.040 A off, converged False, misfit 1e+03 evaluation limit
- Cu exchange, start 3, Fourier / hybrid: 80 calls, order 1, 0.180 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 4, Fourier / hybrid: 80 calls, order 1, 0.067 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 0, spline / hybrid: 80 calls, order 1, 0.330 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 1, spline / hybrid: 80 calls, order 1, 4.935 A off, converged False, misfit 1e+03 evaluation limit
- Cu exchange, start 2, spline / hybrid: 80 calls, order 3, 0.900 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu exchange, start 3, spline / hybrid: 80 calls, order 1, 0.185 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 4, spline / hybrid: 80 calls, order 1, 0.191 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 0, last layer / hybrid: 61 calls, order 1, 0.109 A off, converged False, misfit 215 no saddle where the band led, four times
- Cu exchange, start 1, last layer / hybrid: 80 calls, order 4, 11.844 A off, converged False, misfit 1e+03 evaluation limit
- Cu exchange, start 2, last layer / hybrid: 80 calls, order 1, 2.803 A off, converged False, misfit 681 evaluation limit
- Cu exchange, start 3, last layer / hybrid: 55 calls, order 1, 0.199 A off, converged False, misfit 215 no saddle where the band led, four times
- Cu exchange, start 4, last layer / hybrid: 61 calls, order 1, 0.136 A off, converged False, misfit 215 no saddle where the band led, four times
- Pt exchange, start 4, GP / band: 80 calls, order 8, 4.251 A off, converged False, misfit 1 evaluation limit
- Pt exchange, start 0, Fourier / hybrid: 80 calls, order 1, 1.597 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt exchange, start 1, Fourier / hybrid: 80 calls, order 1, 0.150 A off, converged False, misfit 681 evaluation limit
- Pt exchange, start 2, Fourier / hybrid: 80 calls, order 2, 2.468 A off, converged False, misfit 2.15e+03 evaluation limit
- Pt exchange, start 3, Fourier / hybrid: 80 calls, order 1, 0.075 A off, converged False, misfit 1e+03 evaluation limit
- Pt exchange, start 4, Fourier / hybrid: 80 calls, order 2, 1.880 A off, converged False, misfit 681 evaluation limit
- Pt exchange, start 0, spline / hybrid: 80 calls, order 2, 3.006 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt exchange, start 1, spline / hybrid: 80 calls, order 2, 1.957 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt exchange, start 2, spline / hybrid: 80 calls, order 3, 0.813 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt exchange, start 3, spline / hybrid: 80 calls, order 1, 1.499 A off, converged False, misfit 1.47e+03 evaluation limit
- Pt exchange, start 4, spline / hybrid: 77 calls, order 1, 0.362 A off, converged False, misfit 681 no saddle where the band led, four times
- Pt exchange, start 0, last layer / hybrid: 47 calls, order 1, 0.046 A off, converged False, misfit 147 no saddle where the band led, four times
- Pt exchange, start 1, last layer / hybrid: 47 calls, order 1, 0.032 A off, converged False, misfit 147 no saddle where the band led, four times
- Pt exchange, start 2, last layer / hybrid: 51 calls, order 1, 0.048 A off, converged False, misfit 147 no saddle where the band led, four times
- Pt exchange, start 3, last layer / hybrid: 53 calls, order 1, 0.042 A off, converged False, misfit 147 no saddle where the band led, four times
- Pt exchange, start 4, last layer / hybrid: 54 calls, order 1, 0.054 A off, converged False, misfit 147 no saddle where the band led, four times
- coupled 10, start 0, Fourier / hybrid, 150: 80 calls, order 1, 0.182 A off, converged False, misfit 681 evaluation limit
- coupled 10, start 1, Fourier / hybrid, 150: 80 calls, order 0, 3.399 A off, converged False, misfit 1e+03 evaluation limit
- coupled 10, start 2, Fourier / hybrid, 150: 80 calls, order 0, 1.166 A off, converged False, misfit 1.47e+03 evaluation limit
- coupled 10, start 3, Fourier / hybrid, 150: 77 calls, order 1, 0.066 A off, converged False, misfit 215 no saddle where the band led, four times
- coupled 10, start 4, Fourier / hybrid, 150: 77 calls, order 1, 0.072 A off, converged False, misfit 316 no saddle where the band led, four times
- coupled 10, start 0, Fourier / hybrid, 300: 69 calls, order 1, 0.027 A off, converged False, misfit 215 no saddle where the band led, four times
- coupled 10, start 1, Fourier / hybrid, 300: 80 calls, order 0, 2.125 A off, converged False, misfit 1e+03 evaluation limit
- coupled 10, start 2, Fourier / hybrid, 300: 70 calls, order 1, 0.033 A off, converged False, misfit 316 no saddle where the band led, four times
- coupled 10, start 3, Fourier / hybrid, 300: 70 calls, order 1, 0.040 A off, converged False, misfit 100 no saddle where the band led, four times
- coupled 10, start 0, last layer / hybrid, 50: 39 calls, order 1, 0.008 A off, converged False, misfit 21.5 no saddle where the band led, four times
- coupled 10, start 1, last layer / hybrid, 50: 42 calls, order 1, 0.006 A off, converged False, misfit 21.5 no saddle where the band led, four times
- coupled 10, start 2, last layer / hybrid, 50: 39 calls, order 1, 0.012 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 10, start 3, last layer / hybrid, 50: 42 calls, order 1, 0.009 A off, converged False, misfit 46.4 no saddle where the band led, four times
- coupled 10, start 4, last layer / hybrid, 50: 40 calls, order 1, 0.009 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 30, start 0, Fourier / hybrid, 150: 80 calls, order 0, 1.356 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 1, Fourier / hybrid, 150: 80 calls, order 0, 0.741 A off, converged False, misfit 1.47e+03 evaluation limit
- coupled 30, start 2, Fourier / hybrid, 150: 80 calls, order 0, 1.721 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 3, Fourier / hybrid, 150: 80 calls, order 0, 0.874 A off, converged False, misfit 1.47e+03 evaluation limit
- coupled 30, start 4, Fourier / hybrid, 150: 80 calls, order 0, 1.169 A off, converged False, misfit 1.47e+03 evaluation limit
- coupled 30, start 0, Fourier / hybrid, 300: 80 calls, order 1, 1.328 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 1, Fourier / hybrid, 300: 80 calls, order 1, 0.584 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 2, Fourier / hybrid, 300: 80 calls, order 1, 0.556 A off, converged False, misfit 681 evaluation limit
- coupled 30, start 3, Fourier / hybrid, 300: 80 calls, order 0, 0.617 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 4, Fourier / hybrid, 300: 80 calls, order 0, 0.617 A off, converged False, misfit 1e+03 evaluation limit
- coupled 30, start 2, Fourier / hybrid, 1200: 80 calls, order 1, 0.075 A off, converged False, misfit 316 evaluation limit
- coupled 30, start 0, last layer / hybrid, 50: 41 calls, order 1, 0.007 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 30, start 1, last layer / hybrid, 50: 43 calls, order 1, 0.009 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 30, start 2, last layer / hybrid, 50: 43 calls, order 1, 0.015 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 30, start 3, last layer / hybrid, 50: 39 calls, order 1, 0.017 A off, converged False, misfit 31.6 no saddle where the band led, four times
- coupled 30, start 4, last layer / hybrid, 50: 43 calls, order 1, 0.015 A off, converged False, misfit 31.6 no saddle where the band led, four times
- Cu hop, start 0, Fourier / hybrid, 150: 80 calls, order 3, 0.828 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu hop, start 1, Fourier / hybrid, 150: 80 calls, order 4, 0.488 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu hop, start 2, Fourier / hybrid, 150: 80 calls, order 5, 3.433 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu hop, start 3, Fourier / hybrid, 150: 80 calls, order 3, 0.506 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 4, Fourier / hybrid, 150: 80 calls, order 3, 1.435 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu hop, start 0, Fourier / hybrid, 300: 78 calls, order 1, 0.061 A off, converged False, misfit 681 no saddle where the band led, four times
- Cu hop, start 1, Fourier / hybrid, 300: 80 calls, order 4, 12.802 A off, converged False, misfit 1e+03 evaluation limit
- Cu hop, start 2, Fourier / hybrid, 300: 80 calls, order 4, 0.942 A off, converged False, misfit 1e+03 evaluation limit
- Cu hop, start 3, Fourier / hybrid, 300: 80 calls, order 7, 7.543 A off, converged False, misfit 1.47e+03 evaluation limit
- Cu hop, start 4, Fourier / hybrid, 300: 80 calls, order 6, 4.104 A off, converged False, misfit 1e+03 evaluation limit
- Cu hop, start 0, Fourier / hybrid, 1200: 80 calls, order 9, 7.057 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 1, Fourier / hybrid, 1200: 80 calls, order 4, 1.723 A off, converged False, misfit 316 evaluation limit
- Cu hop, start 2, Fourier / hybrid, 1200: 80 calls, order 0, 1.187 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 3, Fourier / hybrid, 1200: 80 calls, order 4, 3.823 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 4, Fourier / hybrid, 1200: 80 calls, order 1, 2.612 A off, converged False, misfit 464 evaluation limit
- Cu hop, start 2, Fourier / hybrid, 2400: 80 calls, order 5, 3.749 A off, converged False, misfit 681 evaluation limit
- Cu hop, start 4, Fourier / hybrid, 2400: 67 calls, order 1, 0.024 A off, converged False, misfit 316 no saddle where the band led, four times
- Cu hop, start 0, last layer / hybrid, 50: 80 calls, order 1, 4.206 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 1, last layer / hybrid, 50: 80 calls, order 1, 0.421 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 2, last layer / hybrid, 50: 80 calls, order 3, 0.678 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 3, last layer / hybrid, 50: 80 calls, order 1, 1.214 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 4, last layer / hybrid, 50: 80 calls, order 1, 3.043 A off, converged False, misfit 2.15e+03 evaluation limit
- Cu hop, start 1, last layer / hybrid, 800: 53 calls, order 1, 0.012 A off, converged False, misfit 100 no saddle where the band led, four times

## 9. Limits

- No machine-learned potential and no density-functional theory was run; 1 s and 300 s are multiplied, not measured.
- The frozen layer is a small one fitted to energies.  Features of a real pretrained potential are richer, and may do better or not;
  nothing here tells.  Larger linear models were not tried in 60 coordinates.
- Five starts tell 5 of 5 from 0 of 5, not from 4 of 5.
- The adatoms have 30 coordinates, all on one kind of surface.  60 coordinates were tried on a made-up surface only, whose saddle is broad.

## 10. Tests

`PYTHONPATH="$PWD" python -m pytest -q -n 3`, 2026-12-28, Python 3.11 on Windows: **864 passed, 15 skipped**, no failure, in 138.26s.
Skipped: 14 tests of the compiled loops, which are not built here, and one that needs the right to make links.
`python -m ruff check srxnkit tests benchmarks`: clean.

| What, in `tests/test_surrogates.py` | Within |
|---|---|
| forces and Hessian of every model against central differences of fourth order, Cartesian coordinates and inverse distances | 1e-7 of the largest component |
| structures one at a time against `np.linalg.solve` on all at once, weights and variance, at 0.03 eV/A | 1e-10 of the largest |
| the same against least squares at 0.001 eV/A | 1e-10 |
| functions of inverse distances under a rigid motion | 1e-12 |
| energies moved by 1e5 eV: forces | 1e-8 eV/A |
| the saddle of Muller-Brown by each linear model, confirmed by the true Hessian | 0.02 A |

Eleven faults were put into a copy of the code, among them a wrong second derivative, a missing curvature of the coordinates, a wrong
variance, knots not continued and a wrong zero of energy.  The tests found ten; the zero of energy was not held by any, and is now.
