# Adsorption on one site, on two, and coverage

All checks passed: **yes**.

## Method

Orientations of a molecule are reduced by the operations that keep its site, pairs of sites and coverages by the operations of the whole slab. Each candidate is then relaxed by `relax_candidates`, which merges those that ended in one minimum.

## Arrangements

| case | kind | arrangements | too_near | distinct | multiplicities |
|---|---|---|---|---|---|
| CO, Cu(111) 3x3 | one site | 594 | 0 | 18 | 9 54 27 27 27 54 54 27 54 27 9 54 27 27 9 27 54 27 |
| HCOO, Cu(111) 3x3 | two sites | 378 | 0 | 10 | 54 54 27 27 54 27 54 27 27 27 |
| C2H4, Cu(100) 3x3 | two sites | 72 | 0 | 2 | 36 36 |
| 2 O, Cu(100) 2x2 | coverage | 120 | 64 | 9 | 2 4 2 16 16 4 4 4 4 |
| O + H, Cu(100) 2x2 | coverage | 240 | 112 | 12 | 8 4 4 16 16 16 16 8 8 8 8 16 |
| CO + O, Cu(111) 2x2 | coverage | 552 | 480 | 10 | 4 4 4 4 4 4 12 12 12 12 |

## Relaxed starts

| adsorbate | start_number | start | end | converged | minimum | whole | energy_eV | above_lowest_meV | same_as | rmsd_to_it_A | molecule_strain_A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| O | 0 | top1 | O @ hollow4-L1 | yes | yes | yes | 3.519 | 0.021 | - | - | - |
| O | 1 | bridge2 | O @ hollow4-L1 | yes | yes | yes | 3.519 | 0.000 | 0 | 0.005 | - |
| O | 2 | hollow4-L1 | O @ hollow4-L1 | yes | yes | yes | 3.519 | 0.092 | 0 | 0.006 | - |
| 2 O | 0 | top1+top1 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.425 | 0.303 | - | - | - |
| 2 O | 1 | bridge2+bridge2 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.425 | 0.237 | 0 | 0.010 | - |
| 2 O | 2 | hollow4-L1+hollow4-L1 | O+O @ hollow4-L1+hollow4-L1, 3.61 A apart | yes | yes | yes | 3.439 | 13.717 | - | - | - |
| 2 O | 3 | bridge2+hollow4-L1 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.426 | 0.849 | 0 | 0.012 | - |
| 2 O | 4 | top1+bridge2 | O+O @ hollow4-L1+hollow4-L1, 2.53 A apart | yes | yes | yes | 3.425 | 0.211 | 0 | 0.006 | - |
| 2 O | 5 | top1+top1 | O+O @ hollow4-L1+hollow4-L1, 2.51 A apart | yes | yes | yes | 3.425 | 0.374 | 0 | 0.010 | - |
| 2 O | 6 | bridge2+bridge2 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.425 | 0.000 | 0 | 0.007 | - |
| 2 O | 7 | bridge2+bridge2 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.425 | 0.238 | 0 | 0.011 | - |
| 2 O | 8 | hollow4-L1+hollow4-L1 | O+O @ hollow4-L1+hollow4-L1, 2.55 A apart | yes | yes | yes | 3.425 | 0.064 | 0 | 0.008 | - |
| HCOO | 0 | top1+hollow4-L1 | CHO2 @ bridge2+bridge2+hollow4-L1+hollow4-L1 | yes | yes | yes | 1.148 | 2.609 | - | - | 0.053 |
| HCOO | 1 | top1+top1 | CHO2 @ bridge2+bridge2+hollow4-L1+hollow4-L1 | yes | yes | yes | 1.147 | 1.003 | 0 | 0.029 | 0.052 |
| HCOO | 2 | bridge2+bridge2 | CHO2 @ bridge2+bridge2+hollow4-L1+hollow4-L1 | yes | yes | yes | 1.148 | 1.894 | 0 | 0.020 | 0.051 |
| HCOO | 3 | bridge2+bridge2 | CHO2 @ bridge2+bridge2+hollow4-L1+hollow4-L1 | yes | yes | yes | 1.147 | 1.353 | 0 | 0.008 | 0.052 |
| HCOO | 4 | hollow4-L1+hollow4-L1 | CHO2 @ bridge2+bridge2+hollow4-L1+hollow4-L1 | yes | yes | yes | 1.146 | 0.000 | 0 | 0.033 | 0.053 |
| C2H4 | 0 | top1+bridge2 | C2H4 @ bridge2+bridge2+hollow4-L1+hollow4-L1+hollow4-L1+hollow4-L1 | yes | yes | yes | 2.290 | 17.004 | - | - | 0.012 |
| C2H4 | 1 | bridge2+hollow4-L1 | C2H4 @ bridge2+bridge2+bridge2+bridge2+bridge2+hollow4-L1 | yes | yes | yes | 2.273 | 0.000 | - | - | 0.008 |

O is relaxed with EMT, formate and ethylene with a model that keeps them whole: `molecule_strain_A` is the largest change of a distance inside the molecule. Energies are compared within one adsorbate only.

## Figures

![Left: every arrangement in the cell as given, and those left out because two adsorbates are too near. Right: what symmetry leaves; 4×54 is four candidates that stand for 54 arrangements each.](figures/fig1_symmetry_reduction.png)

*Left: every arrangement in the cell as given, and those left out because two adsorbates are too near. Right: what symmetry leaves; 4×54 is four candidates that stand for 54 arrangements each.*

![The distinct minima from above and from the side (Cu tan, O red, C dark gray, H white), and their energies, each group from its own lowest. Starts that ended in the same structure are counted on one level.](figures/fig2_relaxed_spectrum.png)

*The distinct minima from above and from the side (Cu tan, O red, C dark gray, H white), and their energies, each group from its own lowest. Starts that ended in the same structure are counted on one level.*

## Checks

| check | result | what |
|---|---|---|
| multiplicity HCOO, Cu(111) 3x3 | PASS | HCOO, Cu(111) 3x3: the multiplicities add up to all |
| multiplicity C2H4, Cu(100) 3x3 | PASS | C2H4, Cu(100) 3x3: the multiplicities add up to all |
| multiplicity 2 O, Cu(100) 2x2 | PASS | 2 O, Cu(100) 2x2: the multiplicities and those left out add up to all |
| multiplicity O + H, Cu(100) 2x2 | PASS | O + H, Cu(100) 2x2: the multiplicities and those left out add up to all |
| multiplicity CO + O, Cu(111) 2x2 | PASS | CO + O, Cu(111) 2x2: the multiplicities and those left out add up to all |
| minima O | PASS | O: every start converged to a minimum (no imaginary mode) |
| whole O | PASS | O: what was put on the slab is still there, in no other pieces |
| minima 2 O | PASS | 2 O: every start converged to a minimum (no imaginary mode) |
| whole 2 O | PASS | 2 O: what was put on the slab is still there, in no other pieces |
| minima HCOO | PASS | HCOO: every start converged to a minimum (no imaginary mode) |
| whole HCOO | PASS | HCOO: what was put on the slab is still there, in no other pieces |
| minima C2H4 | PASS | C2H4: every start converged to a minimum (no imaginary mode) |
| whole C2H4 | PASS | C2H4: what was put on the slab is still there, in no other pieces |
