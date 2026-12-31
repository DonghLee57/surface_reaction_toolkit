# Split molecules, and the size of a slab

All checks passed: **yes**.

## Size of the slab

| scan | slab | atoms | adsorption_eV | taken |
|---|---|---|---|---|
| layers | 2x2x2 | 9 | -3.003 | yes |
| layers | 2x2x3 | 13 | -3.002 | no |
| layers | 2x2x4 | 17 | -3.002 | no |
| layers | 2x2x5 | 21 | -3.003 | no |
| layers | 2x2x6 | 25 | -3.004 | no |
| cell | 1x1x3 | 4 | -3.517 | no |
| cell | 2x2x3 | 13 | -3.002 | yes |
| cell | 3x3x3 | 28 | -3.002 | no |
| cell | 4x4x3 | 49 | -3.003 | no |

## Placements

| sites | choices | distinct | distinct_near |
|---|---|---|---|
| 24 | 276 | 23 | 15 |

## Relaxed

| placement | ways | ends_on | pieces | energy_eV | minimum |
|---|---|---|---|---|---|
| top1+hollow3-L2-1.74A | 12 | hollow3-L1 + hollow3-L2 | H H | 9.67e-05 | yes |
| top1+hollow3-L1-1.74A | 12 | hollow3-L1 + hollow3-L2 | H H | 6.92e-05 | yes |
| bridge2+hollow3-L2-1.98A | 24 | hollow3-L1 + hollow3-L2 | H H | 5.96e-05 | yes |
| bridge2+hollow3-L1-1.98A | 24 | hollow3-L1 + hollow3-L2 | H H | 8.65e-07 | yes |
| bridge2+bridge2-2.21A | 24 | hollow3-L1 + hollow3-L2 | H H | 1.88e-04 | yes |
| top1+bridge2-2.29A | 12 | hollow3-L1 + hollow3-L2 | H H | 1.47e-04 | yes |
| top1+bridge2-2.29A-2 | 12 | hollow3-L1 + hollow3-L2 | H H | 8.14e-05 | yes |
| hollow3-L2+hollow3-L2-2.55A | 6 | hollow3-L2 + hollow3-L2 | H H | 0.017 | yes |
| bridge2+bridge2-2.55A | 6 | hollow3-L1 + hollow3-L1 | H H | 0.017 | yes |
| bridge2+bridge2-2.55A-2 | 12 | hollow3-L1 + hollow3-L2 | H H | 8.37e-05 | yes |
| hollow3-L1+hollow3-L1-2.55A | 6 | hollow3-L1 + hollow3-L1 | H H | 0.017 | yes |
| top1+top1-2.55A | 6 | hollow3-L1 + hollow3-L2 | H H | 0.000 | yes |
| bridge2+hollow3-L1-2.68A | 12 | hollow3-L1 + hollow3-L1 | H H | 0.017 | yes |
| bridge2+hollow3-L2-2.68A | 12 | hollow3-L2 + hollow3-L2 | H H | 0.017 | yes |
| hollow3-L2+hollow3-L1-2.95A | 4 | hollow3-L1 + hollow3-L2 | H H | 0.019 | yes |

Energies are from the lowest.

## Figures

![Adsorption energy of Cu on Cu(100) by EMT against the size of the slab. Circle: the size taken; band: the tolerance around it.](figures/fig1_slab_size.png)

*Adsorption energy of Cu on Cu(100) by EMT against the size of the slab. Circle: the size taken; band: the tolerance around it.*

![The first distinct ways to put the two H of H2 on Cu(111), as placed.](figures/fig2_split_hydrogen.png)

*The first distinct ways to put the two H of H2 on Cu(111), as placed.*

## Checks

| check | result | what |
|---|---|---|
| placements.all | PASS | the distinct placements stand for every choice of two sites |
| relaxed.minimum | PASS | every placement comes to rest in a minimum |
| size.layers | PASS | the size taken is within the tolerance of every larger one |
| size.cell | PASS | the size taken is within the tolerance of every larger one |
