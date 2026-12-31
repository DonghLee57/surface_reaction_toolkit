# Al(CH3)3 on hydroxylated alumina

Two scripts on clusters of alumina with machine-learned potentials. Both need `sevennet`, and
write to `runs/`.

| Script | Asks |
|---|---|
| `force_bias_walk.py` | does a force-biased walk find more steps than molecular dynamics for the same evaluations |
| `handoff.py` | what are the barriers of Al(CH3)3 and of water, written as one checked file for a kinetics code |

```sh
python examples/studies/tma_on_alumina/handoff.py
python examples/studies/tma_on_alumina/force_bias_walk.py
```

## Results

Computed with SevenNet (7net-omni) and earlier versions of the library:

| `handoff.py`, 2026-12-28 | Forward, eV | Reverse, eV | Imaginary modes | Converged |
|---|---|---|---|---|
| Al(CH3)3 on OH, methane leaves | 0.460 | 1.726 | 1 | yes |
| H2O on Al-CH3, methane leaves | 0.739 | 1.498 | 1 | yes |
| the two adducts form | - | - | - | no: no barrier was found |

These differ from the barriers of
[literature/deposition_barriers](../../literature/deposition_barriers/README.md), whose models
of the surface and settings of the potential are not the same.

| `force_bias_walk.py`, 2026-12-29 | Walks in which bonds changed, from the physisorbed molecule | From the adduct |
|---|---|---|
| Langevin dynamics | 4 of 6 | 3 of 4 |
| force-biased, exponential | 1 of 6 | 0 of 4 |
| force-biased, tent | 2 of 6 | 0 of 4 |

At equal numbers of evaluations (24000 and 16000 for each method) the force-biased walk lost to
molecular dynamics, and none of the ten pairs of minima tried gave a verified saddle.
