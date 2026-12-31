# What a saddle costs

How many evaluations a saddle takes when it is searched for on the surface itself, and when
it is searched for on a surrogate learned on the way. Every method gets the same first images,
the same force to reach and the same check afterwards. The surfaces are analytic ones and
metal adatoms with EMT.

| Script | Compares | Report |
|---|---|---|
| `bench_surrogate_ts.py` | bands and saddle searches with the same on a Gaussian process, and what each part of the method is worth | [surrogate_ts_report.md](../../../docs/surrogate_ts_report.md) |
| `compare_ts_methods.py` | three direct searches with four kinds of surrogate, and when each pays | [surrogate_ts_benchmark_report.md](../../../docs/surrogate_ts_benchmark_report.md) |

## Result

![Median evaluations of three searches on eleven saddles](results/figures/fig1_evaluations.png)

*Median force evaluations of five starts, on a logarithmic scale, the order check not counted.
Where not all five found the saddle, the number that did stands under the median. WQ is the
Wolfe-Quapp surface, MB Muller-Brown, on which the settings of the search were chosen; Cu and
Pt are adatoms on (100) with EMT, 30 coordinates.*

| Hop of a Cu adatom | Evaluations | With the order check |
|---|---|---|
| CI-NEB | 247 | 307 |
| loose band, then eigenvector following | 120 | 180 |
| on a Gaussian process | 17 | 77 |

On a potential as cheap as EMT the saving in evaluations is no saving in time: 3.4 s against
0.7 s for this hop. The numbers are those of the reports, which hold every case, the failures
and the seconds; `python examples/_common/study_figures.py saddle_search_cost` draws the figure
from them.

## Run

    python examples/studies/saddle_search_cost/bench_surrogate_ts.py --group development --seeds 1
    python examples/studies/saddle_search_cost/compare_ts_methods.py --group analytic --json FILE
    python examples/studies/saddle_search_cost/compare_ts_methods.py --tables FILE

Without `--group` everything runs, which takes long; `--jobs` is the number of processes.
The groups `cost` and `scaling` measure seconds: run them alone. The tables go to the screen,
and `--json` keeps every run.

The scripts need a checkout of the repository: their surfaces are those of `tests/`.
To use such a search, see [barriers/surrogate_and_force_bias](../../barriers/surrogate_and_force_bias/README.md).
