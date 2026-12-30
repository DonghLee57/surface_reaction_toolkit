# What a saddle costs

How many evaluations a saddle takes when it is searched for on the surface itself, and when
it is searched for on a surrogate learned on the way. Every method gets the same first images,
the same force to reach and the same check afterwards. The surfaces are analytic ones and
metal adatoms with EMT.

| Script | Compares | Report |
|---|---|---|
| `bench_surrogate_ts.py` | bands and saddle searches with the same on a Gaussian process, and what each part of the method is worth | [surrogate_ts_report.md](../../docs/surrogate_ts_report.md) |
| `compare_ts_methods.py` | three direct searches with four kinds of surrogate, and when each pays | [surrogate_ts_benchmark_report.md](../../docs/surrogate_ts_benchmark_report.md) |

    python examples/saddle_search_cost/bench_surrogate_ts.py --group development --seeds 1
    python examples/saddle_search_cost/compare_ts_methods.py --group analytic --json FILE
    python examples/saddle_search_cost/compare_ts_methods.py --tables FILE

Without `--group` everything runs, which takes long; `--jobs` is the number of processes.
The groups `cost` and `scaling` measure seconds: run them alone. The tables go to the screen,
and `--json` keeps every run.

The scripts need a checkout of the repository: their surfaces are those of `tests/`.
To use such a search, see [08_surrogate_and_force_bias_search](../08_surrogate_and_force_bias_search/README.md).
