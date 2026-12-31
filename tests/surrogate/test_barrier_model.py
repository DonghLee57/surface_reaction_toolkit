"""Barriers learned from descriptors, and errors with whole groups left out."""

import numpy as np
import pytest

from srxnkit.surrogate.barrier_model import BarrierModel, error_measures, grouped_errors


def made(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.uniform(-1, 1, (n, 2)), np.ones(n)])
    dE = rng.uniform(-1, 1, n)
    return x, dE, 0.6 + 0.5 * dE + 0.2 * np.sin(2 * x[:, 0]) + 0.01 * rng.normal(size=n)


def test_it_learns_the_line_and_what_is_left():
    x, dE, y = made(40)
    far, e, truth = made(60, seed=1)
    value, sd = BarrierModel().fit(x, dE, y).predict(far, e)
    seen = error_measures(truth, value, sd)
    assert seen["mae"] < 0.03 and seen["spearman"] > 0.98
    assert 0.85 <= seen["within_2sd"] <= 1.0
    # beyond what it knows it says so, and follows the line
    value, wide = BarrierModel().fit(x, dE, y).predict([[30.0, 0.0, 1.0]] * 2, [0.0, 1.0])
    assert wide.min() > 5 * np.median(sd) and value[1] - value[0] == pytest.approx(0.5, abs=0.1)


def test_groups_left_out_are_not_in_the_training():
    x, dE, y = made(30)
    groups = np.repeat(["a", "b", "c"], 10)
    errors = grouped_errors(x, dE, y, groups)
    assert errors["model"]["mae"] < errors["line"]["mae"] < errors["mean"]["mae"]
    with pytest.raises(ValueError, match="needs two"):
        grouped_errors(x, dE, y, ["a"] * 30)
    with pytest.raises(ValueError, match="three or more"):
        BarrierModel().fit(x[:2], dE[:2], y[:2])
