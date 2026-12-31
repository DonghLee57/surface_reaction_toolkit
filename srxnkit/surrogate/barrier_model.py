"""A barrier, or any other number of a transition, learned from transitions already computed.

A Gaussian process on fixed-length descriptors.  Its mean is ``E0 + alpha * dE``, the
Bell-Evans-Polanyi line, whose two numbers are learned with it; the kernel learns what the line
leaves over.  The length, the size of the rest and the noise are those of the largest marginal
likelihood.  The uncertainty is then scaled so that the errors of the training points, each
predicted without itself, have the size it says.

:func:`grouped_errors` leaves out whole groups, such as every transition on one substrate: with
near copies of a transition left in the training, an error says nothing about a new one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import spearmanr

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["BarrierModel", "error_measures", "grouped_errors"]


class BarrierModel:
    """``fit(x, dE, y)``, then ``predict(x, dE)`` gives values and standard deviations."""

    def __init__(self, line_width: float = 10.0) -> None:
        #: the prior standard deviation of E0 and alpha, in units of the spread of ``y``
        self.line_width = line_width
        self.scale = 1.0

    def fit(self, x: ArrayLike, dE: ArrayLike, y: ArrayLike) -> BarrierModel:
        """Learn from descriptors ``x`` (one row each), reaction energies and values."""
        x, dE, y = np.atleast_2d(np.asarray(x, float)), np.asarray(dE, float), np.asarray(y, float)
        if len(y) < 3 or not len(x) == len(dE) == len(y):
            raise ValueError("three or more transitions, with a row and a reaction energy each")
        spread = x.std(axis=0)
        self._used = spread > 1e-9 * (1 + np.abs(x).max(axis=0))   # what never changes says nothing
        self._center, self._spread = x.mean(axis=0)[self._used], spread[self._used]
        self._x, self._dE = self._scaled(x), dE
        self._mean, self._size = float(y.mean()), float(y.std()) or 1.0
        self._y = (y - self._mean) / self._size
        starts = [np.log([length, 0.7, noise]) for length in (1.0, 4.0) for noise in (0.05, 0.3)]
        bounds = [(np.log(0.2), np.log(50.0)), (np.log(1e-3), np.log(20.0)),
                  (np.log(1e-3), np.log(2.0))]
        runs = [minimize(self._cost, s, bounds=bounds, method="L-BFGS-B") for s in starts]
        self.log_settings = min(runs, key=lambda r: r.fun).x
        k = self._kernel(self._x, self._dE, self._x, self._dE) + self._noise()
        self._factor = cho_factor(k, lower=True)
        self._weights = cho_solve(self._factor, self._y)
        # every point predicted without itself, from the one inverse
        inverse = np.diag(cho_solve(self._factor, np.eye(len(y))))
        self.scale = max(1.0, float(np.sqrt(np.mean(self._weights ** 2 / inverse))))
        return self

    def predict(self, x: ArrayLike, dE: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The values, and the standard deviation of a measured one about each."""
        x, dE = self._scaled(np.atleast_2d(np.asarray(x, float))), np.atleast_1d(np.asarray(dE, float))
        k = self._kernel(x, dE, self._x, self._dE)
        own = np.diag(self._kernel(x, dE, x, dE)) + np.exp(2 * self.log_settings[2])
        left = own - np.einsum("ij,ji->i", k, cho_solve(self._factor, k.T))
        return (self._mean + self._size * k @ self._weights,
                self._size * self.scale * np.sqrt(np.maximum(left, 1e-12)))

    def _scaled(self, x):
        return (x[:, self._used] - self._center) / self._spread

    def _noise(self):
        return (np.exp(2 * self.log_settings[2]) + 1e-10) * np.eye(len(self._x))

    def _kernel(self, a, e, b, f):
        length, size, _ = np.exp(self.log_settings)
        r2 = ((a[:, None] - b[None]) ** 2).mean(axis=-1) if a.shape[1] else 0.0
        return (size ** 2 * np.exp(-0.5 * r2 / length ** 2)
                + self.line_width ** 2 * (1.0 + np.outer(e, f)))

    def _cost(self, log_settings) -> float:
        self.log_settings = log_settings
        k = self._kernel(self._x, self._dE, self._x, self._dE) + self._noise()
        factor = cho_factor(k, lower=True)
        return float(0.5 * self._y @ cho_solve(factor, self._y)
                     + np.log(np.diag(factor[0])).sum())


def error_measures(y: ArrayLike, predicted: ArrayLike, sd: ArrayLike | None = None) -> dict:
    """MAE, RMSE, R2, Spearman and, with ``sd``, the fractions within one and two of them."""
    y, predicted = np.asarray(y, float), np.asarray(predicted, float)
    off = predicted - y
    total = float(((y - y.mean()) ** 2).sum())
    ranks = np.ptp(y) > 0 and np.ptp(predicted) > 0
    out = dict(n=len(y), mae=float(np.abs(off).mean()), rmse=float(np.sqrt((off ** 2).mean())),
               r2=1.0 - float((off ** 2).sum()) / total if total else None,
               spearman=float(spearmanr(y, predicted).statistic) if ranks else None)
    if sd is not None:
        out.update({f"within_{k}sd": float((np.abs(off) <= k * np.asarray(sd)).mean())
                    for k in (1, 2)})
    return out


def grouped_errors(x: ArrayLike, dE: ArrayLike, y: ArrayLike, groups: Sequence) -> dict:
    """Errors with every group of ``groups`` predicted from the others: of the ``model``, of the
    ``line`` in ``dE`` alone, and of the ``mean`` of the training values."""
    x, dE, y = np.asarray(x, float), np.asarray(dE, float), np.asarray(y, float)
    groups = np.asarray(groups)
    if len(set(groups.tolist())) < 2:
        raise ValueError("leaving out a group needs two of them")
    out = {name: np.zeros(len(y)) for name in ("model", "line", "mean", "sd")}
    for group in sorted(set(groups.tolist())):
        test = groups == group
        model = BarrierModel().fit(x[~test], dE[~test], y[~test])
        out["model"][test], out["sd"][test] = model.predict(x[test], dE[test])
        basis = np.column_stack([np.ones((~test).sum()), dE[~test]])
        line = np.linalg.lstsq(basis, y[~test], rcond=None)[0]
        out["line"][test] = line[0] + line[1] * dE[test]
        out["mean"][test] = y[~test].mean()
    return {"model": error_measures(y, out["model"], out["sd"]),
            "line": error_measures(y, out["line"]), "mean": error_measures(y, out["mean"])}
