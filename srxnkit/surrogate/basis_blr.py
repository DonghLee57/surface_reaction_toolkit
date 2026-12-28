"""Linear regression on splines and polynomials of the coordinates of a structure.

Physics:
    Of a few coordinates that change along the path, up to ``max_tensor``, every product
    of their cubic B-splines is a function, and the sum can follow any smooth surface of
    them.  Of more coordinates that number is out of reach, and the surface is taken as a
    sum of functions of one coordinate and of products of two::

        f(q) = sum_i s_i(q_i) + sum_(i<j) c_ij q_i q_j

    This is exact for a harmonic surface and for a sum over coordinates; a curved valley
    across many coordinates, a term such as ``q_i^2 q_j``, is not in it.  On inverse
    distances (:class:`~srxnkit.surrogate.coordinates.InverseDistances`) no rigid motion
    changes any function.

    Forces and Hessian come by the chain rule through ``q``, with the curvature of ``q``
    itself.

Algorithm:
    Even knots cover the coordinates of ``references`` and a margin.  Outside there is
    no function: the linear model would be sure of nothing being there, so the variance is
    raised by that of the amplitude, and a structure evaluated there could only be taken
    for misfit, so the knots are continued to it, at the same distance, and the model is
    conditioned on everything anew.
"""

from __future__ import annotations

from copy import copy
from itertools import combinations, product
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .coordinates import CoordinateMap
from .linear_regression import LinearSettings, LinearSurrogate

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..saddles.objective import Objective

__all__ = ["SplineBasis", "SplineRegression", "cubic_spline"]


def cubic_spline(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cubic B-spline on knots -2, -1, 0, 1, 2 with its first two derivatives."""
    a, sign = np.abs(t), np.sign(t)
    near, far = a < 1.0, a < 2.0
    left = 2.0 - a
    return (np.where(near, 2.0 / 3.0 - a**2 + 0.5 * a**3, np.where(far, left**3 / 6.0, 0.0)),
            sign * np.where(near, -2.0 * a + 1.5 * a**2, np.where(far, -0.5 * left**2, 0.0)),
            np.where(near, -2.0 + 3.0 * a, np.where(far, left, 0.0)))


class SplineBasis(CoordinateMap):
    """Products of functions of single coordinates.

    Args:
        inner: the coordinates ``q``.
        references: ``(I, D)`` structures along the path expected, A.
        spacing_A: distance of the knots, as a move of one coordinate, A.
        margin_A: how far beyond the references the knots go, likewise.
        max_tensor: up to so many changing coordinates get all products of splines.
        max_intervals: the most knot intervals of one coordinate; wider spacing instead.
    """

    def __init__(self, inner: CoordinateMap, references: ArrayLike, *,
                 spacing_A: float = 0.3, margin_A: float = 0.6, max_tensor: int = 3,
                 max_intervals: int = 10):
        check_settings(positive=dict(spacing_A=spacing_A, margin_A=margin_A,
                                     max_intervals=max_intervals),
                       not_negative=dict(max_tensor=max_tensor))
        self.inner, self.rigid_invariant = inner, inner.rigid_invariant
        x = np.atleast_2d(np.asarray(references, float))
        q = inner.features(x)
        unit = max(inner.features_per_angstrom(p) for p in x)
        self.low, self.high = q.min(axis=0) - margin_A * unit, q.max(axis=0) + margin_A * unit
        wide = self.high - self.low
        self.step = wide / np.clip(np.ceil(wide / (spacing_A * unit) - 1e-9), 1, max_intervals)
        changing = np.flatnonzero(np.ptp(q, axis=0) > 1.0e-6 * unit)
        self._tensor = changing if 1 < changing.size <= max_tensor else changing[:0]
        self._build()

    def _build(self):
        """The functions of one coordinate and the terms made of them."""
        intervals, tensor = np.round((self.high - self.low) / self.step), self._tensor
        # functions of one coordinate: the constant 1, then lines and splines of each
        which, center = [0], [np.nan]
        line, splines = [], []
        for c, n in enumerate(intervals.astype(int)):
            line.append(len(which))
            splines.append(list(range(len(which) + 1, len(which) + n + 4)))
            which += [c] * (n + 4)
            center += [np.nan, *range(-1, n + 2)]
        self._which, self._center = np.array(which), np.array(center)
        self._line = np.array(line)
        terms = list(product(*(splines[c] for c in tensor))) if tensor.size else []
        for c in range(self.low.size):
            if c not in tensor:
                terms += [(line[c],)] + [(s,) for s in splines[c]]
        if not tensor.size:
            terms += [(line[i], line[j]) for i, j in combinations(range(self.low.size), 2)]
        width = max(len(t) for t in terms)
        self.terms = np.array([t + (0,) * (width - len(t)) for t in terms])
        self._columns = self._which[self.terms]

    def continued(self, x: np.ndarray) -> SplineBasis:
        """The basis with its knots continued an interval beyond the structure ``x``."""
        q, out = self.inner.features(x)[0], copy(self)
        below = np.where(q < self.low, np.ceil((self.low - q) / self.step) + 1.0, 0.0)
        above = np.where(q > self.high, np.ceil((q - self.high) / self.step) + 1.0, 0.0)
        out.low, out.high = self.low - below * self.step, self.high + above * self.step
        out._build()
        return out

    def _single(self, q):
        """Each function of one coordinate with two derivatives by it, ``(I, U)``."""
        t = ((q - self.low) / self.step)[:, self._which] - self._center
        value, first, second = cubic_spline(t)
        step = self.step[self._which]
        first, second = first / step, second / step**2
        half = 0.5 * (self.high - self.low)
        value[:, self._line] = (q - self.low) / half - 1.0
        first[:, self._line], second[:, self._line] = 1.0 / half, 0.0
        value[:, 0], first[:, 0], second[:, 0] = 1.0, 0.0, 0.0
        return value, first, second

    def _factors(self, x):
        """Value and derivatives of every factor of every term, ``(I, T, G)``."""
        return [part[:, self.terms] for part in self._single(self.inner.features(x))]

    @staticmethod
    def _slopes(value, first):
        """Each term by the coordinate of each of its factors, ``(..., T, G)``."""
        out = first.copy()
        for k in range(value.shape[-1]):
            for other in range(value.shape[-1]):
                if other != k:
                    out[..., k] *= value[..., other]
        return out

    def features(self, x: np.ndarray) -> np.ndarray:
        """The products, ``(I, T)``."""
        return self._factors(x)[0].prod(axis=2)

    def _by_coordinate(self, slopes, weights):
        out = np.zeros((len(slopes), self.low.size))
        for k in range(slopes.shape[2]):
            np.add.at(out, (slice(None), self._columns[:, k]), slopes[:, :, k] * weights)
        return out

    def pullback(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``J^T w``, ``(I, D)``."""
        value, first, _ = self._factors(x)
        return self.inner.pullback(x, self._by_coordinate(
            self._slopes(value, first), np.atleast_2d(weights)))

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """``d phi / dx``, ``(T, D)``."""
        value, first, _ = self._factors(x)
        slopes, inner = self._slopes(value, first)[0], self.inner.jacobian(x)
        return sum(slopes[:, k, None] * inner[self._columns[:, k]]
                   for k in range(slopes.shape[1]))

    def weighted_curvature(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``sum_k w_k d2 phi_k / dx2``, ``(D, D)``."""
        value, first, second = self._factors(x)
        w, width = np.ravel(weights), value.shape[2]
        h = np.zeros((self.low.size, self.low.size))
        for k in range(width):
            here = value[0].copy()
            here[:, k] = second[0][:, k]
            np.add.at(h, (self._columns[:, k],) * 2, w * here.prod(axis=1))
            for other in range(width):
                if other != k:
                    here = value[0].copy()
                    here[:, k], here[:, other] = first[0][:, k], first[0][:, other]
                    np.add.at(h, (self._columns[:, k], self._columns[:, other]),
                              w * here.prod(axis=1))
        j = self.inner.jacobian(x)
        slope = self._by_coordinate(self._slopes(value, first), w[None])[0]
        return j.T @ h @ j + self.inner.weighted_curvature(x, slope)

    def covers(self, x: np.ndarray) -> bool:
        """Whether every coordinate of one structure is within the knots."""
        q = self.inner.features(x)[0]
        return bool(((q >= self.low) & (q <= self.high)).all())


class SplineRegression(LinearSurrogate):
    """Bayesian linear regression on a :class:`SplineBasis`.

    Args:
        basis: the functions.
        prior: a cheap objective whose difference to the true one is learned.
        settings: what is assumed.
    """

    def __init__(self, basis: SplineBasis, prior: Objective | None = None,
                 settings: LinearSettings = LinearSettings()):
        super().__init__(basis, prior, settings)

    def fit(self, optimize: bool = True) -> None:
        """As that of :class:`~srxnkit.surrogate.linear_regression.LinearSurrogate`,
        with the knots continued to structures outside."""
        for o in self.observations[self._known:]:
            if not o.capped and not self.coordinates.covers(o.x):
                self.coordinates = self.coordinates.continued(o.x)
                self._reset()
        super().fit(optimize)

    def variances(self, x: ArrayLike) -> tuple[float, np.ndarray]:
        """Of the energy, eV^2, and of each force component, (eV/A)^2, at one point;
        raised by the square of the amplitude where there are no knots."""
        energy, forces = super().variances(x)
        more = 0.0 if self.coordinates.covers(x) else self.amplitude_eV**2
        return energy + more, forces + more
