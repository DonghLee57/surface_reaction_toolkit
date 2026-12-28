"""Random Fourier features: a Gaussian process of fixed size.

Physics:
    A stationary covariance is the mean of ``2 cos(w q + b) cos(w q' + b)`` over
    frequencies ``w`` drawn from its spectrum and phases ``b`` drawn evenly.  ``K``
    draws, ``phi_k = sqrt(2 / K) cos(w_k q / l + b_k)``, make a linear model whose
    covariance is that of the process with an error of order ``K^-1/2``.  The spectrum is
    normal for the RBF kernel and Student's t with five degrees of freedom for
    Matern-5/2.

    ``K`` functions follow ``K`` numbers.  Forces bring ``D`` of them a structure, so
    with more than ``K / (1 + D)`` structures the model must compromise, which the
    process never does; the misfit then grows and the forces are no longer exact at the
    data.

Algorithm:
    The draws are made once from ``seed``.  The length scale is looked for on a grid of
    the prior of its logarithm, walking downhill from the present one, and only when
    :meth:`~srxnkit.surrogate.linear_regression.LinearSurrogate.fit` is asked to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .coordinates import CartesianCoordinates, CoordinateMap
from .kernels import KERNELS
from .linear_regression import ActivationFeatures, LinearSettings, LinearSurrogate

if TYPE_CHECKING:
    from ..saddles.objective import Objective

__all__ = ["FourierSettings", "RandomFourierRegression"]

#: a step of the grid of length scales, in standard deviations of the prior
GRID_STEP = 0.25


@dataclass(frozen=True)
class FourierSettings(LinearSettings):
    """What :class:`RandomFourierRegression` assumes.

    Attributes:
        count: the number of functions ``K``.
        kernel: ``"rbf"`` or ``"matern52"``.
        length_A: median of the prior of the length scale, as a move of one
            coordinate, A, converted to the unit of the coordinates at the first point.
        length_log_sd: its standard deviation, of the logarithm.
        seed: of the draws.
    """

    count: int = 500
    kernel: str = "rbf"
    length_A: float = 1.0
    length_log_sd: float = 0.5
    seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {sorted(KERNELS)}")
        check_settings(positive=dict(count=self.count, length_A=self.length_A,
                                     length_log_sd=self.length_log_sd))


class RandomFourierRegression(LinearSurrogate):
    """Bayesian linear regression on random Fourier features.

    Args:
        coordinates: what the features are functions of; Cartesian by default.
        prior: a cheap objective whose difference to the true one is learned.
        settings: what is assumed.
    """

    def __init__(self, coordinates: CoordinateMap | None = None,
                 prior: Objective | None = None,
                 settings: FourierSettings = FourierSettings()):
        super().__init__(coordinates or CartesianCoordinates(), prior, settings)
        self.inner, self._place = self.coordinates, 0
        self.length = np.nan

    def _draw(self, x):
        """Frequencies and phases, now that the number of coordinates is known."""
        s, q = self.settings, self.inner.features(x).shape[1]
        rng = np.random.default_rng(s.seed)
        self._frequencies = rng.normal(size=(s.count, q))
        if s.kernel == "matern52":
            self._frequencies /= np.sqrt(rng.chisquare(5, size=(s.count, 1)) / 5.0)
        self._phases = rng.uniform(0.0, 2.0 * np.pi, s.count)
        self._median = s.length_A * max(self.inner.features_per_angstrom(x), 1.0e-8)
        self._at(0)

    def _length_at(self, place):
        return self._median * np.exp(GRID_STEP * self.settings.length_log_sd * place)

    def _features_at(self, place):
        return ActivationFeatures(self.inner, self._frequencies / self._length_at(place),
                                  self._phases, "cos", np.sqrt(2.0 / self.settings.count))

    def _at(self, place):
        self._place, self.length = place, float(self._length_at(place))
        self.coordinates = self._features_at(place)

    def fit(self, optimize: bool = True) -> None:
        """As that of :class:`~srxnkit.surrogate.linear_regression.LinearSurrogate`,
        with the length scale among what is looked for."""
        if self.observations and not hasattr(self, "_phases"):
            self._draw(self.observations[0].x)
        super().fit(optimize)

    def _optimize(self):
        tried = {}

        def value(place):
            if place not in tried:
                rows = (self._rows if place == self._place else self._design(
                    self._features_at(place), self.observations))
                least, *rest = self._likelihood(rows)
                tried[place] = (least + 0.5 * (GRID_STEP * place) ** 2, *rest, rows)
            return tried[place][0]

        # the prior's own middle too: from a poor start the way down may end early
        ends = []
        for place in {self._place, 0}:
            step = 1 if value(place + 1) < value(place) else -1
            while abs(place + step) <= 3.0 / GRID_STEP and value(place + step) < value(place):
                place += step
            ends.append(place)
        best = min(ends, key=value)
        _, self.amplitude_eV, self.misfit, self._rows = tried[best]
        self._at(best)
