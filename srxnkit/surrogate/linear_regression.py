"""Bayesian linear regression of energies and forces on fixed functions of a structure.

Physics:
    ``E(x) = E_prior(x) + E_ref + a (c w_0 + sum_k w_k phi_k(x))`` with weights of unit
    variance: ``a`` (eV) is the amplitude and ``c`` how much larger the constant may be.
    A force is linear in the same weights, ``-J^T w`` with ``J = d phi / dx``, so an
    energy gives one row of the design matrix and the forces give ``D``.  What the ``K``
    functions cannot express is not noise, but it has to go somewhere: ``misfit``
    multiplies the noise of all observations and is found with ``a``.

Algorithm:
    With the rows ``B`` and values ``y`` divided by their noise, the precision matrix of
    the weights is ``A = B^T B + 1 / a^2 = R^T R``.  Only ``R`` and ``R^-T B^T y`` are
    kept.  A structure adds ``1 + D`` rows, each a rank-one change of ``A``; orthogonal
    rotations (LAPACK ``tpqrt``) work them into ``R`` in ``O((1 + D) K^2)``, however many
    structures are known.  This is the Sherman-Morrison update of ``A^-1`` in another
    form.  ``A`` itself is never formed, so an error grows with the square root of its
    condition number, which is 1e8 and more at the noise of a computed force.  Then::

        w = R^-1 (R^-T B^T y),    variance of phi^T w = |R^-T phi|^2

    Amplitude and misfit maximize the marginal likelihood times log-normal priors, on a
    grid: one eigendecomposition, of the smaller of ``B B^T`` and ``B^T B``, gives the
    likelihood at every point of it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .coordinates import CoordinateMap
from .model import ObservationSettings, SurrogateModel

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..saddles.objective import Objective

__all__ = ["ACTIVATIONS", "ActivationFeatures", "LinearSettings", "LinearSurrogate"]


def _cosine(z):
    c = np.cos(z)
    return c, -np.sin(z), -c


def _tanh(z):
    t = np.tanh(z)
    slope = 1.0 - t * t
    return t, slope, -2.0 * t * slope


#: functions of one number with their first two derivatives
ACTIVATIONS: dict[str, Callable] = {"cos": _cosine, "tanh": _tanh}


class ActivationFeatures(CoordinateMap):
    """``phi(x) = scale g(W q(x) + b)``: one layer of a network with fixed weights.

    Args:
        inner: the coordinates ``q``, ``Q`` of them.
        weights: ``(K, Q)``, in the inverse unit of ``q``.
        bias: ``(K,)``.
        activation: ``"cos"`` or ``"tanh"``.
        scale: a common factor.
    """

    def __init__(self, inner: CoordinateMap, weights: ArrayLike, bias: ArrayLike,
                 activation: str = "tanh", scale: float = 1.0):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.inner, self.scale = inner, float(scale)
        self.weights, self.bias = np.asarray(weights, float), np.asarray(bias, float)
        if self.weights.shape[:1] != self.bias.shape:
            raise ValueError("one bias for each row of the weights")
        self.function = ACTIVATIONS[activation]
        self.rigid_invariant = inner.rigid_invariant

    def _parts(self, x):
        return [self.scale * part for part in self.function(
            self.inner.features(x) @ self.weights.T + self.bias)]

    def features(self, x: np.ndarray) -> np.ndarray:
        """``phi``, ``(I, K)``."""
        return self._parts(x)[0]

    def pullback(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``J^T w``, ``(I, D)``."""
        return self.inner.pullback(x, (np.atleast_2d(weights) * self._parts(x)[1])
                                   @ self.weights)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """``d phi / dx``, ``(K, D)``."""
        return self._parts(x)[1][0][:, None] * (self.weights @ self.inner.jacobian(x))

    def weighted_curvature(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``sum_k w_k d2 phi_k / dx2``, ``(D, D)``."""
        _, first, second = (part[0] for part in self._parts(x))
        w, rows = np.ravel(weights), self.weights @ self.inner.jacobian(x)
        return rows.T @ ((w * second)[:, None] * rows) + self.inner.weighted_curvature(
            x, (w * first) @ self.weights)


@dataclass(frozen=True)
class LinearSettings(ObservationSettings):
    """What is assumed of the weights, beside how structures are entered
    (:class:`~srxnkit.surrogate.model.ObservationSettings`).

    Attributes:
        amplitude_eV: median of the prior of the amplitude, eV.
        amplitude_log_sd: its standard deviation, of the logarithm.
        constant_ratio: how much larger than the amplitude the constant may be.
        misfit_log_sd: standard deviation of the logarithm of the misfit, which is one
            or more.
    """

    amplitude_eV: float = 1.0
    amplitude_log_sd: float = 1.0
    constant_ratio: float = 10.0
    misfit_log_sd: float = 2.0

    def __post_init__(self) -> None:
        super().__post_init__()
        check_settings(positive={name: getattr(self, name) for name in (
            "amplitude_eV", "amplitude_log_sd", "constant_ratio", "misfit_log_sd")})


class LinearSurrogate(SurrogateModel):
    """The posterior surface of the weights; an objective as every model is.

    Args:
        features: the functions ``phi``, with their derivatives.
        prior: a cheap objective whose difference to the true one is learned.
        settings: what is assumed.
    """

    def __init__(self, features: CoordinateMap, prior: Objective | None = None,
                 settings: LinearSettings = LinearSettings()):
        super().__init__(features, prior, settings)
        self.amplitude_eV, self.misfit = settings.amplitude_eV, 1.0
        self._reset()

    def _reset(self):
        self._rows = self._values = self._sd = self._root = None
        self._known = 0

    # ---- the regression

    def _design(self, features, observations):
        """``(M (1 + D), 1 + K)`` rows of energies and gradients."""
        blocks = []
        for o in observations:
            j = features.jacobian(o.x)
            rows = np.zeros((1 + o.x.size, 1 + len(j)))
            rows[0, 0], rows[0, 1:] = self.settings.constant_ratio, features.features(o.x)[0]
            rows[1:, 1:] = j.T
            blocks.append(rows)
        return np.concatenate(blocks)

    def _choices(self) -> list[CoordinateMap]:
        """The functions to choose from by their likelihood, the present ones first."""
        return [self.coordinates]

    def fit(self, optimize: bool = True) -> None:
        """Condition the surface on the observations.

        Args:
            optimize: look for amplitude, misfit and functions anew, in
                ``O(M D K min(M D, K))``; otherwise the structures added since the last
                call are worked in, ``O((1 + D) K^2)`` each.
        """
        if not self.observations:
            raise ValueError("nothing observed yet")
        new = self.observations[self._known:]
        fresh = None
        if new:
            left = self._to_learn(new)
            if not self._known:
                self._reference_eV = left[0, 0]
            left[:, 0] -= self._reference_eV
            sd = np.concatenate([[o.noise_energy_eV] + [o.noise_force_eV_A] * o.x.size
                                 for o in new])
            fresh = self._design(self.coordinates, new), left.ravel(), sd
            old = (self._rows, self._values, self._sd)
            self._rows, self._values, self._sd = fresh if not self._known else (
                np.concatenate(pair) for pair in zip(old, fresh))
            self._known = len(self.observations)
        if optimize:
            self._optimize()
        if optimize or self._root is None:
            self._root = np.asfortranarray(np.diag(
                np.append(np.full(self._rows.shape[1], 1.0 / self.amplitude_eV), 0.0)))
            fresh = self._rows, self._values, self._sd
        if fresh is not None:
            self._absorb(*fresh)
        self._solve()

    def _absorb(self, rows, values, sd):
        """Rotate rows into the triangular root, whose last column is the values'."""
        from scipy.linalg import lapack
        scaled = np.asfortranarray(np.column_stack([rows, values]) / (self.misfit * sd)[:, None])
        self._root, _, _, info = lapack.dtpqrt(0, min(32, len(self._root)), self._root,
                                               scaled, overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f"tpqrt refused argument {-info}")

    def _solve(self):
        from scipy.linalg import solve_triangular
        weights = solve_triangular(self._root[:-1, :-1], self._root[:-1, -1])
        self.mean_eV = float(self._reference_eV + self.settings.constant_ratio * weights[0])
        self.weights = weights[1:]

    def _likelihood(self, rows: np.ndarray) -> tuple[float, float, float]:
        """The least of minus the log of likelihood times priors, up to a constant, with
        the amplitude (eV) and the misfit it has there."""
        s = self.settings
        b, y = rows / self._sd[:, None], self._values / self._sd
        if len(b) <= b.shape[1]:
            size, vectors = np.linalg.eigh(b @ b.T)
            size, along = np.maximum(size, 0.0), vectors.T @ y
        else:
            size, vectors = np.linalg.eigh(b.T @ b)
            keep = size > 1.0e-13 * size[-1]
            size = size[keep]
            along = (vectors[:, keep].T @ (b.T @ y)) / np.sqrt(size)
        rest, others = max(float(y @ y - along @ along), 0.0), y.size - size.size
        pull = np.linspace(-3.0, 3.0, 31)
        amplitude = s.amplitude_eV * np.exp(s.amplitude_log_sd * pull)
        misfit = np.logspace(0.0, 4.0, 25)
        c2 = misfit[:, None] ** 2
        spread = c2[..., None] + amplitude[None, :, None] ** 2 * size
        value = 0.5 * ((along**2 / spread).sum(axis=2) + rest / c2
                       + np.log(spread).sum(axis=2) + others * np.log(c2)
                       + pull**2 + (np.log(misfit)[:, None] / s.misfit_log_sd) ** 2)
        i, j = np.unravel_index(int(np.argmin(value)), value.shape)
        return float(value[i, j]), float(amplitude[j]), float(misfit[i])

    def _optimize(self):
        best = None
        for features in self._choices():
            rows = (self._rows if features is self.coordinates
                    else self._design(features, self.observations))
            found = self._likelihood(rows)
            if best is None or found[0] < best[0]:
                best = (*found, features, rows)
        _, self.amplitude_eV, self.misfit, self.coordinates, self._rows = best

    # ---- the posterior

    def _residual(self, x):
        energy = self.mean_eV + self.coordinates.features(x) @ self.weights
        return energy, -self.coordinates.pullback(
            x, np.broadcast_to(self.weights, (len(x), self.weights.size)))

    def _residual_hessian(self, x):
        return self.coordinates.weighted_curvature(x, self.weights)

    def variances(self, x: ArrayLike) -> tuple[float, np.ndarray]:
        """Of the energy, eV^2, and of each force component, (eV/A)^2, at one point."""
        from scipy.linalg import solve_triangular
        x = np.asarray(x, float).ravel()
        rows = np.empty((1 + x.size, 1 + self.weights.size))
        rows[:, 0] = 0.0
        rows[0, 0], rows[0, 1:] = self.settings.constant_ratio, self.coordinates.features(x)[0]
        rows[1:, 1:] = self.coordinates.jacobian(x).T
        half = solve_triangular(self._root[:-1, :-1], rows.T, trans="T")
        variance = (half**2).sum(axis=0)
        return float(variance[0]), variance[1:]
