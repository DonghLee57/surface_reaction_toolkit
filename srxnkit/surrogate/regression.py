"""An energy surface learned from energies and forces, with its uncertainty.

Physics:
    The surface is ``E(x) = E_prior(x) + m + f(x)``: a cheap surface that is known, a
    constant, and what is left, ``f``, a Gaussian process with covariance
    ``k(q(x), q(x'))``.  Derivatives of a Gaussian process are jointly Gaussian with
    it, so forces are observations as energies are.  What enters is the residual
    *gradient* ``-(F - F_prior)``; the covariances below are those of gradients, and
    the sign is turned once, where a force is handed out.  With ``C`` the covariance
    of the observations with noise and ``y`` the residuals::

        E(x)  = E_prior + m + k_E^T alpha,      alpha = C^-1 (y - m 1)
        F(x)  = F_prior - grad k_E^T alpha
        H(x)  = H_prior + J^T H_q J + sum_k (dE/dq_k) d2q_k/dx2

    ``m`` is the generalized least-squares constant, so the zero of energy does not
    matter, and its own uncertainty is in the variances.

Algorithm:
    The covariance of ``M`` structures with ``D`` coordinates is a matrix of side
    ``M (1 + D)``, factored by Cholesky in ``O(M^3 D^3)``.  A structure added with the
    same hyperparameters extends the factor in ``O(M^2 D^3)``.  A mean costs ``O(M Q)``
    and a variance ``O(M^2 D^3)``.  The length scale and the amplitude maximize the
    likelihood times log-normal priors, with analytic gradients: with a few points the
    likelihood alone runs to a length of zero or infinity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from ..saddles.curvature import finite_difference_hessian
from ..saddles.objective import max_atom_norm
from .coordinates import CartesianCoordinates, CoordinateMap
from .kernels import KERNELS

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..saddles.objective import Objective

__all__ = ["Observation", "RegressionSettings", "SurrogateSurface", "Uncertainty"]


@dataclass(frozen=True)
class RegressionSettings:
    """What is assumed of the surface before anything is known.

    Attributes:
        kernel: ``"rbf"`` or ``"matern52"``.
        constant_mean: fit the constant ``m``; ``False`` takes zero, which makes the
            result depend on the zero of energy.
        length_A: median of the prior of the length scale, as a move of one
            coordinate, A.  Features in another unit are converted at the first point.
        length_log_sd: its standard deviation, of the logarithm.
        amplitude_eV: median of the prior of the standard deviation of ``f``, eV.
        amplitude_log_sd: its standard deviation, of the logarithm.
        noise_energy_eV: standard deviation of an energy observed, eV.
        noise_force_eV_A: of a force component observed, eV/A.
        min_separation_A: a structure with no atom farther than this from one known
            takes its place.
        energy_cap_eV: an energy more than this above the first one observed is
            entered as this much, with half of it as its noise.
        force_cap_eV_A: a force on an atom above this is scaled down to it, the noise
            of the structure half of it.
    """

    kernel: str = "rbf"
    constant_mean: bool = True
    length_A: float = 1.0
    length_log_sd: float = 0.5
    amplitude_eV: float = 1.0
    amplitude_log_sd: float = 1.0
    noise_energy_eV: float = 1.0e-4
    noise_force_eV_A: float = 1.0e-3
    min_separation_A: float = 1.0e-3
    energy_cap_eV: float = 10.0
    force_cap_eV_A: float = 30.0

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {sorted(KERNELS)}")
        check_settings(positive={name: getattr(self, name) for name in (
            "length_A", "length_log_sd", "amplitude_eV", "amplitude_log_sd",
            "noise_energy_eV", "noise_force_eV_A", "energy_cap_eV", "force_cap_eV_A")},
            not_negative=dict(min_separation_A=self.min_separation_A))


@dataclass
class Observation:
    """One evaluated structure: ``x`` (A), the energy (eV) and forces (eV/A) as
    entered, their noise, and whether they were ``capped``."""

    x: np.ndarray
    energy_eV: float
    forces: np.ndarray
    noise_energy_eV: float
    noise_force_eV_A: float
    capped: bool = False


@dataclass(frozen=True)
class Uncertainty:
    """Of the surrogate at one structure.

    Attributes:
        energy_eV: standard deviation of the energy.
        force_trace: trace of the covariance of the forces, (eV/A)^2.
        force_eV_A: the largest over the atoms of the square root of the trace over
            its three components: on the scale of ``fmax``.
    """

    energy_eV: float
    force_trace: float
    force_eV_A: float


def _covariance(kernel, geometry, length: float, with_slope: bool = False) -> tuple:
    """Covariance of unit variance of (energy, gradient) between two sets of points,
    ``(Ma (1+D), Mb (1+D))``, and with ``with_slope`` its derivative by ``log length``."""
    u0, a1, a2, b = geometry
    ma, mb, da = a1.shape
    db = a2.shape[2]
    u = u0 / length**2
    g, g1, g2, rg3 = kernel.derivatives(u)
    l2 = length**2
    outer = a1[:, :, :, None] * a2[:, :, None, :]

    def assembled(value, first, second, flat):
        k = np.empty((ma, 1 + da, mb, 1 + db))
        k[:, 0, :, 0] = value
        k[:, 0, :, 1:] = -2.0 * first[:, :, None] * a2 / l2
        k[:, 1:, :, 0] = (2.0 * first[:, :, None] * a1 / l2).transpose(0, 2, 1)
        k[:, 1:, :, 1:] = -(4.0 / l2**2 * second[:, :, None, None] * outer
                            + 2.0 / l2 * flat[:, :, None, None] * b).transpose(0, 2, 1, 3)
        return k.reshape(ma * (1 + da), mb * (1 + db))

    k = assembled(g, g1, g2, g1)
    if not with_slope:
        return k, None
    # u goes as length^-2, and each displacement beside it as length^-1
    first = -2.0 * u * g2 - 2.0 * g1
    return k, assembled(-2.0 * u * g1, first, -2.0 * np.sqrt(u) * rg3 - 4.0 * g2, first)


def _cholesky(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """The lower factor, and the jitter added to the diagonal, relative to its mean:
    none, or the least power of ten from 1e-12 that makes the matrix definite."""
    mean = float(np.trace(matrix)) / len(matrix)
    for jitter in (0.0, *(10.0**k for k in range(-12, -2))):
        try:
            return np.linalg.cholesky(matrix + jitter * mean * np.eye(len(matrix))), jitter
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("the covariance is not positive definite with a jitter "
                                "of 1e-3 of its diagonal")


class SurrogateSurface:
    """The posterior surface; called as an objective it returns energy and forces.

    Args:
        coordinates: the features; the Cartesian coordinates by default.
        prior: a cheap objective ``x -> (energy eV, forces eV/A)`` over the same
            coordinates.  An attribute ``hessian(x)``, eV/A^2, is used if it has one,
            else its forces are differenced.  ``prior_calls`` counts its calls.
        settings: what is assumed.

    A surface with observations is ready after :meth:`fit`.
    """

    def __init__(self, coordinates: CoordinateMap | None = None,
                 prior: Objective | None = None,
                 settings: RegressionSettings = RegressionSettings()):
        self.coordinates = coordinates or CartesianCoordinates()
        self.settings = settings
        self.kernel = KERNELS[settings.kernel]
        self.observations: list[Observation] = []
        self.jitter = 0.0
        self.prior_calls = 0
        self._prior = prior
        self._length_median = None
        self.amplitude_eV = settings.amplitude_eV
        self.length = np.nan
        self._reset()

    # ---- observations

    def _reset(self):
        self._q = self._j = self._prior_values = self._factor = None

    def prior(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy (eV) and forces (eV/A) of the prior surface alone."""
        if self._prior is None:
            return 0.0, np.zeros(np.size(x))
        self.prior_calls += 1
        energy, forces = self._prior(np.asarray(x, float).ravel())
        return float(energy), np.asarray(forces, float).ravel()

    def prior_hessian(self, x: np.ndarray) -> np.ndarray:
        """The Hessian of the prior surface, eV/A^2."""
        if self._prior is None:
            return np.zeros((np.size(x), np.size(x)))
        own = getattr(self._prior, "hessian", None)
        return np.asarray(own(x), float) if own else finite_difference_hessian(
            self.prior, x, 1.0e-3)[0]

    def add(self, x: ArrayLike, energy: float, forces: ArrayLike) -> str:
        """Enter an evaluated structure; :meth:`fit` is needed after it.

        Returns:
            ``"added"``; ``"replaced"`` where a structure nearer than
            ``min_separation_A`` was known, whose place it takes; ``"capped"`` where
            the energy or a force was above its cap, or no number, and was entered as
            the cap with a noise as large as half of it.
        """
        s = self.settings
        x = np.asarray(x, float).ravel().copy()
        f = np.asarray(forces, float).ravel().copy()
        entry = Observation(x, float(energy), f, s.noise_energy_eV, s.noise_force_eV_A)
        base = self.observations[0].energy_eV if self.observations else None
        numbers = np.isfinite(energy) and np.isfinite(f).all()
        if not numbers and base is None:
            raise ValueError("the first structure entered has no finite energy and forces")
        if not numbers or (base is not None and energy - base > s.energy_cap_eV) or (
                max_atom_norm(f) > s.force_cap_eV_A):
            entry.capped = True
            over = max_atom_norm(f) if numbers else np.inf
            entry.forces = f * min(1.0, s.force_cap_eV_A / over) if numbers else np.zeros(x.size)
            entry.noise_force_eV_A = (0.5 if numbers else 10.0) * s.force_cap_eV_A
            if base is not None:
                entry.energy_eV = base + min(energy - base if numbers else np.inf,
                                             s.energy_cap_eV)
            entry.noise_energy_eV = 0.5 * s.energy_cap_eV
        near = self.nearest(x) if self.observations else (None, np.inf)
        if near[1] < s.min_separation_A:
            self.observations[near[0]] = entry
            self._reset()
            return "replaced"
        self.observations.append(entry)
        return "capped" if entry.capped else "added"

    def nearest(self, x: np.ndarray) -> tuple[int, float]:
        """The index of the nearest structure known and the largest move of an atom
        from it, A."""
        gaps = [max_atom_norm(np.ravel(x) - o.x) for o in self.observations]
        k = int(np.argmin(gaps))
        return k, gaps[k]

    # ---- the regression

    def _geometry(self, qa, ja, qb, jb):
        delta = qa[:, None, :] - qb[None, :, :]
        ma, mb, d = len(qa), len(qb), ja.shape[2]
        products = (ja.transpose(0, 2, 1).reshape(ma * d, -1)
                    @ jb.transpose(0, 2, 1).reshape(mb * d, -1).T)
        return ((delta**2).sum(axis=2), np.einsum("mnq,mqi->mni", delta, ja),
                np.einsum("mnq,nqi->mni", delta, jb),
                products.reshape(ma, d, mb, d).transpose(0, 2, 1, 3))

    def _noise(self, observations):
        d = observations[0].x.size
        return np.concatenate([[o.noise_energy_eV**2] + [o.noise_force_eV_A**2] * d
                               for o in observations])

    def fit(self, optimize: bool = True) -> None:
        """Condition the surface on the observations.

        Args:
            optimize: look for new hyperparameters; otherwise the present ones are
                kept, and structures added since the last call extend the factor.
        """
        if not self.observations:
            raise ValueError("nothing observed yet")
        known = 0 if self._q is None else len(self._q)
        new = self.observations[known:]
        if new:
            q = self.coordinates.features(np.array([o.x for o in new]))
            j = np.array([self.coordinates.jacobian(o.x) for o in new])
            prior = [self.prior(o.x) for o in new]
            values = np.array([[o.energy_eV - e, *(f - o.forces)]
                               for o, (e, f) in zip(new, prior)])
            if known:
                q, j = np.concatenate([self._q, q]), np.concatenate([self._j, j])
                values = np.concatenate([self._prior_values, values])
            self._q, self._j, self._prior_values = q, j, values
        if self._length_median is None:
            self._length_median = self.settings.length_A * max(
                self.coordinates.features_per_angstrom(self.observations[0].x), 1.0e-8)
            self.length = self._length_median
        if optimize:
            self._optimize()
        if optimize or self._factor is None or not new:
            k = self._covariance_of(slice(None), slice(None))
            k[np.diag_indices_from(k)] += self._noise(self.observations)
            self._factor, self.jitter = _cholesky(k)
        else:
            self._extend(known)
        self._solve()

    def _covariance_of(self, rows, columns):
        k, _ = _covariance(self.kernel, self._geometry(
            self._q[rows], self._j[rows], self._q[columns], self._j[columns]), self.length)
        return self.amplitude_eV**2 * k

    def _extend(self, known):
        """The factor with the rows of the structures after ``known`` added."""
        from scipy.linalg import solve_triangular
        old, new = slice(0, known), slice(known, None)
        side = solve_triangular(self._factor, self._covariance_of(old, new), lower=True)
        corner = self._covariance_of(new, new)
        corner[np.diag_indices_from(corner)] += self._noise(self.observations[known:])
        low, jitter = _cholesky(corner - side.T @ side)
        self.jitter = max(self.jitter, jitter)
        n, m = len(self._factor), len(low)
        factor = np.zeros((n + m, n + m))
        factor[:n, :n], factor[n:, :n], factor[n:, n:] = self._factor, side.T, low
        self._factor = factor

    def _constant(self, solve, y):
        """The generalized least-squares constant, ``C^-1 1`` and ``1^T C^-1 1``."""
        ones = np.zeros(y.size)
        ones[::y.size // len(self.observations)] = 1.0
        weights = solve(ones)
        precision = float(ones @ weights)
        mean = float(weights @ y) / precision if self.settings.constant_mean else 0.0
        return mean, ones, weights, precision

    def _solve(self):
        from scipy.linalg import cho_solve
        y = self._prior_values.ravel()
        self.mean_eV, ones, self._ones_weights, self._precision = self._constant(
            lambda v: cho_solve((self._factor, True), v), y)
        alpha = cho_solve((self._factor, True), y - self.mean_eV * ones)
        alpha = alpha.reshape(len(self._q), -1)
        self._alpha = self.amplitude_eV**2 * alpha[:, 0]
        self._pushed = self.amplitude_eV**2 * np.einsum("mqd,md->mq", self._j, alpha[:, 1:])

    def negative_log_posterior(self, parameters: ArrayLike) -> tuple[float, np.ndarray]:
        """Minus the log of likelihood times priors, up to a constant, and its gradient.

        Args:
            parameters: ``(log length, log amplitude)``, the length in the unit of the
                features, the amplitude in eV.
        """
        from scipy.linalg import cho_solve
        s = self.settings
        length, amplitude = np.exp(np.asarray(parameters, float))
        k, slope = _covariance(self.kernel, self._geometry_known(), length, True)
        k *= amplitude**2
        slope *= amplitude**2
        c = k.copy()
        c[np.diag_indices_from(c)] += self._noise(self.observations)
        low, _ = _cholesky(c)
        inverse = cho_solve((low, True), np.eye(len(low)))
        y = self._prior_values.ravel()
        mean, ones, _, _ = self._constant(lambda v: inverse @ v, y)
        rest = y - mean * ones
        alpha = inverse @ rest
        pulls = np.array([(np.log(length / self._length_median)) / s.length_log_sd,
                          np.log(amplitude / s.amplitude_eV) / s.amplitude_log_sd])
        value = 0.5 * rest @ alpha + np.log(np.diag(low)).sum() + 0.5 * pulls @ pulls
        inside = inverse - np.outer(alpha, alpha)
        gradient = np.array([0.5 * (inside * slope).sum(), (inside * k).sum()])
        return float(value), gradient + pulls / (s.length_log_sd, s.amplitude_log_sd)

    def _geometry_known(self):
        if getattr(self, "_known_geometry", (None,))[0] is not self._q:
            self._known_geometry = (self._q, self._geometry(self._q, self._j,
                                                            self._q, self._j))
        return self._known_geometry[1]

    def _optimize(self):
        from scipy.optimize import minimize
        s = self.settings
        center = np.log([self._length_median, s.amplitude_eV])
        width = 3.0 * np.array([s.length_log_sd, s.amplitude_log_sd])
        starts = [center, np.log([self.length, self.amplitude_eV])]
        if np.allclose(*starts):
            starts = starts[:1]
        found = [minimize(self.negative_log_posterior, p, jac=True, method="L-BFGS-B",
                          bounds=list(zip(center - width, center + width)),
                          options=dict(maxiter=30, ftol=1.0e-6)) for p in starts]
        best = min(found, key=lambda r: r.fun)
        self.length, self.amplitude_eV = (float(v) for v in np.exp(best.x))

    # ---- the posterior

    def evaluate(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Energies ``(I,)``, eV, and forces ``(I, D)``, eV/A, of ``(I, D)`` structures."""
        x = np.atleast_2d(np.asarray(x, float))
        energy, slope = self._in_features(self.coordinates.features(x))
        forces = -self.coordinates.pullback(x, slope)
        if self._prior is not None:
            for k, point in enumerate(x):
                e, f = self.prior(point)
                energy[k] += e
                forces[k] += f
        return energy, forces

    def _in_features(self, q):
        """Mean of the residual surface and its gradient by the features."""
        d = (q[:, None, :] - self._q[None]) / self.length
        v = self._pushed / self.length
        g, g1, g2, _ = self.kernel.derivatives(np.einsum("imq,imq->im", d, d))
        b = np.einsum("imq,mq->im", d, v)
        energy = self.mean_eV + g @ self._alpha - 2.0 * (g1 * b).sum(axis=1)
        radial = 2.0 * g1 * self._alpha - 4.0 * g2 * b
        slope = np.einsum("im,imq->iq", radial, d) - 2.0 * g1 @ v
        return energy, slope / self.length

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """``(energy eV, forces eV/A)`` at one structure."""
        energy, forces = self.evaluate(x)
        return float(energy[0]), forces[0]

    def hessian(self, x: ArrayLike, prior_hessian: np.ndarray | None = None) -> np.ndarray:
        """The Hessian of the posterior mean, ``(D, D)``, eV/A^2.

        Args:
            x: ``(D,)`` coordinates, A.
            prior_hessian: that of the prior at ``x`` if it is known; computed if not.
        """
        x = np.asarray(x, float).ravel()
        q = self.coordinates.features(x)
        d = (q - self._q) / self.length
        v = self._pushed / self.length
        u = np.einsum("mq,mq->m", d, d)
        _, g1, g2, rg3 = self.kernel.derivatives(u)
        r = np.sqrt(u)
        unit = d / np.where(r > 0.0, r, 1.0)[:, None]
        b = np.einsum("mq,mq->m", d, v)
        j = self.coordinates.jacobian(x) / self.length
        dj, vj, ej = d @ j, v @ j, unit @ j
        mixed = (4.0 * g2)[:, None] * vj
        inner = (dj.T @ ((4.0 * self._alpha * g2)[:, None] * dj)
                 - dj.T @ ((8.0 * rg3 * b)[:, None] * ej) - mixed.T @ dj - dj.T @ mixed
                 + float((2.0 * self._alpha * g1 - 4.0 * g2 * b).sum()) * (j.T @ j))
        _, slope = self._in_features(q)
        inner = inner + self.coordinates.weighted_curvature(x, slope[0])
        inner = inner + (self.prior_hessian(x) if prior_hessian is None else prior_hessian)
        return 0.5 * (inner + inner.T)

    def uncertainty(self, x: ArrayLike) -> Uncertainty:
        """How well energy and forces are known at one structure."""
        from scipy.linalg import solve_triangular
        x = np.asarray(x, float).ravel()
        q, j = self.coordinates.features(x), self.coordinates.jacobian(x)[None]
        s2 = self.amplitude_eV**2
        cross = s2 * _covariance(self.kernel, self._geometry(self._q, self._j, q, j),
                                 self.length)[0]
        half = solve_triangular(self._factor, cross, lower=True)
        g1 = float(self.kernel.derivatives(np.zeros(1))[1][0])
        own = s2 * np.concatenate([[1.0], -2.0 * g1 / self.length**2 * (j[0]**2).sum(axis=0)])
        variance = own - (half**2).sum(axis=0)
        if self.settings.constant_mean:
            left = -self._ones_weights @ cross
            left[0] += 1.0
            variance += left**2 / self._precision
        variance = np.maximum(variance, 0.0)
        atoms = variance[1:].reshape(-1, 3).sum(axis=1)
        return Uncertainty(float(np.sqrt(variance[0])), float(variance[1:].sum()),
                           float(np.sqrt(atoms.max())))
