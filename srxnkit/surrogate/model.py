"""What every surrogate of an energy surface is: observations in, a surface out.

Physics:
    A surrogate is ``E(x) = E_prior(x) + f(x)`` with ``f`` learned from energies and
    forces together, and its own idea of how wrong it is.  Which ``f``, a Gaussian
    process or a linear model on fixed functions, is the business of the subclass; the
    searches (:mod:`~srxnkit.surrogate.two_stage_search`) use what is here only, so any
    model goes with any of them.

Algorithm:
    :meth:`SurrogateModel.update` enters one evaluated structure and conditions the
    model on it with the hyperparameters it has; :meth:`SurrogateModel.fit` may look for
    new ones.  :meth:`SurrogateModel.predict` returns energy, forces, their variances
    and the Hessian at one structure.  A model is itself an objective, ``x -> (energy
    eV, forces eV/A)`` over a flat ``3 n`` vector.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from ..saddles.curvature import finite_difference_hessian
from ..saddles.objective import CountedObjective, RigidProjector, max_atom_norm
from .coordinates import CartesianCoordinates, CoordinateMap

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..saddles.objective import Objective

__all__ = ["Observation", "ObservationSettings", "SurrogateModel", "SurrogatePrediction",
           "Uncertainty"]


@dataclass(frozen=True)
class ObservationSettings:
    """How evaluated structures are entered.

    Attributes:
        noise_energy_eV: standard deviation of an energy observed, eV.
        noise_force_eV_A: of a force component observed, eV/A.
        min_separation_A: a structure with no atom farther than this from one known
            takes its place.
        energy_cap_eV: an energy more than this above the first one observed is
            entered as this much, with half of it as its noise.
        force_cap_eV_A: a force on an atom above this is scaled down to it, the noise
            of the structure half of it.
    """

    noise_energy_eV: float = 1.0e-4
    noise_force_eV_A: float = 1.0e-3
    min_separation_A: float = 1.0e-3
    energy_cap_eV: float = 10.0
    force_cap_eV_A: float = 30.0

    def __post_init__(self) -> None:
        check_settings(positive={name: getattr(self, name) for name in (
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


@dataclass(frozen=True)
class SurrogatePrediction:
    """What a surrogate says of one structure of ``D`` coordinates.

    Attributes:
        energy: eV.
        forces: ``(D,)``, eV/A.
        energy_variance: eV^2.
        force_variance: ``(D,)``, of each component, (eV/A)^2.
        hessian: ``(D, D)`` second derivatives of ``energy``, eV/A^2.
    """

    energy: float
    forces: np.ndarray
    energy_variance: float
    force_variance: np.ndarray
    hessian: np.ndarray


class SurrogateModel(ABC):
    """A surface learned from energies and forces; called as an objective it returns
    ``(energy eV, forces eV/A)``.

    Args:
        coordinates: the features; the Cartesian coordinates by default.
        prior: a cheap objective ``x -> (energy eV, forces eV/A)`` over the same
            coordinates.  An attribute ``hessian(x)``, eV/A^2, is used if it has one,
            else its forces are differenced.  ``prior_calls`` counts its calls.
        settings: how structures are entered, and what else the subclass assumes.

    A model with observations is ready after :meth:`fit` or :meth:`update`.
    """

    def __init__(self, coordinates: CoordinateMap | None, prior: Objective | None,
                 settings: ObservationSettings):
        self.coordinates = coordinates or CartesianCoordinates()
        self.settings = settings
        self.observations: list[Observation] = []
        self.prior_calls = 0
        self._prior = prior

    # ---- of the subclass

    @abstractmethod
    def fit(self, optimize: bool = True) -> None:
        """Condition the surface on the observations.

        Args:
            optimize: look for new hyperparameters; otherwise the present ones are kept
                and only the structures added since the last call are worked in.
        """

    @abstractmethod
    def _reset(self) -> None:
        """Forget what was computed from the observations."""

    @abstractmethod
    def _residual(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The learned part: ``(I,)`` energies, eV, and ``(I, D)`` forces, eV/A."""

    @abstractmethod
    def _residual_hessian(self, x: np.ndarray) -> np.ndarray:
        """Its ``(D, D)`` second derivatives at one point, eV/A^2."""

    @abstractmethod
    def variances(self, x: ArrayLike) -> tuple[float, np.ndarray]:
        """Of the energy, eV^2, and of each force component, (eV/A)^2, at one point."""

    # ---- the prior

    @property
    def has_prior(self) -> bool:
        """Whether only the difference to a cheap surface is learned."""
        return self._prior is not None

    def project_prior(self, projector: RigidProjector) -> None:
        """Take rigid motion out of the prior's forces, as it is out of the oracle's."""
        if self._prior is not None:
            own = getattr(self._prior, "hessian", None)
            self._prior = CountedObjective(self._prior, projector)
            if own:
                self._prior.hessian = own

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

    # ---- observations

    def update(self, x: ArrayLike, energy: float, forces: ArrayLike) -> str:
        """Enter one structure and condition on it, the hyperparameters kept; returns
        what :meth:`add` does."""
        done = self.add(x, energy, forces)
        self.fit(optimize=False)
        return done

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

    def _to_learn(self, observations: list[Observation]) -> np.ndarray:
        """``(M, 1 + D)``: what the prior leaves of the energy, eV, and of the gradient,
        eV/A."""
        prior = [self.prior(o.x) for o in observations]
        return np.array([[o.energy_eV - e, *(f - o.forces)]
                         for o, (e, f) in zip(observations, prior)])

    # ---- the surface

    def evaluate(self, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Energies ``(I,)``, eV, and forces ``(I, D)``, eV/A, of ``(I, D)`` structures."""
        x = np.atleast_2d(np.asarray(x, float))
        energy, forces = self._residual(x)
        if self._prior is not None:
            for k, point in enumerate(x):
                e, f = self.prior(point)
                energy[k] += e
                forces[k] += f
        return energy, forces

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """``(energy eV, forces eV/A)`` at one structure."""
        energy, forces = self.evaluate(x)
        return float(energy[0]), forces[0]

    def hessian(self, x: ArrayLike, prior_hessian: np.ndarray | None = None) -> np.ndarray:
        """The Hessian of the mean, ``(D, D)``, eV/A^2.

        Args:
            x: ``(D,)`` coordinates, A.
            prior_hessian: that of the prior at ``x`` if it is known; computed if not.
        """
        x = np.asarray(x, float).ravel()
        h = self._residual_hessian(x) + (
            self.prior_hessian(x) if prior_hessian is None else prior_hessian)
        return 0.5 * (h + h.T)

    def predict(self, x: ArrayLike) -> SurrogatePrediction:
        """Energy, forces, their variances and the Hessian at one structure."""
        x = np.asarray(x, float).ravel()
        energy, forces = self(x)
        return SurrogatePrediction(energy, forces, *self.variances(x), self.hessian(x))

    def uncertainty(self, x: ArrayLike) -> Uncertainty:
        """How well energy and forces are known at one structure."""
        energy, forces = self.variances(x)
        return Uncertainty(float(np.sqrt(energy)), float(forces.sum()),
                           float(np.sqrt(forces.reshape(-1, 3).sum(axis=1).max())))
