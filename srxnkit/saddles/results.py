"""What the searches return.

Plain records with arrays.  A record states whether its own convergence
criterion was met (``converged``) and nothing more: whether a converged saddle
is the right one is a separate judgment, made by
:mod:`srxnkit.validation.transition_checks` from an independent vibrational analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["MinimizationResult", "MinimumResult", "NEBResult", "SaddleResult"]


@dataclass
class MinimizationResult:
    """A relaxation. ``escaped_saddles`` counts the times it stopped on a
    stationary point with a negative curvature and was displaced off it
    (only a descent asked for true minima tests this; zero otherwise)."""

    x: np.ndarray
    energy_eV: float
    forces: np.ndarray
    converged: bool
    steps: int
    force_calls: int
    escaped_saddles: int = 0

    @property
    def fmax(self) -> float:
        """The largest force on an atom, eV/A."""
        from .objective import max_atom_norm
        return max_atom_norm(self.forces)


@dataclass
class SaddleResult:
    """A converged or abandoned search for a first-order saddle.

    ``curvature_eV_A2`` and ``mode`` are the lowest-curvature direction as the
    method itself last estimated it -- in Cartesian coordinates, unit length.
    ``reason`` says why the search stopped when it did not converge.
    ``escaped_modes`` counts the soft negative modes beside the reaction mode
    the search was pushed off (:func:`~srxnkit.saddles.following.\
leave_extra_negative_modes`).  ``hessian_refreshes`` counts the times a
    Hessian that no longer described the surface was computed anew.
    """

    method: str
    x: np.ndarray
    energy_eV: float
    forces: np.ndarray
    curvature_eV_A2: float
    mode: np.ndarray
    converged: bool
    steps: int
    force_calls: int
    reason: str = ""
    history: list = field(default_factory=list)
    start_energy_eV: float | None = None
    escaped_modes: int = 0
    hessian_refreshes: int = 0

    @property
    def fmax(self) -> float:
        """The largest force on an atom, eV/A."""
        from .objective import max_atom_norm
        return max_atom_norm(self.forces)


@dataclass
class MinimumResult:
    """An eigenmode-following relaxation: minimize, test, displace, repeat.

    ``cycles`` holds one entry per test of the lowest curvature; a cycle that
    found a negative one also records the displacement it made and the energy
    each sign reached.
    """

    x: np.ndarray
    energy_eV: float
    forces: np.ndarray
    lowest_curvature_eV_A2: float
    converged: bool
    force_calls: int
    cycles: list = field(default_factory=list)
    reason: str = ""

    @property
    def fmax(self) -> float:
        """The largest force on an atom, eV/A."""
        from .objective import max_atom_norm
        return max_atom_norm(self.forces)

    @property
    def escaped_saddles(self) -> int:
        """How many times it came to rest on a saddle and was pushed off."""
        return sum(1 for cycle in self.cycles if cycle.get("displaced"))


@dataclass
class NEBResult:
    """A relaxed band: every image, its energy, and the tangent through it."""

    images: list
    energies_eV: np.ndarray
    forces: list
    tangents: list
    climbing_index: int | None
    converged: bool
    steps: int
    force_calls: int
    spring_eV_A2: float
    history: list = field(default_factory=list)
    #: why the climbing image was switched off before the band converged
    #: (the band settings' ``climb_stretch_limit``),
    #: ``None`` if it never was
    climb_stopped: str | None = None

    @property
    def peak_index(self) -> int:
        """Of the highest image, the ends counted."""
        return int(np.argmax(self.energies_eV))

    @property
    def forward_barrier_eV(self) -> float:
        """The highest image over the first."""
        return float(self.energies_eV.max() - self.energies_eV[0])

    @property
    def reverse_barrier_eV(self) -> float:
        """The highest image over the last."""
        return float(self.energies_eV.max() - self.energies_eV[-1])

    @property
    def reaction_energy_eV(self) -> float:
        """The last image over the first."""
        return float(self.energies_eV[-1] - self.energies_eV[0])

    def reaction_coordinate(self) -> np.ndarray:
        """The length of the path up to each image."""
        steps = [np.linalg.norm(b - a) for a, b in zip(self.images, self.images[1:])]
        return np.concatenate([[0.0], np.cumsum(steps)])
