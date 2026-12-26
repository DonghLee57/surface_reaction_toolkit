"""FIRE, as a stepper and as a minimizer.

The fast inertial relaxation engine (Bitzek et al., PRL 97, 170201 (2006)) needs
nothing but a force, which is why every search here uses it: the "force" a
dimer translation or a climbing image follows is a modified one with no energy
it is the gradient of, so a line search has nothing to search.  The stepper
keeps its own velocity so an algorithm can interleave steps with its own work
(rotating a dimer, refreshing a Lanczos mode) and call :meth:`Fire.reset` when
the direction it follows changes discontinuously.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .objective import as_counted, max_atom_norm
from .results import MinimizationResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

__all__ = ["Fire", "minimize"]


@dataclass
class Fire:
    """One FIRE trajectory.  Unit masses; ``max_step`` caps any atom's move."""

    dt: float = 0.1
    dt_max: float = 1.0
    max_step: float = 0.2
    n_min: int = 5
    f_inc: float = 1.1
    f_dec: float = 0.5
    alpha_start: float = 0.1
    f_alpha: float = 0.99
    _v: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_step <= 0.0 or self.dt <= 0.0:
            raise ValueError("FIRE needs a positive time step and step cap")
        self._dt0 = self.dt
        self.reset()

    def reset(self) -> None:
        """Forget the velocity: the next step starts from rest."""
        self._v = None
        self.alpha = self.alpha_start
        self.dt = self._dt0
        self._n_positive = 0

    def step(self, x: np.ndarray, forces: np.ndarray) -> np.ndarray:
        """The next coordinates from ``x`` and the ``forces`` there; the velocity is
        kept from call to call.
        """
        x = np.asarray(x, float)
        f = np.asarray(forces, float)
        if self._v is None or self._v.shape != f.shape:
            self._v = np.zeros_like(f)
        else:
            power = float(f @ self._v)
            if power > 0.0:
                fn = float(np.linalg.norm(f))
                vn = float(np.linalg.norm(self._v))
                if fn > 0.0:
                    self._v = (1.0 - self.alpha) * self._v + self.alpha * vn * f / fn
                if self._n_positive > self.n_min:
                    self.dt = min(self.dt * self.f_inc, self.dt_max)
                    self.alpha *= self.f_alpha
                self._n_positive += 1
            else:
                self._v[:] = 0.0
                self.alpha = self.alpha_start
                self.dt *= self.f_dec
                self._n_positive = 0
        self._v = self._v + self.dt * f
        dr = self.dt * self._v
        longest = max_atom_norm(dr)
        if longest > self.max_step:
            dr *= self.max_step / longest
        return x + dr


def minimize(objective: Callable, x0: ArrayLike, *, fmax: float = 0.01,
             max_steps: int = 2000, max_step: float = 0.2,
             rigid: str = "none") -> MinimizationResult:
    """Relax ``x0`` downhill until no atom feels more than ``fmax`` eV/A.

    A minimizer stops on *any* stationary point, a saddle included, because the
    force vanishes there too; symmetric starts sit on one exactly.  Use
    :func:`srxnkit.saddles.following.relax_with_mode_following` when the
    answer must be a minimum.
    """
    check_settings(positive=dict(max_step=max_step), not_negative=dict(fmax=fmax))
    obj = as_counted(objective, rigid)
    start = obj.calls
    fire = Fire(max_step=max_step)
    x = np.asarray(x0, float).ravel().copy()
    energy, forces = obj(x)
    steps = 0
    while max_atom_norm(forces) > fmax and steps < max_steps:
        x = fire.step(x, forces)
        energy, forces = obj(x)
        steps += 1
    return MinimizationResult(x=x, energy_eV=energy, forces=forces,
                              converged=max_atom_norm(forces) <= fmax,
                              steps=steps, force_calls=obj.calls - start)
