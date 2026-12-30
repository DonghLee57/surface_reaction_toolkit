"""FIRE, as a stepper and as a minimizer, and L-BFGS as a stepper.

The fast inertial relaxation engine (Bitzek et al., PRL 97, 170201 (2006)) needs
nothing but a force, which is why every search here uses it: the "force" a
dimer translation or a climbing image follows is a modified one with no energy
it is the gradient of, so a line search has nothing to search.  The stepper
keeps its own velocity so an algorithm can interleave steps with its own work
(rotating a dimer, refreshing a Lanczos mode) and call :meth:`Fire.reset` when
the direction it follows changes discontinuously.

:class:`LimitedBFGS` has the same two methods and needs about a third of the forces for a
band that starts well (Sheppard, Terrell and Henkelman, J. Chem. Phys. 128, 134106 (2008)).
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

__all__ = ["OPTIMIZERS", "Fire", "LimitedBFGS", "minimize"]

#: inverse curvatures L-BFGS may start from, A^2/eV: of a stiff bond, of a soft one
SOFTNESS_A2_EV = (0.01, 0.2)
#: an L-BFGS step that ends this far above the lowest energy so far, eV, was too long; a
#: minimization with no lower energy for so many steps is lost
RISEN_EV, STALLED_STEPS = 1.0e-3, 15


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


@dataclass
class LimitedBFGS:
    """Limited-memory BFGS steps on a force that need not be the gradient of an energy.

    There is no line search.  A pair of a step and the change of force on it is used only
    when it shows a positive curvature; a direction that turns against the force is given
    up for the force itself, with the memory.  ``max_step`` caps any atom's move, A;
    ``memory`` is the number of pairs kept; ``softness_A2_eV`` is the inverse curvature
    of the first step, and ``SOFTNESS_A2_EV`` bounds that taken from the last pair after.
    Where the energy curves down, as beside a saddle, no pair says how far to go: each
    step in a row there is ``growth`` times longer.  1 for a force without an energy.
    """

    max_step: float = 0.2
    memory: int = 20
    softness_A2_eV: float = 1.0 / 30.0
    growth: float = 1.0

    def __post_init__(self) -> None:
        if self.max_step <= 0.0 or self.memory < 1 or self.softness_A2_eV <= 0.0 \
                or self.growth < 1.0:
            raise ValueError("L-BFGS needs a positive step cap, memory and softness, and "
                             "a growth of at least 1")
        self.reset()

    def reset(self) -> None:
        """Forget the pairs and the last point."""
        self._pairs, self._last, self._longer = [], None, 1.0

    def _direction(self, f: np.ndarray) -> np.ndarray:
        rest, taken = f.copy(), []
        for s, y, sy in reversed(self._pairs):
            taken.append(float(s @ rest) / sy)
            rest = rest - taken[-1] * y
        softness = self.softness_A2_eV
        if self._pairs:
            _, y, sy = self._pairs[-1]
            softness = float(np.clip(sy / float(y @ y), *SOFTNESS_A2_EV))
        move = softness * rest
        for (s, y, sy), a in zip(self._pairs, reversed(taken)):
            move = move + s * (a - float(y @ move) / sy)
        return move

    def learn(self, x: np.ndarray, forces: np.ndarray) -> None:
        """Take in the ``forces`` at ``x``."""
        x = np.asarray(x, float)
        f = np.asarray(forces, float)
        if self._last is not None and self._last[0].shape == x.shape:
            s, y = x - self._last[0], self._last[1] - f
            sy = float(s @ y)
            if sy > 1.0e-3 * float(s @ s) > 0.0:
                self._pairs = [*self._pairs, (s, y, sy)][-self.memory:]
                self._longer = 1.0
            else:
                self._longer *= self.growth
        self._last = x.copy(), f.copy()

    def step(self, x: np.ndarray, forces: np.ndarray) -> np.ndarray:
        """The next coordinates from ``x`` and the ``forces`` there."""
        self.learn(x, forces)
        x, f = self._last
        move = self._longer * self._direction(f)
        if float(move @ f) <= 0.0:
            self._pairs = []
            move = self._longer * self.softness_A2_eV * f
        return x + move * min(1.0, self.max_step / max(max_atom_norm(move), 1.0e-300))


#: how structures and bands are moved
OPTIMIZERS = {"fire": Fire, "lbfgs": LimitedBFGS}


def minimize(objective: Callable, x0: ArrayLike, *, fmax: float = 0.01,
             max_steps: int = 2000, max_step: float = 0.2,
             rigid: str = "none", optimizer: str = "fire") -> MinimizationResult:
    """Relax ``x0`` downhill until no atom feels more than ``fmax`` eV/A.

    A minimizer stops on *any* stationary point, a saddle included, because the
    force vanishes there too; symmetric starts sit on one exactly.  Use
    :func:`srxnkit.saddles.following.relax_with_mode_following` when the
    answer must be a minimum.

    ``optimizer``: ``"fire"``, or ``"lbfgs"``, which takes about a third of the force calls.
    A step of it that goes up is taken back and the next ones are at most half as long, up
    to ``max_step`` again as the energy falls; one it loses goes on with FIRE.
    """
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}")
    check_settings(positive=dict(max_step=max_step), not_negative=dict(fmax=fmax))
    obj = as_counted(objective, rigid)
    start = obj.calls
    mover = Fire(max_step=max_step) if optimizer == "fire" else LimitedBFGS(
        max_step=max_step, growth=2.0)
    x = np.asarray(x0, float).ravel().copy()
    energy, forces = obj(x)
    steps = 0
    best, best_step = (energy, x, forces), 0
    while max_atom_norm(forces) > fmax and steps < max_steps:
        if isinstance(mover, LimitedBFGS):
            if steps - best_step >= STALLED_STEPS:
                energy, x, forces = best
                mover = Fire(max_step=max_step)
            elif energy > best[0] + RISEN_EV:
                # the step there and back still teaches the curvature
                mover.learn(x, forces)
                energy, x, forces = best
                mover.max_step *= 0.5
            else:
                mover.max_step = min(1.2 * mover.max_step, max_step)
        x = mover.step(x, forces)
        energy, forces = obj(x)
        steps += 1
        if energy < best[0]:
            best, best_step = (energy, x, forces), steps
    return MinimizationResult(x=x, energy_eV=energy, forces=forces,
                              converged=max_atom_norm(forces) <= fmax,
                              steps=steps, force_calls=obj.calls - start)
