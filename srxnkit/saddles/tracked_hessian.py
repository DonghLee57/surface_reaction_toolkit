"""The Hessian a search follows, and the one mode of it that is climbed.

A search near a saddle computes its Hessian once and updates it from the forces of
each step.  Two things go wrong away from the point where it was computed, and both
were seen in one search: the updates know nothing of how the curvature *along* the
mode changes while the steps go across it, so a mode is taken for unstable long after
it is not; and when the Hessian is then computed again, the direction the search began
with fits a stiff bond better than the reaction, and is climbed by several eV.
:class:`HessianAge` asks for the first, :class:`FollowedMode` for the second.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .objective import max_atom_norm

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["FollowedMode", "HessianAge", "TrackedHessian", "bofill_update", "curvature_along"]


def bofill_update(hessian: np.ndarray, step: np.ndarray,
                  gradient_change: np.ndarray) -> np.ndarray:
    """Bofill's mixture of the symmetric-rank-one and Powell updates."""
    s = np.asarray(step, float)
    xi = np.asarray(gradient_change, float) - hessian @ s
    ss, xs, xx = float(s @ s), float(xi @ s), float(xi @ xi)
    if ss < 1.0e-16 or xx < 1.0e-24:
        return hessian
    powell = (np.outer(xi, s) + np.outer(s, xi)) / ss - xs * np.outer(s, s) / ss**2
    phi = xs * xs / (xx * ss)
    sr1 = np.outer(xi, xi) / xs if abs(xs) > 1.0e-12 else np.zeros_like(hessian)
    updated = hessian + phi * sr1 + (1.0 - phi) * powell
    return 0.5 * (updated + updated.T)


#: a prediction this many times off, by the forces after a step, in
#: :data:`MISSES` steps running, is that of a Hessian of another surface
MISMATCH = 1.0
MISSES = 2
#: how far an atom goes on an updated Hessian before the curvature along the mode
#: is measured, A: updates learn nothing of a mode the steps were across
UNCHECKED_A = 0.2
#: a search on a Hessian it was given that meets a force this many times the least so far
#: has left the saddle the Hessian was meant for
STRAYED = 3.0
#: a trust radius under this part of the largest has collapsed
COLLAPSED = 0.1
#: steps without a tenth taken off the largest force are a stall
STALLED_STEPS = 15


class HessianAge:
    """Whether an updated Hessian still describes the surface.

    Asked after every step: the force the Hessian predicted there against the
    force found, the trust radius, and the progress since the Hessian was last
    computed.
    """

    def __init__(self) -> None:
        self.computed()

    def computed(self) -> None:
        """The Hessian is new."""
        self.steps, self.misses, self.best, self.best_at = 0, 0, np.inf, 0
        self.gone = 0.0

    def unchecked(self) -> bool:
        """``True`` once for every :data:`UNCHECKED_A` gone."""
        if self.gone < UNCHECKED_A:
            return False
        self.gone = 0.0
        return True

    def after(self, hessian: np.ndarray, step: np.ndarray, force_change: np.ndarray,
              fmax: float, trust: float) -> bool:
        """``True`` when the Hessian is to be computed again."""
        self.steps += 1
        self.gone += max_atom_norm(step)
        error = np.linalg.norm(force_change + hessian @ step)
        self.misses = self.misses + 1 if error > MISMATCH * np.linalg.norm(
            force_change) else 0
        if fmax < 0.9 * self.best:
            self.best, self.best_at = fmax, self.steps
        return (self.misses >= MISSES or trust < COLLAPSED
                or self.steps - self.best_at >= STALLED_STEPS)


def curvature_along(objective: Callable, x: np.ndarray, mode: np.ndarray,
                    delta: float) -> float:
    """The curvature along the unit vector ``mode``, by central differences."""
    _, ahead = objective(x + delta * mode)
    _, behind = objective(x - delta * mode)
    return -float((ahead - behind) @ mode) / (2.0 * delta)


class TrackedHessian:
    """The Hessian ``h`` a search follows: updated from the forces of each step
    (``fresh`` when it was just computed), or computed again.  ``given`` until
    then if it came from the caller."""

    def __init__(self, compute: Callable, x: np.ndarray, initial: ArrayLike | None = None):
        self.compute = compute
        self.h = compute(x)[0] if initial is None else np.array(initial, float)
        if self.h.shape != (x.size, x.size):
            raise ValueError(f"a Hessian of shape {self.h.shape} for {x.size} coordinates")
        self.fresh, self.given = initial is None, initial is not None
        self.age, self.refreshes = HessianAge(), 0
        self.nearest: tuple = (np.inf,)

    def strayed(self, x: np.ndarray, energy: float, forces: np.ndarray) -> bool:
        """Whether a given Hessian has led the search away: the force is more than
        :data:`STRAYED` times the least on the way.  Never of a Hessian computed here."""
        fmax = max_atom_norm(forces)
        if self.given and fmax < self.nearest[0]:
            self.nearest = fmax, x, energy, forces
        return self.given and fmax > STRAYED * self.nearest[0]

    def back(self, x: np.ndarray, energy: float, forces: np.ndarray) -> tuple:
        """Where to compute it: here, or of a given one where the force was least."""
        return self.nearest[1:] if self.given and len(self.nearest) > 1 else (x, energy, forces)

    def measure(self, x: np.ndarray) -> None:
        """Compute it at ``x``."""
        self.h, _ = self.compute(x)
        self.fresh, self.given = True, False
        self.age.computed()

    def update(self, step: np.ndarray, force_drop: np.ndarray) -> None:
        """Update it from ``step`` and what the forces fell by."""
        self.h = bofill_update(self.h, step, force_drop)
        self.fresh = False


class FollowedMode:
    """The eigenvector a search follows: the one nearest ``hint``, then the one
    nearest the last; the lowest without a hint, or for a minimum.  With ``stale``
    the hint is from elsewhere on the surface, and where some curvature is negative
    only such modes are asked: the nearest of all may be a stiff bond by now."""

    def __init__(self, order: int, hint: np.ndarray | None = None, *, stale: bool = False):
        self.order, self.vector, self.stale = order, hint, stale

    def pick(self, values: np.ndarray, cartesian: np.ndarray) -> tuple:
        """``(index or None for a minimum, mode, its curvature)``."""
        if self.order == 0:
            return None, cartesian[0].copy(), float(values[0])
        asked = len(values)
        if self.stale:
            asked, self.stale = int(np.count_nonzero(values < 0.0)) or asked, False
        index = 0 if self.vector is None else int(np.argmax(
            np.abs(cartesian[:asked] @ self.vector)))
        mode = cartesian[index].copy()
        if self.vector is not None and mode @ self.vector < 0.0:
            mode = -mode
        self.vector = mode
        return index, mode, float(values[index])
