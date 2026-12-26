"""The activation-relaxation technique, ARTn.

ARTn finds a saddle starting from a *minimum* and a direction to leave it
(Barkema and Mousseau, Phys. Rev. Lett. 77, 4358 (1996); Malek and Mousseau,
Phys. Rev. E 62, 7723 (2000); Machado-Charry et al., J. Chem. Phys. 135, 034102
(2011)).  It has two phases:

**Activation.**  Push along the chosen direction in fixed increments, relaxing a
few steps in the hyperplane perpendicular to it after each push, and measure
the lowest curvature by Lanczos.  Inside the basin it is positive.  The point
where it turns negative is the basin's edge -- the inflection -- and the mode
that went negative is the one leading to a saddle.

**Convergence.**  Follow that mode uphill and relax every other direction, with
the Lanczos mode refreshed every step, until the force vanishes.

What it adds over a dimer started at the same point is the activation: a dimer
at a minimum has nothing negative to follow, while ARTn decides *which* way out
by the push.  Different directions reach different saddles, which is the
method's purpose -- sampling the events that leave a minimum -- and why a
single run proves nothing about the lowest barrier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .curvature import DEFAULT_SEPARATION_A, lanczos_lowest
from .dimer import modified_force
from .objective import as_counted, max_atom_norm
from .optimize import Fire
from .results import SaddleResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import ArrayLike

__all__ = ["ARTnSettings", "artn_search", "random_direction"]

EARLY_STOP = ("off", "record", "stop")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ARTnSettings:
    """Settings of :func:`artn_search`: how it pushes, and when it stops."""

    push_step_A: float = 0.1
    max_pushes: int = 60
    perpendicular_steps: int = 4
    #: below this lowest curvature the basin is left (eV/A^2)
    inflection_curvature_eV_A2: float = -0.01
    lanczos_iterations: int = 16
    lanczos_tolerance: float = 1.0e-2
    separation_A: float = DEFAULT_SEPARATION_A
    fmax: float = 0.01
    max_steps: int = 500
    max_step: float = 0.1
    #: consecutive positive-curvature steps in the convergence phase before
    #: the search counts as having fallen back into the basin
    max_positive_steps: int = 8
    #: what to do when the push stiffens: the lowest curvature, still above
    #: the inflection, has risen by more than ``stiffening_rise_eV_A2`` for
    #: ``stiffening_pushes`` pushes in a row. ``"off"``; ``"record"`` marks
    #: that push in the history (``stiffening``) and pushes on; ``"stop"``
    #: abandons the search there.
    stiffening: str = "off"
    stiffening_pushes: int = 3
    stiffening_rise_eV_A2: float = 0.02
    #: what to do when the convergence stalls: the smallest force of the last
    #: ``stalling_steps`` steps is no smaller than ``stalling_ratio`` times
    #: the smallest before them. ``"off"``, ``"record"`` (``stalling`` in the
    #: history) or ``"stop"``, as for ``stiffening``.
    stalling: str = "off"
    stalling_steps: int = 50
    stalling_ratio: float = 0.8

    def __post_init__(self):
        for name in ("stiffening", "stalling"):
            if getattr(self, name) not in EARLY_STOP:
                raise ValueError(f"{name} must be one of {EARLY_STOP}, "
                                 f"not {getattr(self, name)!r}")
        if self.stiffening_pushes < 1 or self.stalling_steps < 1:
            raise ValueError("stiffening_pushes and stalling_steps must be at least 1")
        check_settings(positive=dict(push_step_A=self.push_step_A, max_step=self.max_step,
                                     separation_A=self.separation_A),
                       not_negative=dict(fmax=self.fmax, max_steps=self.max_steps))


def random_direction(size: int, seed: int = 0,
                     atoms: Iterable[int] | None = None) -> np.ndarray:
    """A random push, optionally restricted to some atoms (indices into ``x``/3).

    ARTn's usual initial push is local: a random displacement of one atom and
    its neighbors.  Restricting it is the caller's choice of *where* an event
    should start.
    """
    rng = np.random.default_rng(seed)
    d = rng.normal(size=size).reshape(-1, 3)
    if atoms is not None:
        mask = np.zeros(d.shape[0], bool)
        mask[np.asarray(atoms, int)] = True
        d[~mask] = 0.0
    d = d.ravel()
    return d / np.linalg.norm(d)


class _Search:
    """Where a search is: the point, its lowest mode, and what was recorded."""

    def __init__(self, obj, x, direction, settings: ARTnSettings):
        self.obj, self.settings, self.start_calls = obj, settings, obj.calls
        self.x, self.mode, self.curvature = x, direction.copy(), np.inf
        self.energy, self.forces = obj(x)
        self.start_energy = self.energy
        self.history: list = []

    @property
    def spent(self) -> int:
        return self.obj.calls - self.start_calls

    def move_to(self, x) -> None:
        self.x = x
        self.energy, self.forces = self.obj(x)

    def measure_mode(self, phase: str, step: int) -> dict:
        """The lowest mode here, by Lanczos from the last one; its record."""
        s = self.settings
        lowest = lanczos_lowest(self.obj, self.x, self.forces, self.mode, h=s.separation_A,
                                max_iterations=s.lanczos_iterations,
                                tolerance=s.lanczos_tolerance)
        self.mode, self.curvature = lowest.vector, lowest.curvature_eV_A2
        entry = dict(phase=phase, step=step, energy_eV=self.energy,
                     fmax=max_atom_norm(self.forces), curvature_eV_A2=self.curvature,
                     lanczos_calls=lowest.force_calls, force_calls=self.spent)
        self.history.append(entry)
        return entry

    def leave_basin(self, d) -> str:
        """Push along ``d``, relaxing across it, until a curvature turns
        negative; the reason if none does."""
        s = self.settings
        previous, rises, stiffened = np.inf, 0, False
        perpendicular = Fire(max_step=s.max_step)
        for push in range(1, s.max_pushes + 1):
            self.move_to(self.x + s.push_step_A * d / max_atom_norm(d))
            perpendicular.reset()
            for _ in range(s.perpendicular_steps):
                self.move_to(perpendicular.step(
                    self.x, self.forces - float(self.forces @ d) * d))
            entry = self.measure_mode("activation", push)
            if self.mode @ d < 0.0:
                self.mode = -self.mode
            curvature = self.curvature
            logger.debug("ARTn push %d: energy %+.5f eV from the minimum, lowest curvature "
                         "%.4f eV/A^2, %d force calls", push, self.energy - self.start_energy,
                         curvature, entry["force_calls"])
            if curvature < s.inflection_curvature_eV_A2:
                return ""
            rises = rises + 1 if curvature - previous > s.stiffening_rise_eV_A2 else 0
            previous = curvature
            if s.stiffening != "off" and rises >= s.stiffening_pushes and not stiffened:
                stiffened = True
                entry["stiffening"] = True
                if s.stiffening == "stop":
                    logger.info("ARTn stopped at push %d: the push stiffened, %d force calls",
                                push, self.spent)
                    return (f"stiffening: the lowest curvature rose for {rises} pushes "
                            "in a row, away from any inflection")
        logger.info("ARTn found no inflection in %d pushes, %d force calls",
                    s.max_pushes, self.spent)
        return "no inflection: the lowest curvature stayed positive along the push"

    def climb_to_saddle(self) -> tuple:
        """``(converged, reason)``: up the lowest mode and down all others."""
        s = self.settings
        fire = Fire(max_step=s.max_step)
        unstable_mode, positive_steps = self.mode.copy(), 0
        forces_seen, stalled = [], False
        for step in range(s.max_steps + 1):
            if self.curvature < 0.0 and max_atom_norm(self.forces) <= s.fmax:
                return True, ""
            if step == s.max_steps:
                return False, "step limit"
            if positive_steps >= s.max_positive_steps:
                return False, (f"lost the negative curvature for {positive_steps} steps: "
                               "fell back into the basin")
            if self.curvature >= 0.0:
                # fell back into the basin: push on along the last *unstable*
                # mode, not the new lowest one, which may be any stiff direction
                parallel = float(self.forces @ unstable_mode)
                direction_sign = -np.sign(parallel) if parallel else 1.0
                x = self.x + (direction_sign * s.push_step_A * unstable_mode
                              / max_atom_norm(unstable_mode))
                fire.reset()
                positive_steps += 1
            else:
                x = fire.step(self.x, modified_force(self.forces, self.mode, self.curvature))
                unstable_mode, positive_steps = self.mode.copy(), 0
            self.move_to(x)
            entry = self.measure_mode("convergence", step + 1)
            logger.debug("ARTn convergence step %d: energy %+.5f eV from the minimum, fmax "
                         "%.4f eV/A, curvature %.4f eV/A^2, %d force calls", step + 1,
                         self.energy - self.start_energy, entry["fmax"], self.curvature,
                         entry["force_calls"])
            forces_seen.append(entry["fmax"])
            window = s.stalling_steps
            if (s.stalling != "off" and not stalled and len(forces_seen) > window
                    and min(forces_seen[-window:])
                    >= s.stalling_ratio * min(forces_seen[:-window])):
                stalled = True
                entry["stalling"] = True
                if s.stalling == "stop":
                    return False, (f"stalled: the force did not fall below {s.stalling_ratio} "
                                   f"of its lowest in {window} steps")
        return False, ""

    def result(self, converged: bool, reason: str) -> SaddleResult:
        return SaddleResult(
            method="artn", x=self.x, energy_eV=self.energy, forces=self.forces,
            curvature_eV_A2=float(self.curvature), mode=self.mode, converged=converged,
            steps=len(self.history), force_calls=self.spent, reason=reason,
            history=self.history, start_energy_eV=self.start_energy)


def artn_search(objective: Callable, x_minimum: np.ndarray,
                direction: ArrayLike | None = None,
                settings: ARTnSettings = ARTnSettings(), *, rigid: str = "none",
                seed: int = 0) -> SaddleResult:
    """From a minimum, along ``direction`` (random if omitted), to a saddle."""
    obj = as_counted(objective, rigid)
    x = np.asarray(x_minimum, float).ravel().copy()
    d = (np.asarray(direction, float).ravel() if direction is not None
         else random_direction(x.size, seed))
    d = obj.project(d, x)
    if np.linalg.norm(d) == 0.0:
        raise ValueError("the push direction is pure rigid motion")
    d = d / np.linalg.norm(d)
    search = _Search(obj, x, d, settings)
    stopped = search.leave_basin(d)
    if stopped:
        return search.result(False, stopped)
    converged, reason = search.climb_to_saddle()
    logger.info("ARTn %s: energy %+.5f eV from the minimum, curvature %.4f eV/A^2, "
                "%d force calls%s", "converged on a saddle" if converged else "failed",
                search.energy - search.start_energy, search.curvature, search.spent,
                f" ({reason})" if reason else "")
    return search.result(converged, reason)
