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

import numpy as np

from ..numerics import check_settings
from .curvature import DEFAULT_SEPARATION_A, lanczos_lowest
from .dimer import modified_force
from .objective import as_counted, max_atom_norm
from .optimize import Fire
from .results import SaddleResult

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


def random_direction(size: int, seed: int = 0, atoms=None) -> np.ndarray:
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


def artn_search(objective, x_minimum, direction=None,
                settings: ARTnSettings = ARTnSettings(), *, rigid: str = "none",
                seed: int = 0) -> SaddleResult:
    """From a minimum, along ``direction`` (random if omitted), to a saddle."""
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    x = np.asarray(x_minimum, float).ravel().copy()
    d = (np.asarray(direction, float).ravel() if direction is not None
         else random_direction(x.size, seed))
    d = obj.project(d, x)
    if np.linalg.norm(d) == 0.0:
        raise ValueError("the push direction is pure rigid motion")
    d = d / np.linalg.norm(d)
    energy, forces = obj(x)
    start_energy = energy
    history = []
    mode = d.copy()
    curvature = np.inf
    left_basin = False
    previous, rises, stiffened = np.inf, 0, False

    # -- activation -----------------------------------------------------------
    perpendicular = Fire(max_step=settings.max_step)
    for push in range(1, settings.max_pushes + 1):
        x = x + settings.push_step_A * d / max_atom_norm(d)
        energy, forces = obj(x)
        perpendicular.reset()
        for _ in range(settings.perpendicular_steps):
            x = perpendicular.step(x, forces - float(forces @ d) * d)
            energy, forces = obj(x)
        lowest = lanczos_lowest(obj, x, forces, mode, h=settings.separation_A,
                                max_iterations=settings.lanczos_iterations,
                                tolerance=settings.lanczos_tolerance)
        mode, curvature = lowest.vector, lowest.curvature_eV_A2
        if mode @ d < 0.0:
            mode = -mode
        entry = dict(phase="activation", step=push, energy_eV=energy,
                     fmax=max_atom_norm(forces), curvature_eV_A2=curvature,
                     lanczos_calls=lowest.force_calls, force_calls=obj.calls - start_calls)
        history.append(entry)
        logger.debug("ARTn push %d: energy %+.5f eV from the minimum, lowest curvature "
                     "%.4f eV/A^2, %d force calls", push, energy - start_energy, curvature,
                     entry["force_calls"])
        if curvature < settings.inflection_curvature_eV_A2:
            left_basin = True
            break
        rises = (rises + 1 if curvature - previous > settings.stiffening_rise_eV_A2 else 0)
        previous = curvature
        if settings.stiffening != "off" and rises >= settings.stiffening_pushes and not stiffened:
            stiffened = True
            entry["stiffening"] = True
            if settings.stiffening == "stop":
                logger.info("ARTn stopped at push %d: the push stiffened, %d force calls",
                            push, obj.calls - start_calls)
                return SaddleResult(
                    method="artn", x=x, energy_eV=energy, forces=forces,
                    curvature_eV_A2=float(curvature), mode=mode, converged=False,
                    steps=len(history), force_calls=obj.calls - start_calls,
                    reason=f"stiffening: the lowest curvature rose for {rises} pushes "
                           "in a row, away from any inflection",
                    history=history, start_energy_eV=start_energy)
    if not left_basin:
        logger.info("ARTn found no inflection in %d pushes, %d force calls",
                    settings.max_pushes, obj.calls - start_calls)
        return SaddleResult(method="artn", x=x, energy_eV=energy, forces=forces,
                            curvature_eV_A2=float(curvature), mode=mode,
                            converged=False, steps=len(history),
                            force_calls=obj.calls - start_calls,
                            reason="no inflection: the lowest curvature stayed "
                                   "positive along the push",
                            history=history, start_energy_eV=start_energy)

    # -- convergence ------------------------------------------------------------
    fire = Fire(max_step=settings.max_step)
    converged, reason = False, ""
    unstable_mode = mode.copy()
    positive_steps = 0
    forces_seen, stalled = [], False
    for step in range(settings.max_steps + 1):
        fmax = max_atom_norm(forces)
        if curvature < 0.0 and fmax <= settings.fmax:
            converged = True
            break
        if step == settings.max_steps:
            reason = "step limit"
            break
        if positive_steps >= settings.max_positive_steps:
            reason = (f"lost the negative curvature for {positive_steps} steps: "
                      "fell back into the basin")
            break
        if curvature >= 0.0:
            # fell back into the basin: push on along the last *unstable*
            # mode, not the new lowest one, which may be any stiff direction
            parallel = float(forces @ unstable_mode)
            direction_sign = -np.sign(parallel) if parallel else 1.0
            x = x + (direction_sign * settings.push_step_A * unstable_mode
                     / max_atom_norm(unstable_mode))
            fire.reset()
            positive_steps += 1
        else:
            x = fire.step(x, modified_force(forces, mode, curvature))
            unstable_mode = mode.copy()
            positive_steps = 0
        energy, forces = obj(x)
        lowest = lanczos_lowest(obj, x, forces, mode, h=settings.separation_A,
                                max_iterations=settings.lanczos_iterations,
                                tolerance=settings.lanczos_tolerance)
        mode, curvature = lowest.vector, lowest.curvature_eV_A2
        entry = dict(phase="convergence", step=step + 1, energy_eV=energy,
                     fmax=max_atom_norm(forces), curvature_eV_A2=curvature,
                     lanczos_calls=lowest.force_calls, force_calls=obj.calls - start_calls)
        history.append(entry)
        logger.debug("ARTn convergence step %d: energy %+.5f eV from the minimum, fmax "
                     "%.4f eV/A, curvature %.4f eV/A^2, %d force calls", step + 1,
                     energy - start_energy, entry["fmax"], curvature, entry["force_calls"])
        forces_seen.append(entry["fmax"])
        window = settings.stalling_steps
        if (settings.stalling != "off" and not stalled and len(forces_seen) > window
                and min(forces_seen[-window:])
                >= settings.stalling_ratio * min(forces_seen[:-window])):
            stalled = True
            entry["stalling"] = True
            if settings.stalling == "stop":
                reason = (f"stalled: the force did not fall below {settings.stalling_ratio} "
                          f"of its lowest in {window} steps")
                break
    logger.info("ARTn %s: energy %+.5f eV from the minimum, curvature %.4f eV/A^2, "
                "%d force calls%s", "converged on a saddle" if converged else "failed",
                energy - start_energy, curvature, obj.calls - start_calls,
                f" ({reason})" if reason else "")
    return SaddleResult(method="artn", x=x, energy_eV=energy, forces=forces,
                        curvature_eV_A2=float(curvature), mode=mode,
                        converged=converged, steps=len(history),
                        force_calls=obj.calls - start_calls, reason=reason,
                        history=history, start_energy_eV=start_energy)
