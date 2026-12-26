"""Minimum-mode following by the dimer method.

From any start -- a perturbed minimum, a climbing image, a guess -- the dimer
rotates onto the lowest-curvature direction and translates under the force with
its component along that direction inverted (Henkelman and Jonsson, J. Chem.
Phys. 111, 7010 (1999)).  Where the curvature is still positive the start is
inside a basin, and the inverted force alone would pull it back to the
minimum; there the step is a fixed uphill move along the mode instead, which is
what carries the search out of the basin.  A step that leaves the region of
negative curvature it was converging in -- FIRE has built up speed along a
soft valley and overshoots onto a wall -- is taken back: the search returns
to the last point of negative curvature and continues with half the step
cap.  Otherwise it would read the wall as a basin and climb out along a
stiff mode, eV above the saddle it had nearly found.  When the curvature
keeps turning positive however short the step, the negative region itself
has flattened out, and the search stops at the last point where it held: a
search that has once found negative curvature never walks uphill again.  It needs forces only, so it scales
to systems whose Hessian nobody would compute.

Which saddle it finds depends on the start and the initial mode; nothing
guarantees it is the one between two given minima.  For that, start it from a
climbing image or use the band itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from .curvature import DEFAULT_SEPARATION_A, rotate_dimer
from .objective import as_counted, max_atom_norm
from .optimize import Fire
from .results import SaddleResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

__all__ = ["DimerSettings", "dimer_search", "modified_force"]


@dataclass(frozen=True)
class DimerSettings:
    """Settings of :func:`dimer_search`: turning the dimer, then moving it."""

    separation_A: float = DEFAULT_SEPARATION_A
    fmax: float = 0.01
    max_steps: int = 1000
    max_rotations: int = 8
    rotation_tolerance_deg: float = 2.0
    max_step: float = 0.1
    #: the uphill step along the mode while the curvature is still positive
    basin_step_A: float = 0.05
    #: consecutive positive-curvature steps before the search is abandoned:
    #: an uphill walk along a mode that never softens is a harmonic wall
    max_basin_steps: int = 100
    #: times a step that turned the curvature positive is taken back (each
    #: halving the step cap) before the search stops there
    max_retreats: int = 6

    def __post_init__(self) -> None:
        check_settings(positive=dict(separation_A=self.separation_A, max_step=self.max_step,
                                     basin_step_A=self.basin_step_A,
                                     rotation_tolerance_deg=self.rotation_tolerance_deg),
                       not_negative=dict(fmax=self.fmax, max_steps=self.max_steps))


def modified_force(forces: np.ndarray, mode: np.ndarray,
                   curvature: float) -> np.ndarray:
    """The force a minimum-mode search follows.

    Negative curvature: the component along the mode inverted, so the search
    climbs along it and descends in every other direction.  Positive: only the
    inverted component, because descending perpendicular to a mode that is not
    yet unstable leads back into the basin.
    """
    parallel = float(forces @ mode)
    if curvature < 0.0:
        return forces - 2.0 * parallel * mode
    return -parallel * mode


def dimer_search(objective: Callable, x0: ArrayLike, mode0: ArrayLike | None = None,
                 settings: DimerSettings = DimerSettings(), *, rigid: str = "none",
                 seed: int = 0) -> SaddleResult:
    """Converge onto a first-order saddle from ``x0``.

    ``mode0`` is the initial dimer orientation; without one it is random
    (seeded), which is a search for *a* saddle near ``x0``, not a particular
    one.
    """
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    x = np.asarray(x0, float).ravel().copy()
    mode = (np.asarray(mode0, float).ravel() if mode0 is not None else
            np.random.default_rng(seed).normal(size=x.size))
    fire = Fire(max_step=settings.max_step)
    tolerance = np.radians(settings.rotation_tolerance_deg)
    energy, forces = obj(x)
    start_energy = energy
    curvature = np.nan
    history = []
    converged, reason, steps = False, "", 0
    was_negative = False
    basin_steps = 0
    retreats = 0
    last_negative = None
    while True:
        lowest = rotate_dimer(obj, x, forces, mode, h=settings.separation_A,
                              max_rotations=settings.max_rotations,
                              angle_tolerance=tolerance)
        mode, curvature = lowest.vector, lowest.curvature_eV_A2
        fmax = max_atom_norm(forces)
        history.append(dict(step=steps, energy_eV=energy, fmax=fmax,
                            curvature_eV_A2=curvature,
                            rotation_calls=lowest.force_calls))
        logger.debug("dimer step %d: energy %+.5f eV from the start, fmax %.4f eV/A, "
                     "curvature %.4f eV/A^2, %d force calls", steps, energy - start_energy,
                     fmax, curvature, obj.calls - start_calls)
        if curvature >= 0.0 and last_negative is not None:
            x, energy, forces, mode, curvature = last_negative
            if retreats >= settings.max_retreats:
                # the region of negative curvature it was in has flattened
                # out; climbing a wall from here would only leave the saddle
                reason = (f"negative curvature lost {retreats} times; "
                          "stopped at the last point where it held")
                break
            # overshot out of the negative region: back, with a shorter step
            retreats += 1
            fire = Fire(max_step=fire.max_step / 2.0)
            history[-1]["retreat"] = retreats
            steps += 1
            if steps >= settings.max_steps:
                reason = "step limit"
                break
            continue
        if curvature < 0.0:
            last_negative = (x.copy(), energy, forces.copy(), mode.copy(), curvature)
        if curvature < 0.0 and fmax <= settings.fmax:
            converged = True
            break
        if steps >= settings.max_steps:
            reason = "step limit"
            break
        if basin_steps >= settings.max_basin_steps:
            reason = (f"no negative curvature in {basin_steps} uphill steps "
                      "along the lowest mode")
            break
        if curvature < 0.0:
            if not was_negative:
                fire.reset()
            x = fire.step(x, modified_force(forces, mode, curvature))
            was_negative = True
            basin_steps = 0
        else:
            basin_steps += 1
            parallel = float(forces @ mode)
            direction = -np.sign(parallel) if parallel else 1.0
            x = x + direction * settings.basin_step_A * mode / max_atom_norm(mode)
            fire.reset()
            was_negative = False
        energy, forces = obj(x)
        steps += 1
    logger.info("dimer %s after %d steps: energy %+.5f eV from the start, curvature "
                "%.4f eV/A^2, %d force calls%s", "converged" if converged else "stopped",
                steps, energy - start_energy, curvature, obj.calls - start_calls,
                f" ({reason})" if reason else "")
    return SaddleResult(method="dimer", x=x, energy_eV=energy, forces=forces,
                        curvature_eV_A2=float(curvature), mode=mode,
                        converged=converged, steps=steps,
                        force_calls=obj.calls - start_calls, reason=reason,
                        history=history, start_energy_eV=start_energy)
