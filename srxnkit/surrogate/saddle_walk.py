"""A walk to a saddle of the surrogate, with its analytic Hessian, as far as it is known.

Algorithm:
    From an evaluated structure, partitioned rational-function steps
    (:func:`~srxnkit.saddles.following.prfo_step`) with the Hessian of the posterior mean
    at every point, or, with ``method="dimer"``, the force with its component along the
    lowest mode turned round, followed by FIRE.  The lowest mode is an eigenvector of
    that Hessian, so nothing is rotated.  The mode climbed is the one most like the last
    one.  The walk ends on a stationary point of the surrogate, or where it is about to
    go farther than ``reach_A`` from every evaluated structure, or where the force is
    less certain than ``max_force_std_eV_A``: there an evaluation says more than another
    step.  A prior without a Hessian of its own is differenced once, where the walk
    begins, and followed by Bofill's update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..saddles.dimer import modified_force
from ..saddles.following import prfo_step
from ..saddles.objective import RigidProjector, max_atom_norm
from ..saddles.optimize import Fire
from ..saddles.tracked_hessian import FollowedMode, bofill_update
from .band_relaxation import distances_to_known

if TYPE_CHECKING:
    from .model import SurrogateModel

__all__ = ["WALKS", "SaddleWalk", "walk_to_saddle"]

#: how a saddle of the surrogate is approached
WALKS = ("rfo", "dimer")


@dataclass
class SaddleWalk:
    """Where a walk ended: ``x`` (A), the unit ``mode`` climbed and its curvature on the
    surrogate (eV/A^2), the force left there (eV/A), the steps, and ``reason``:
    ``"stationary"``, ``"reach"``, ``"uncertain"`` or ``"steps"``."""

    x: np.ndarray
    mode: np.ndarray
    curvature_eV_A2: float
    fmax: float
    steps: int
    reason: str


def walk_to_saddle(surface: SurrogateModel, x0: np.ndarray, mode: np.ndarray | None, *,
                   method: str = "rfo", reach_A: float = 0.3,
                   max_force_std_eV_A: float = 0.3, fmax: float = 1.0e-3,
                   max_step_A: float = 0.1, max_steps: int = 100,
                   rigid: str = "none") -> SaddleWalk:
    """Walk from ``x0`` towards a first-order saddle of ``surface``.

    Args:
        surface: a fitted surrogate.
        x0: flat coordinates, A.
        mode: the direction to climb, a band tangent or the last mode; the lowest
            curvature without one.
        method: ``"rfo"`` or ``"dimer"``.
        reach_A: how far from evaluated structures it may go.
        max_force_std_eV_A: the largest uncertainty of a force to step on from;
            ``inf`` for no such limit, and then it is not computed.
        fmax: the force on the surrogate to stop at, eV/A.
        max_step_A: the largest move of an atom in one step.
        max_steps: the most steps.
        rigid: rigid motion to project out.
    """
    if method not in WALKS:
        raise ValueError(f"method must be one of {WALKS}")
    projector = RigidProjector(rigid)
    x = np.asarray(x0, float).ravel().copy()
    known = np.array([o.x for o in surface.observations])
    follow = FollowedMode(1, None if mode is None else np.ravel(mode), stale=True)
    fire = Fire(max_step=max_step_A)
    prior_hessian = surface.prior_hessian(x)
    prior_forces = surface.prior(x)[1]
    limited = np.isfinite(max_force_std_eV_A)
    step = 0
    while True:
        forces = projector.project(surface(x)[1], x)
        q = projector.complement(x)
        values, vectors = np.linalg.eigh(q.T @ surface.hessian(x, prior_hessian) @ q)
        index, along, curvature = follow.pick(values, (q @ vectors).T)
        left = max_atom_norm(forces)
        if left <= fmax and curvature < 0.0:
            reason = "stationary"
            break
        if step >= max_steps:
            reason = "steps"
            break
        if step and limited and surface.uncertainty(x).force_eV_A > max_force_std_eV_A:
            reason = "uncertain"
            break
        if method == "rfo":
            move = q @ (vectors @ prfo_step(values, -(vectors.T @ (q.T @ forces)), index))
            longest = max_atom_norm(move)
            move *= min(1.0, max_step_A / max(longest, 1.0e-300))
        elif curvature < 0.0:
            move = fire.step(x, modified_force(forces, along, curvature)) - x
        else:
            uphill = -np.sign(float(forces @ along)) or 1.0
            move = 0.5 * max_step_A * uphill * along / max_atom_norm(along)
            fire.reset()
        if step and distances_to_known(x + move, known)[0] > reach_A:
            reason = "reach"
            break
        if max_atom_norm(move) < 1.0e-7:
            reason = "stationary"
            break
        x = x + move
        step += 1
        now = surface.prior(x)[1]
        prior_hessian = bofill_update(prior_hessian, move, prior_forces - now)
        prior_forces = now
    return SaddleWalk(x, along, curvature, left, step, reason)
