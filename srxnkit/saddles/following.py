"""Following Hessian eigenvectors: to a saddle, off a saddle, to a minimum.

**Eigenvector following to a saddle** (partitioned rational-function
optimization, P-RFO: Cerjan and Miller 1981; Banerjee et al., J. Phys. Chem.
89, 52 (1985); Baker, J. Comput. Chem. 7, 385 (1986)).  With the Hessian in
hand, the step maximizes along one eigenvector and minimizes along all the
others, each with its own rational-function shift, so it is well defined even
where the Hessian has the wrong number of negative eigenvalues for the point
it is aiming at.  The followed mode is tracked by overlap, not by eigenvalue
order, so the search keeps climbing the mode it started on.  The Hessian is
updated between steps by Bofill's formula (J. Comput. Chem. 15, 1 (1994)),
which, unlike BFGS, does not force it positive definite; it can be recomputed
every few steps.  This converges quadratically near the saddle and costs a
full Hessian, so it is the refinement for small systems and active regions.
``order=0`` is the same machinery as a rational-function minimizer.

**Eigenmode-following relaxation** (:func:`relax_with_mode_following`).  A
minimizer stops wherever the force vanishes, and a symmetric start makes the
force vanish exactly on a saddle: perfect B2 CuZr in one potential, a
hydrogen atom on an ontop site.  So the relaxation is
followed by a test of the lowest curvature; if one is negative the structure is
displaced along that mode, both ways, relaxed again, and tested again, until
nothing is negative.  This is what makes "relaxed" mean "at a minimum" for any
structure.  It only sees instabilities the coordinates can express: a cell that
is held fixed cannot show a strain instability, and a periodic supercell
cannot show a phonon instability it is not commensurate with.

**Descent from a saddle** (:func:`descend_from_saddle`): a step along the
unstable mode each way and a relaxation, which reaches the two minima the
saddle joins.  It is the cheap form of an intrinsic reaction coordinate --
it identifies the minima, not the path between them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings, unit_vector
from .curvature import DEFAULT_SEPARATION_A, finite_difference_hessian, lanczos_lowest
from .objective import as_counted, max_atom_norm
from .optimize import OPTIMIZERS, minimize
from .results import MinimizationResult, MinimumResult, SaddleResult
from .tracked_hessian import FollowedMode, TrackedHessian, curvature_along

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy.typing import ArrayLike

__all__ = [
    "EigenvectorFollowingSettings",
    "FollowingSettings",
    "descend_from_saddle",
    "eigenvector_following",
    "leave_extra_negative_modes",
    "lowest_modes",
    "prfo_step",
    "relax_with_mode_following",
]

logger = logging.getLogger(__name__)


def prfo_step(eigenvalues: ArrayLike, gradient_components: ArrayLike,
              followed: int | None) -> np.ndarray:
    """The P-RFO step in the eigenbasis.

    ``followed`` is the index maximized along; ``None`` minimizes along all
    (plain RFO).  The shifts are the extreme eigenvalues of the augmented
    Hessians, which keeps every denominator away from zero.
    """
    lam = np.asarray(eigenvalues, float)
    g = np.asarray(gradient_components, float)
    step = np.zeros_like(g)
    rest = np.ones(lam.size, bool)
    if followed is not None:
        lk, gk = lam[followed], g[followed]
        shift = 0.5 * lk + 0.5 * np.sqrt(lk * lk + 4.0 * gk * gk)
        if abs(lk - shift) > 1.0e-14:
            step[followed] = -gk / (lk - shift)
        rest[followed] = False
    if rest.any():
        lr, gr = lam[rest], g[rest]
        m = lr.size
        augmented = np.zeros((m + 1, m + 1))
        augmented[:m, :m] = np.diag(lr)
        augmented[:m, m] = gr
        augmented[m, :m] = gr
        shift = float(np.linalg.eigvalsh(augmented)[0])
        denominators = lr - shift
        safe = np.abs(denominators) > 1.0e-14
        part = np.zeros(m)
        part[safe] = -gr[safe] / denominators[safe]
        step[rest] = part
    return step


@dataclass(frozen=True)
class FollowingSettings:
    """Settings of :func:`relax_with_mode_following`.

    ``curvature_floor_eV_A2``: a lowest curvature above ``-floor`` counts as
    zero.  Finite differences of noisy forces leave rigid and very soft modes
    at a few 1e-3 eV/A^2 of either sign, and that sign means nothing.

    ``curvature_method``: ``"hessian"`` diagonalizes the full finite-difference
    Hessian (every unstable mode, ``6 n`` force calls); ``"lanczos"`` finds the
    lowest mode only (tens of calls, any size); ``"auto"`` takes the Hessian up
    to ``hessian_max_coordinates``.  ``"krylov"`` is Lanczos that stops at a residual of
    ``krylov_residual_eV_A2``, or when it has taken every direction, which is at most half
    the calls of the Hessian.  Prefer it to ``"lanczos"`` for a molecule: that one stops
    when its value sits still, which it does beside a soft torsion now and then, or after
    ``lanczos_iterations`` whether it has converged or not (``curvature_converged``).

    ``optimizer`` is that of every minimization (:func:`~srxnkit.saddles.optimize.minimize`).
    """

    fmax: float = 0.01
    max_relax_steps: int = 5000
    max_step: float = 0.2
    max_cycles: int = 10
    displacement_A: float = 0.1
    curvature_floor_eV_A2: float = 0.01
    curvature_method: str = "auto"
    hessian_max_coordinates: int = 90
    lanczos_iterations: int = 40
    lanczos_tolerance: float = 1.0e-3
    krylov_residual_eV_A2: float = 1.0e-3
    separation_A: float = DEFAULT_SEPARATION_A
    both_signs: bool = True
    optimizer: str = "fire"

    def __post_init__(self) -> None:
        if self.curvature_method not in ("auto", "hessian", "lanczos", "krylov"):
            raise ValueError("curvature_method must be auto, hessian, lanczos or krylov")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}")
        check_settings(positive=dict(max_step=self.max_step, separation_A=self.separation_A,
                                     krylov_residual_eV_A2=self.krylov_residual_eV_A2,
                                     displacement_A=self.displacement_A),
                       not_negative=dict(fmax=self.fmax))


def lowest_modes(obj: Any, x: np.ndarray, forces: np.ndarray,
                 settings: FollowingSettings, seed: int = 0) -> tuple:
    """``(curvatures, unit modes, method, force calls, converged)``, lowest first.

    The Hessian route returns every eigenpair outside the rigid-motion space;
    Lanczos and Krylov return one.  A structure with nothing but rigid motion -- a
    single free atom -- has no curvature to test, and returns zero.
    """
    if obj.projector.complement(x).shape[1] == 0:
        return np.array([0.0]), np.zeros((1, x.size)), "none", 0, True
    method = settings.curvature_method
    if method == "auto":
        method = "hessian" if x.size <= settings.hessian_max_coordinates else "lanczos"
    if method == "hessian":
        hessian, calls = finite_difference_hessian(obj, x, settings.separation_A)
        q = obj.projector.complement(x)
        values, vectors = np.linalg.eigh(q.T @ hessian @ q)
        return values, (q @ vectors).T, method, calls, True
    start = obj.project(np.random.default_rng(seed).normal(size=x.size), x)
    if method == "krylov":
        lowest = lanczos_lowest(obj, x, forces, start, h=settings.separation_A,
                                max_iterations=obj.projector.complement(x).shape[1],
                                residual_eV_A2=settings.krylov_residual_eV_A2)
        lowest.converged = True          # by its residual, or with every direction taken
    else:
        lowest = lanczos_lowest(obj, x, forces, start, h=settings.separation_A,
                                max_iterations=settings.lanczos_iterations,
                                tolerance=settings.lanczos_tolerance,
                                min_iterations=min(10, settings.lanczos_iterations))
    return (np.array([lowest.curvature_eV_A2]), lowest.vector[None, :], method,
            lowest.force_calls, lowest.converged)


@dataclass(frozen=True)
class EigenvectorFollowingSettings:
    """Settings of :func:`eigenvector_following`, as one record."""

    fmax: float = 0.01
    max_steps: int = 200
    trust_radius_A: float = 0.1
    recompute_every: int = 0
    delta_A: float = DEFAULT_SEPARATION_A
    curvature_floor_eV_A2: float = 1.0e-3
    max_energy_rise_eV: float = 5.0
    max_refreshes: int = 5

    def __post_init__(self) -> None:
        check_settings(positive=dict(trust_radius_A=self.trust_radius_A,
                                     delta_A=self.delta_A),
                       not_negative=dict(fmax=self.fmax, max_steps=self.max_steps))


def _within(step, trust: float) -> tuple:
    """``step`` with no atom moved farther than ``trust``, and whether it had
    to be shortened."""
    longest = max_atom_norm(step)
    return (step * (trust / longest), True) if longest > trust else (step, False)


def _adapted_trust(trust: float, largest: float, change: float, predicted: float,
                   clipped: bool) -> float:
    """The trust radius after a step, from how well the quadratic model
    predicted its energy ``change``."""
    if abs(predicted) > 1.0e-12:
        ratio = change / predicted
        if ratio < 0.25 or ratio > 1.75:
            return max(0.25 * trust, 1.0e-3 * largest)
        if 0.75 < ratio < 1.25 and clipped:
            return min(1.5 * trust, largest)
    return trust


class _FollowingState:
    """Mutable state of one :func:`eigenvector_following` search."""

    def __init__(self, obj, x: np.ndarray, order: int, mode_hint, hessian,
                 initial_hessian, fmax: float, trust_radius_A: float,
                 recompute_every: int, delta_A: float, max_refreshes: int):
        self.obj = obj
        self.x = x
        self.energy, self.forces = obj(x)
        self.start_energy = self.energy
        self.order = order
        self.mode_hint = mode_hint
        self.fmax = fmax
        self.trust_radius_A = trust_radius_A
        self.trust = trust_radius_A
        self.recompute_every = recompute_every
        self.delta_A = delta_A
        self.max_refreshes = max_refreshes
        self.known = TrackedHessian(
            hessian or (lambda y: finite_difference_hessian(obj, y, delta_A)),
            x, initial_hessian)
        self.following = self._hinted()
        self.known.strayed(self.x, self.energy, self.forces)

    def _hinted(self, stale: bool = False) -> FollowedMode:
        hint = (None if self.order == 0 or self.mode_hint is None else
                unit_vector(self.obj.project(np.ravel(self.mode_hint), self.x),
                            "a mode hint"))
        return FollowedMode(self.order, hint, stale=stale)

    def refresh(self) -> None:
        self.x, self.energy, self.forces = self.known.back(
            self.x, self.energy, self.forces)
        self.known.measure(self.x)
        self.known.refreshes += 1
        self.trust = self.trust_radius_A
        self.following = self._hinted(stale=True)

    def needs_refresh(self, f_now: float, curvature: float, mode: np.ndarray,
                      step_index: int) -> bool:
        if self.known.refreshes >= self.max_refreshes:
            return False
        if f_now <= self.fmax and not self.known.fresh:
            # converged on something the updated Hessian miscounts
            return True
        if (self.order == 1 and curvature < 0.0 and self.known.age.unchecked()
                and curvature_along(self.obj, self.x, mode, self.delta_A) > 0.0):
            logger.debug("eigenvector following: the mode's curvature is positive at step "
                         "%d, not as updated; Hessian computed anew", step_index)
            return True
        return False

    def update_hessian(self, step: np.ndarray, old_forces: np.ndarray,
                       step_index: int) -> None:
        if self.recompute_every and (step_index + 1) % self.recompute_every == 0:
            logger.debug("eigenvector following: Hessian recomputed at step %d",
                         step_index + 1)
            self.known.measure(self.x)
            self.following.stale = True
            return
        aged = (self.known.age.after(self.known.h, step, self.forces - old_forces,
                                     max_atom_norm(self.forces),
                                     self.trust / self.trust_radius_A)
                or self.known.strayed(self.x, self.energy, self.forces))
        if aged and self.known.refreshes < self.max_refreshes:
            logger.debug("eigenvector following: Hessian computed anew at step %d, "
                         "trust radius %.4f A", step_index + 1, self.trust)
            self.refresh()
        else:
            self.known.update(step, old_forces - self.forces)


def eigenvector_following(objective: Callable, x0: ArrayLike, *, order: int = 1,
                          mode_hint: ArrayLike | None = None,
                          hessian: ArrayLike | None = None,
                          initial_hessian: np.ndarray | None = None, fmax: float = 0.01,
                          max_steps: int = 200, trust_radius_A: float = 0.1,
                          recompute_every: int = 0,
                          delta_A: float = DEFAULT_SEPARATION_A,
                          curvature_floor_eV_A2: float = 1.0e-3,
                          max_energy_rise_eV: float = 5.0, max_refreshes: int = 5,
                          rigid: str = "none") -> SaddleResult:
    """Converge on a stationary point with ``order`` negative curvatures (0 or 1).

    ``hessian`` -- ``x -> (H, force_calls)`` -- defaults to the central finite
    difference; ``initial_hessian`` is a matrix to start from in its place,
    another potential's or an estimate's.  A Hessian that stops describing the
    surface -- it mispredicts the forces twice running, the trust radius has
    collapsed, the force no longer falls, or the curvature along the mode,
    measured each time an atom has gone 0.2 A, is positive and not
    negative as the updates have it -- is computed again where the
    search is, with the full trust radius, ``max_refreshes`` times at most;
    so is one that has the force converged and the wrong number of negative
    curvatures.  A matrix that was given and stops describing the surface, or leads to
    three times the least force met, is computed anew back where that force was.  A search
    on a matrix that was given or updated measures the
    curvature along its mode before it calls itself converged (two force
    calls), and has it computed anew when the sign is wrong.  ``mode_hint`` picks the mode to climb (a band tangent, a
    reaction vector); without it the lowest is taken.  Converged means the
    force is below ``fmax`` *and* the Hessian has exactly ``order`` negative
    eigenvalues below ``-curvature_floor``.

    ``trust_radius_A`` is the largest atom move per step; it shrinks when the
    quadratic model mispredicts the energy change and grows back when it
    predicts well.  This is a local method: started far from the quadratic
    region of a saddle it can climb the wrong way, which is why it stops once
    the energy has risen ``max_energy_rise_eV`` above the start.
    """
    if order not in (0, 1):
        raise ValueError("order must be 0 (minimum) or 1 (first-order saddle)")
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    x_init = np.asarray(x0, float).ravel().copy()
    state = _FollowingState(obj, x_init, order, mode_hint, hessian, initial_hessian,
                            fmax, trust_radius_A, recompute_every, delta_A, max_refreshes)
    history, converged, reason = [], False, ""
    curvature, mode = np.nan, np.zeros_like(x_init)

    def record(step):
        history.append(dict(step=step, energy_eV=state.energy,
                            fmax=max_atom_norm(state.forces),
                            curvature_eV_A2=curvature, negative=n_negative))

    for step_index in range(max_steps + 1):
        q = obj.projector.complement(state.x)
        values, vectors = np.linalg.eigh(q.T @ state.known.h @ q)
        n_negative = int(np.count_nonzero(values < -curvature_floor_eV_A2))
        followed, mode, curvature = state.following.pick(values, (q @ vectors).T)
        f_now = max_atom_norm(state.forces)
        record(step_index)
        logger.debug("eigenvector following step %d: energy %+.5f eV from the start, fmax "
                     "%.4f eV/A, followed curvature %.4f eV/A^2, %d negative, trust %.3f A, "
                     "%d force calls", step_index, state.energy - state.start_energy, f_now,
                     curvature, n_negative, state.trust, obj.calls - start_calls)
        if f_now <= fmax and n_negative == order and (order == 0 or curvature < 0.0):
            # by updates alone the sign along the mode is a guess
            converged = state.known.fresh or curvature_along(
                obj, state.x, mode, delta_A) * (-1.0 if order else 1.0) > 0.0
            if converged or state.known.refreshes >= max_refreshes:
                reason = "" if converged else (
                    "the curvature along the mode has the wrong sign")
                break
        if step_index == max_steps:
            reason = "step limit"
            break
        if state.needs_refresh(f_now, curvature, mode, step_index):
            state.refresh()
            continue
        gradient = -state.forces
        step, clipped = _within(q @ (vectors @ prfo_step(
            values, vectors.T @ (q.T @ gradient), followed)), state.trust)
        predicted = float(gradient @ step + 0.5 * step @ state.known.h @ step)
        state.x = state.x + step
        old_energy, old_forces = state.energy, state.forces
        state.energy, state.forces = obj(state.x)
        if not np.isfinite(state.energy) or state.energy - state.start_energy > max_energy_rise_eV:
            reason = (f"energy rose more than {max_energy_rise_eV:g} eV above "
                      "the start: the search left the region its Hessian "
                      "describes")
            record(step_index + 1)
            break
        state.trust = _adapted_trust(state.trust, trust_radius_A,
                                     state.energy - old_energy, predicted, clipped)
        state.update_hessian(step, old_forces, step_index)
    logger.info("eigenvector following %s after %d steps: energy %+.5f eV from the start, "
                "curvature %.4f eV/A^2, %d force calls%s",
                "converged" if converged else "stopped", len(history) - 1,
                state.energy - state.start_energy, curvature, obj.calls - start_calls,
                f" ({reason})" if reason else "")
    return SaddleResult(
        method="eigenvector_following" if order == 1 else "rfo_minimization",
        x=state.x, energy_eV=state.energy, forces=state.forces,
        curvature_eV_A2=float(curvature), mode=mode, converged=converged,
        steps=len(history) - 1, force_calls=obj.calls - start_calls, reason=reason,
        history=history, start_energy_eV=state.start_energy,
        hessian_refreshes=state.known.refreshes)


def leave_extra_negative_modes(objective: Callable, x_saddle: np.ndarray,
                               mode: ArrayLike | None, *, fmax: float = 0.005,
                               max_steps: int = 200, recompute_every: int = 10,
                               displacement_A: float = 0.05, max_cycles: int = 3,
                               delta_A: float = DEFAULT_SEPARATION_A,
                               curvature_floor_eV_A2: float = 1.0e-4,
                               soft_direction: ArrayLike | None = None,
                               initial_hessian: np.ndarray | None = None,
                               rigid: str = "none") -> SaddleResult:
    """The first-order saddle beside a higher-order one along its soft modes.

    A methyl or ether torsion at the top of its rotation, at a saddle whose
    reaction mode is elsewhere, is a second negative curvature of a few
    meV: the same transition state in an eclipsed rotamer. A symmetric
    start keeps the gradient out of that mode, so no search that follows
    forces leaves it. Each cycle: the Hessian at ``x``; the negative modes
    other than the one most like ``mode``; if any, a displacement of
    ``displacement_A`` (largest atom move) along the lowest of them, both
    signs, eigenvector following from each, and the lower converged result
    is the next ``x``. ``escaped_modes`` counts the cycles that moved.
    ``mode=None`` takes the most negative curvature as the reaction's: a
    bond-breaking mode is far stiffer than a torsion.

    ``soft_direction`` replaces the search for the soft mode: one push along
    it, of the sign given, and eigenvector following from there. A
    mass-weighted vibrational analysis sees a hydrogen torsion's negative
    curvature where the Cartesian Hessian's is below any floor that clears
    its noise, so the caller that ran one passes the mode it found, and its
    Hessian as ``initial_hessian``: the search starts on it, and computes
    another when it stops describing the surface, not every
    ``recompute_every`` steps.
    Without a converged result in a cycle the search stops there, with
    ``reason`` saying so and ``x`` the point it could not leave.
    """
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    x = np.asarray(x_saddle, float).ravel().copy()
    reaction = None if mode is None else np.asarray(mode, float).ravel()
    if reaction is not None and not np.linalg.norm(reaction) > 0.0:
        reaction = None
    energy, forces = obj(x)
    start_energy = energy
    escaped, reason, steps, curvature = 0, "", 0, float("nan")
    converged = True
    history = []
    if soft_direction is not None:
        soft = np.asarray(soft_direction, float).ravel()
        step = displacement_A * soft / max_atom_norm(soft)
        result = eigenvector_following(obj, x + step, order=1, mode_hint=reaction,
                                       fmax=fmax, max_steps=max_steps,
                                       initial_hessian=initial_hessian,
                                       recompute_every=recompute_every
                                       if initial_hessian is None else 0, delta_A=delta_A,
                                       curvature_floor_eV_A2=curvature_floor_eV_A2,
                                       rigid=rigid)
        return replace(result, force_calls=obj.calls - start_calls,
                       start_energy_eV=start_energy,
                       escaped_modes=int(result.converged),
                       reason=result.reason if result.converged else
                       f"no first-order saddle beside the soft mode ({result.reason})")
    for cycle in range(max_cycles + 1):
        h, _ = finite_difference_hessian(obj, x, delta_A)
        q = obj.projector.complement(x)
        values, vectors = np.linalg.eigh(q.T @ h @ q)
        cartesian = (q @ vectors).T
        followed = int(np.argmin(values)) if reaction is None             else int(np.argmax(np.abs(cartesian @ reaction)))
        if reaction is None:
            reaction = cartesian[followed].copy()
        curvature = float(values[followed])
        extra = [i for i in range(len(values))
                 if i != followed and values[i] < -curvature_floor_eV_A2]
        history.append(dict(cycle=cycle, energy_eV=energy, fmax=max_atom_norm(forces),
                            reaction_curvature_eV_A2=curvature,
                            extra_curvatures_eV_A2=[float(values[i]) for i in extra]))
        if not extra:
            break
        if cycle == max_cycles:
            converged, reason = False, "cycle limit with a soft negative mode left"
            break
        soft = cartesian[extra[0]]
        step = displacement_A * soft / max_atom_norm(soft)
        trials = [eigenvector_following(obj, x + sign * step, order=1, mode_hint=reaction,
                                        fmax=fmax, max_steps=max_steps,
                                        recompute_every=recompute_every, delta_A=delta_A,
                                        curvature_floor_eV_A2=curvature_floor_eV_A2,
                                        rigid=rigid)
                  for sign in (1.0, -1.0)]
        steps += sum(t.steps for t in trials)
        good = [t for t in trials if t.converged]
        if not good:
            converged, reason = False, "no first-order saddle beside the soft mode"
            break
        best = min(good, key=lambda t: t.energy_eV)
        x, energy, forces, reaction = best.x, best.energy_eV, best.forces, best.mode
        escaped += 1
    logger.info("saddle: left %d soft negative mode(s), %+.5f eV, %d force calls%s",
                escaped, energy - start_energy, obj.calls - start_calls,
                f" ({reason})" if reason else "")
    return SaddleResult(
        method="eigenvector_following", x=x, energy_eV=energy, forces=forces,
        curvature_eV_A2=curvature, mode=reaction / np.linalg.norm(reaction),
        converged=converged, steps=steps, force_calls=obj.calls - start_calls,
        reason=reason, history=history, start_energy_eV=start_energy,
        escaped_modes=escaped)


def relax_with_mode_following(objective: Callable, x0: ArrayLike,
                              settings: FollowingSettings = FollowingSettings(), *,
                              rigid: str = "none", seed: int = 0) -> MinimumResult:
    """Relax to a stationary point, then leave it along any negative mode.

    Each cycle: minimize; find the lowest curvature; stop if it is above
    ``-floor``; otherwise displace by ``displacement_A`` (largest atom move)
    along the mode -- both signs, keeping the lower relaxed energy -- and go
    again.  A displacement that relaxes straight back to the saddle is doubled
    for the next cycle, up to four times the setting.
    """
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    x = np.asarray(x0, float).ravel().copy()
    cycles = []
    displacement = settings.displacement_A
    converged, reason = False, ""
    curvature = np.nan
    relaxed = None
    for cycle in range(settings.max_cycles + 1):
        relaxed = minimize(obj, x, fmax=settings.fmax,
                           max_steps=settings.max_relax_steps,
                           max_step=settings.max_step, optimizer=settings.optimizer)
        x = relaxed.x
        values, modes, method, calls, sure = lowest_modes(obj, x, relaxed.forces,
                                                          settings, seed + cycle)
        curvature = float(values[0])
        unstable = int(np.count_nonzero(values < -settings.curvature_floor_eV_A2))
        entry = dict(cycle=cycle, energy_eV=relaxed.energy_eV, fmax=relaxed.fmax,
                     relaxation_converged=relaxed.converged,
                     lowest_curvature_eV_A2=curvature, unstable_modes=unstable,
                     curvature_method=method, curvature_calls=int(calls),
                     curvature_converged=bool(sure),
                     displaced=False)
        cycles.append(entry)
        if curvature >= -settings.curvature_floor_eV_A2:
            converged = relaxed.converged
            if not converged:
                reason = "relaxation did not reach fmax"
            break
        if cycle == settings.max_cycles:
            reason = "cycle limit with a negative curvature left"
            break
        mode = modes[0]
        step = displacement * mode / max_atom_norm(mode)
        trials = []
        for sign in ((1.0, -1.0) if settings.both_signs else (1.0,)):
            trial = minimize(obj, x + sign * step, fmax=settings.fmax,
                             max_steps=settings.max_relax_steps,
                             max_step=settings.max_step, optimizer=settings.optimizer)
            trials.append((sign, trial))
        sign, best = min(trials, key=lambda pair: pair[1].energy_eV)
        drop = relaxed.energy_eV - best.energy_eV
        entry.update(displaced=True, displacement_A=displacement,
                     chosen_sign=sign, energy_drop_eV=float(drop),
                     trial_energies_eV={("+" if s > 0 else "-"): t.energy_eV
                                        for s, t in trials})
        if drop <= 1.0e-6:
            displacement = min(2.0 * displacement, 4.0 * settings.displacement_A)
        else:
            x = best.x
    return MinimumResult(x=relaxed.x, energy_eV=relaxed.energy_eV,
                         forces=relaxed.forces, lowest_curvature_eV_A2=curvature,
                         converged=converged, force_calls=obj.calls - start_calls,
                         cycles=cycles, reason=reason)


def descend_from_saddle(objective: Callable, x_saddle: np.ndarray, mode: np.ndarray, *,
                        displacement_A: float = 0.1, fmax: float = 0.01,
                        max_steps: int = 5000, max_step: float = 0.2,
                        rigid: str = "none", optimizer: str = "fire",
                        true_minima: FollowingSettings | None = None) -> dict[str, MinimizationResult]:
    """Relax from the saddle displaced each way along ``mode``.

    ``"plus"`` is the side ``+mode`` points to.  Started off the saddle along
    its only unstable direction, a plain minimizer cannot stop on *that*
    saddle again, but it can stop on another stationary point. A saddle with a
    mirror plane (a four-center elimination, with the moving atoms in the
    plane) has a gradient that keeps the plane. A descent from it stays in
    the plane, and it stops where the plane has its lowest point: an eclipsed
    conformer, say, which is a minimum within the plane and a saddle of the
    torsion out of it. With ``true_minima`` each side is then continued by
    :func:`relax_with_mode_following` with those settings: its lowest
    curvature is tested, and a negative one is left along its mode until none
    is. ``escaped_saddles`` on each result counts the times that happened.
    ``optimizer`` is that of :func:`~srxnkit.saddles.optimize.minimize`.
    """
    obj = as_counted(objective, rigid)
    x = np.asarray(x_saddle, float).ravel()
    m = np.asarray(mode, float).ravel()
    step = displacement_A * m / max_atom_norm(m)
    sides = {}
    for name, sign in (("plus", 1.0), ("minus", -1.0)):
        result = minimize(obj, x + sign * step, fmax=fmax, max_steps=max_steps,
                          max_step=max_step, optimizer=optimizer)
        if true_minima is not None:
            calls = obj.calls
            relaxed = relax_with_mode_following(obj, result.x, true_minima, rigid=rigid)
            result = MinimizationResult(
                x=relaxed.x, energy_eV=relaxed.energy_eV, forces=relaxed.forces,
                converged=result.converged and relaxed.converged,
                steps=result.steps + len(relaxed.cycles),
                force_calls=result.force_calls + obj.calls - calls,
                escaped_saddles=relaxed.escaped_saddles)
            if relaxed.escaped_saddles:
                logger.info("descent %s: left %d stationary point(s) with a negative "
                            "curvature, now %.5f eV", name, relaxed.escaped_saddles,
                            relaxed.energy_eV)
        sides[name] = result
    return sides
