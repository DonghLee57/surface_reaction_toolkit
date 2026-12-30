"""Following a mode to a saddle on a surrogate taught by every force on the way.

Physics:
    A Hessian by finite differences costs two force calls for each coordinate and is out
    of date some tenths of an A farther.  Most of it is not needed: a search has to know
    the mode it climbs, whether another curvature is negative, and roughly the rest.
    Here the rest comes from a Gaussian process on the structures computed so far, those
    of a band among them, and the two that decide are measured with forces.

Algorithm:
    Each round fits the process to the nearest structures known, walks on it
    (:func:`~srxnkit.surrogate.saddle_walk.walk_to_saddle`) and computes the force where
    the walk ended.  How far a walk may go follows from how well that force was
    predicted.  A mode that no longer goes down on the process is
    measured again.  Where the force vanishes the curvature along the mode and the lowest one
    beside it are measured by products of the true Hessian with single vectors
    (:func:`~srxnkit.saddles.curvature.davidson_lowest`); off a second negative one the
    search goes on.  So the force calls do not grow in proportion to the coordinates.

    Learning a surface on the way to a saddle: Koistinen et al., J. Chem. Phys. 147,
    152720 (2017); Denzel and Kastner, J. Chem. Theory Comput. 14, 5777 (2018).  The
    lowest modes by an iterative eigensolver in place of the Hessian: Hermes, Sargsyan,
    Najm and Zador, J. Chem. Theory Comput. 15, 6536 (2019).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from ..saddles.curvature import DEFAULT_SEPARATION_A, davidson_lowest
from ..saddles.objective import as_counted, max_atom_norm
from ..saddles.results import SaddleResult
from .coordinates import CartesianCoordinates
from .derivative_gp import SurrogateSurface
from .saddle_walk import walk_to_saddle

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import ArrayLike

    from .coordinates import CoordinateMap

__all__ = ["SurrogateFollowingSettings", "surrogate_following"]

logger = logging.getLogger(__name__)

#: a force this far off its prediction, as a part of the force before, halves the reach;
#: one nearer than half of it lengthens the reach
MISPREDICTED = 0.5
#: a walk that ends on more than this many times the force before and :data:`WALL_EV_A`,
#: and was mispredicted, is not gone: only learned from
WORSE, WALL_EV_A = 1.5, 0.05
#: the features are listed again this far from where they were, A
RELISTED_A = 0.5
#: products at least for the lowest curvature beside the mode, and how much of a random
#: direction its start has beside the guess of the surrogate
LEAST_PRODUCTS, NOISE = 6, 1.0
#: rounds between two looks for hyperparameters
REFITTED = 10


@dataclass(frozen=True)
class SurrogateFollowingSettings:
    """Settings of :func:`surrogate_following`.

    Attributes:
        fmax: the force on an atom at which a saddle is one, eV/A.
        max_evaluations: the most force calls, those for curvatures included.
        max_structures: how many structures the surrogate is fitted to, the nearest.
        reach_A: how far from computed structures the first walk may go, largest atom
            move.
        max_reach_A: how far any may go.
        min_reach_A: how far one may always go.
        curvature_floor_eV_A2: a curvature above minus this is not negative.
        max_energy_rise_eV: how far above the start the search may go.
        max_pushes: how often the search is pushed off a second negative curvature.
        push_A: that push, largest atom move.
        delta_A: displacement for a product with the Hessian.
    """

    fmax: float = 0.01
    max_evaluations: int = 300
    max_structures: int = 30
    reach_A: float = 0.2
    max_reach_A: float = 0.3
    min_reach_A: float = 0.02
    curvature_floor_eV_A2: float = 0.01
    max_energy_rise_eV: float = 5.0
    max_pushes: int = 5
    push_A: float = 0.1
    delta_A: float = DEFAULT_SEPARATION_A

    def __post_init__(self) -> None:
        check_settings(positive={name: getattr(self, name) for name in (
            "fmax", "max_evaluations", "max_structures", "reach_A", "max_reach_A",
            "min_reach_A", "push_A", "delta_A", "max_energy_rise_eV")},
            not_negative=dict(curvature_floor_eV_A2=self.curvature_floor_eV_A2,
                              max_pushes=self.max_pushes))


class _Search:
    """Where the search is, and all it has computed."""

    def __init__(self, obj, x, known, coordinates, settings):
        self.obj, self.settings, self.coordinates = obj, settings, coordinates
        self.start_calls = obj.calls
        self.seen = [(np.asarray(a, float).ravel().copy(), float(e),
                      np.asarray(f, float).ravel().copy()) for a, e, f in known]
        self.surface = self.listed_at = None
        self.fits = 0
        self.here = self.compute(x)
        self.mode, self.curvature = None, float("nan")

    @property
    def spent(self):
        return self.obj.calls - self.start_calls

    def compute(self, x):
        self.seen.append((x.copy(), *self.obj(x)))
        return self.seen[-1]

    def fit(self):
        """The surrogate of the structures nearest to where the search is."""
        x = self.here[0]
        near = sorted(self.seen, key=lambda s: max_atom_norm(s[0] - x))
        near = near[:self.settings.max_structures]
        before = self.surface
        if self.listed_at is None or max_atom_norm(x - self.listed_at) > RELISTED_A:
            self.listed_at, self.features, before = x, self.coordinates(
                [s[0] for s in near]), None
        self.surface = SurrogateSurface(self.features)
        for s in near:                   # the nearest first: its energy is the reference
            self.surface.add(*s)
        if before is not None:
            self.surface.start_from(before)
        self.surface.fit(optimize=before is None or self.fits % REFITTED == 0)
        self.fits += 1

    def lowest(self, start, against=(), least=1, most=20):
        x, _, forces = self.here
        return davidson_lowest(self.obj, x, forces, start, self.surface.hessian(x),
                               against=against, h=self.settings.delta_A,
                               max_iterations=most, min_iterations=least,
                               seen=self.seen)

    def measure_mode(self, start, most=20):
        found = self.lowest(start, most=most)
        self.mode, self.curvature = found.vector, found.curvature_eV_A2

    def beside_mode(self, rng):
        """The lowest curvature beside that of the mode, measured; ``None`` where the
        mode is all that can move."""
        x = self.here[0]
        free = self.obj.projector.complement(x)
        if free.shape[1] < 2:
            return None
        out = np.eye(x.size) - np.outer(self.mode, self.mode)
        q = free @ np.linalg.svd(free.T @ out @ free)[0][:, :-1]
        _, vectors = np.linalg.eigh(q.T @ self.surface.hessian(x) @ q)
        # a symmetric guess stays symmetric, and the mode missed is the one that is not
        noise = rng.normal(size=q.shape[1])
        start = q @ (vectors[:, 0] + NOISE * noise / np.linalg.norm(noise))
        return self.lowest(start, against=[self.mode], least=LEAST_PRODUCTS)


def _where_force_vanishes(search: _Search, rng, pushes: int) -> tuple:
    """``(done, reason, pushed)`` at a stationary point: a saddle by its two lowest
    curvatures, a push off a second negative one, or the reason why neither."""
    s = search.settings
    search.measure_mode(search.mode)
    if search.curvature >= -s.curvature_floor_eV_A2:
        search.measure_mode(rng.normal(size=search.here[0].size), most=25)
    if search.curvature >= -s.curvature_floor_eV_A2:
        return True, "no negative curvature where the force vanishes", False
    beside = search.beside_mode(rng)
    if beside is None or beside.curvature_eV_A2 >= -s.curvature_floor_eV_A2:
        return True, "", False
    if pushes >= s.max_pushes:
        return True, "a second negative curvature is left", False
    x, _, forces = search.here
    downhill = beside.vector * (1.0 if forces @ beside.vector >= 0.0 else -1.0)
    logger.debug("surrogate following: off a second curvature of %.4f eV/A^2",
                 beside.curvature_eV_A2)
    search.here = search.compute(x + s.push_A * downhill / max_atom_norm(downhill))
    return False, "", True


def surrogate_following(objective: Callable, x0: ArrayLike,
                        mode_hint: ArrayLike | None = None,
                        settings: SurrogateFollowingSettings = SurrogateFollowingSettings(),
                        *, known: Iterable[tuple] = (),
                        coordinates: Callable[[list], CoordinateMap] | None = None,
                        rigid: str = "none", seed: int = 0) -> SaddleResult:
    """A first-order saddle near ``x0``, without a full Hessian.

    Args:
        objective: ``x -> (energy eV, forces eV/A)``.
        x0: flat coordinates to start from, A.
        mode_hint: the direction to climb, a band tangent; random without one.
        settings: of the search.
        known: structures computed before, ``(x, energy, forces)``: the images of a band.
        coordinates: what makes the features of the surrogate from a list of structures
            near which they are used; the Cartesian coordinates by default.
        rigid: rigid motion that costs nothing, ``"none"``, ``"translations"`` or ``"all"``.
        seed: of the random directions.

    Returns:
        ``converged`` when the force is below ``fmax`` and, both measured with the forces
        of ``objective``, the curvature along the mode is negative and the lowest found
        beside it is not.  An iterative search can miss a mode: the order of the saddle is
        for a full Hessian to count (:func:`~srxnkit.saddles.curvature.finite_difference_hessian`).
    """
    s, rng = settings, np.random.default_rng(seed)
    obj = as_counted(objective, rigid)
    x = np.asarray(x0, float).ravel().copy()
    search = _Search(obj, x, known, coordinates or (lambda near: CartesianCoordinates()), s)
    start_energy = search.here[1]
    search.fit()
    search.measure_mode(rng.normal(size=x.size) if mode_hint is None else mode_hint, most=6)
    reach, pushes, steps, history = s.reach_A, 0, 0, []
    done, reason = False, ""
    while True:
        x, energy, forces = search.here
        left = max_atom_norm(forces)
        history.append(dict(step=steps, energy_eV=energy, fmax=left, reach_A=reach,
                            curvature_eV_A2=search.curvature, force_calls=search.spent))
        if search.spent >= s.max_evaluations:
            reason = "evaluation limit"
            break
        search.fit()
        if left <= s.fmax:
            done, reason, pushed = _where_force_vanishes(search, rng, pushes)
            if done:
                break
            pushes += pushed
            continue
        walk = walk_to_saddle(search.surface, x, search.mode, reach_A=reach,
                              max_force_std_eV_A=np.inf, fmax=0.1 * s.fmax, rigid=rigid)
        guessed = obj.project(search.surface(walk.x)[1], walk.x)
        there = search.compute(walk.x)
        steps += 1
        wrong, now = max_atom_norm(there[2] - guessed), max_atom_norm(there[2])
        logger.debug("surrogate following step %d: energy %+.5f eV from the start, fmax "
                     "%.4f eV/A, %.4f off, reach %.3f A, %d force calls", steps,
                     there[1] - start_energy, now, wrong, reach, search.spent)
        scale = MISPREDICTED * max(left, 0.05)
        if not (now <= WORSE * left + WALL_EV_A or wrong <= scale):
            reach = max(0.5 * min(reach, max_atom_norm(walk.x - x)), s.min_reach_A)
            continue
        if wrong > scale:
            reach = max(0.5 * reach, s.min_reach_A)
        elif wrong < 0.5 * scale:
            reach = min(1.5 * reach, s.max_reach_A)
        search.here, search.mode, search.curvature = there, walk.mode, walk.curvature_eV_A2
        if there[1] - start_energy > s.max_energy_rise_eV:
            reason = f"energy rose more than {s.max_energy_rise_eV:g} eV above the start"
            break
        if search.curvature >= 0.0:      # climbed on, it leads up any wall
            search.fit()
            search.measure_mode(search.mode)
    x, energy, forces = search.here
    converged = done and not reason
    logger.info("surrogate following %s after %d steps: energy %+.5f eV from the start, "
                "curvature %.4f eV/A^2, %d force calls%s",
                "converged" if converged else "stopped", steps, energy - start_energy,
                search.curvature, search.spent, f" ({reason})" if reason else "")
    return SaddleResult(
        method="surrogate_following", x=x, energy_eV=energy, forces=forces,
        curvature_eV_A2=float(search.curvature), mode=search.mode, converged=converged,
        steps=steps, force_calls=search.spent, reason=reason, history=history,
        start_energy_eV=start_energy, escaped_modes=pushes)
