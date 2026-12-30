"""The nudged elastic band, with a climbing image.

A chain of images between two minima, each relaxed under the true force
perpendicular to the path plus a spring force along it, finds the minimum
energy path (Jonsson, Mills and Jacobsen, 1998).  The tangent is the improved
one of Henkelman and Jonsson (J. Chem. Phys. 113, 9978 (2000)), which follows
the uphill neighbor and so does not kink the band where the energy is flat.
The climbing image (Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901
(2000)) feels no spring and the inverted parallel force, so it converges onto
the saddle itself instead of the band's best guess between two images.

The band is only as good as its endpoints: they must be minima of the same
potential, with atoms in the same order and already unwrapped across periodic
boundaries (whatever builds the objective does that).  And a converged band gives the highest
saddle *on the path it started from*; a different interpolation can reach a
different, lower one.  That is not a defect this module can see.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from ..saddles.objective import as_counted, max_atom_norm
from ..saddles.optimize import Fire, LimitedBFGS
from ..saddles.results import NEBResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import ArrayLike

__all__ = [
    "NEBSettings",
    "band_forces",
    "band_maxima",
    "energy_profile",
    "interpolate",
    "nudged_elastic_band",
    "path_length",
    "spline_maximum",
    "tangent",
]

logger = logging.getLogger(__name__)

#: how the images are moved
OPTIMIZERS = {"fire": Fire, "lbfgs": LimitedBFGS}
#: L-BFGS has lost a band whose largest force is this many times the lowest it had, or
#: that had no lower one for so many steps
RUNAWAY, STALLED_STEPS = 10.0, 15


@dataclass(frozen=True)
class NEBSettings:
    """``n_images`` counts the movable images, not the two endpoints.

    ``climb_after_fmax``: the climbing image switches on once every image feels
    less than this; climbing from the start on a raw interpolation pulls one
    image up a slope the rest of the band has not yet found.

    ``climb_stretch_limit``: once the band is longer than this multiple of
    its length when the climbing image switched on, the climb has left the
    path -- a climbing image moves along the band and changes its length
    little -- and the band is put back as it was then and relaxed to the end
    without a climbing image (:attr:`NEBResult.climb_stopped` says why).

    ``optimizer``: ``"fire"``, or ``"lbfgs"``, which takes about a third of the force
    calls of FIRE to a loose ``fmax`` (:class:`~srxnkit.saddles.optimize.LimitedBFGS`).
    A band it loses is put back as it was with the lowest force, and FIRE goes on.
    """

    n_images: int = 7
    spring_eV_A2: float = 0.1
    climb: bool = True
    climb_after_fmax: float = 0.5
    climb_stretch_limit: float = 2.0
    fmax: float = 0.05
    max_steps: int = 2000
    max_step: float = 0.2
    optimizer: str = "fire"

    def __post_init__(self) -> None:
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}")
        if self.n_images < 1:
            raise ValueError("a band needs at least one movable image")
        if self.spring_eV_A2 <= 0.0:
            raise ValueError("the spring constant must be positive")
        if self.climb_stretch_limit <= 1.0:
            raise ValueError("climb_stretch_limit must be above 1")
        check_settings(positive=dict(max_step=self.max_step),
                       not_negative=dict(fmax=self.fmax, max_steps=self.max_steps,
                                         climb_after_fmax=self.climb_after_fmax))


def interpolate(x_initial: ArrayLike, x_final: ArrayLike, n_images: int) -> list:
    """Straight-line images, endpoints included: ``n_images + 2`` arrays."""
    a = np.asarray(x_initial, float).ravel()
    b = np.asarray(x_final, float).ravel()
    if a.shape != b.shape:
        raise ValueError("the endpoints have different numbers of coordinates")
    return [a + (b - a) * k / (n_images + 1) for k in range(n_images + 2)]


def tangent(previous: np.ndarray, current: np.ndarray, following: np.ndarray,
            e_previous: float, e_current: float, e_following: float) -> np.ndarray:
    """The improved tangent at ``current``, unit length."""
    plus = following - current
    minus = current - previous
    if e_following > e_current > e_previous:
        t = plus
    elif e_following < e_current < e_previous:
        t = minus
    else:
        d_max = max(abs(e_following - e_current), abs(e_previous - e_current))
        d_min = min(abs(e_following - e_current), abs(e_previous - e_current))
        if e_following > e_previous:
            t = plus * d_max + minus * d_min
        else:
            t = plus * d_min + minus * d_max
    norm = float(np.linalg.norm(t))
    if norm == 0.0:
        t = following - previous
        norm = float(np.linalg.norm(t))
    if norm == 0.0:
        raise ValueError("three images of the band are one structure: there is no "
                         "path between equal ends")
    return t / norm


def band_forces(images: Sequence[ArrayLike], energies: np.ndarray,
                forces: Sequence[ArrayLike], spring: float,
                climbing_index: int | None) -> tuple:
    """NEB forces on the movable images and the tangent at each of them."""
    effective, tangents = [], []
    for i in range(1, len(images) - 1):
        tau = tangent(images[i - 1], images[i], images[i + 1],
                      energies[i - 1], energies[i], energies[i + 1])
        f = forces[i]
        parallel = float(f @ tau)
        if i == climbing_index:
            f_eff = f - 2.0 * parallel * tau
        else:
            stretch = (np.linalg.norm(images[i + 1] - images[i])
                       - np.linalg.norm(images[i] - images[i - 1]))
            f_eff = f - parallel * tau + spring * stretch * tau
        effective.append(f_eff)
        tangents.append(tau)
    return effective, tangents


class _BestBand:
    """The band with the lowest force so far, and whether L-BFGS has lost it."""

    def __init__(self):
        self.worst, self.step, self.band = np.inf, 0, None

    def lost(self, worst, step, path, energies, forces, effective):
        if worst < self.worst:
            self.worst, self.step = worst, step
            self.band = ([x.copy() for x in path], energies.copy(), list(forces), effective)
        return worst > RUNAWAY * self.worst or step - self.step >= STALLED_STEPS


def nudged_elastic_band(objective: Callable, x_initial: ArrayLike, x_final: ArrayLike,
                        settings: NEBSettings = NEBSettings(), *,
                        images: Sequence[ArrayLike] | None = None,
                        ends: Sequence[tuple] | None = None,
                        rigid: str = "none") -> NEBResult:
    """Relax a band from ``x_initial`` to ``x_final``.

    This is the band relaxation alone, on flat coordinate arrays: it starts
    from a straight line, takes the numbering of both endpoints as given and
    checks nothing about the start.  A transition state between two
    structures needs more around it: endpoints prepared (periodic unwrapping,
    bond-preserving relabeling, :mod:`srxnkit.graphs.relabeling`), a starting
    band built and checked (IDPP, or images in which ligands go around the
    metal where it would tear one or pass it through), the climbing image refined and
    the saddle verified.

    ``images`` (endpoints included) replaces the straight-line start, for an
    interpolation built elsewhere or a band being continued.  ``ends`` --
    ``((energy, forces), (energy, forces))`` of the two endpoints when they are
    known, a band between two images of another: they never move, so each step
    costs one force call per movable image and the start two more without them.
    Converged means
    every movable image is below ``fmax`` -- with the climbing image switched
    on, when ``settings.climb`` asks for one.
    """
    obj = as_counted(objective, rigid)
    start_calls = obj.calls
    path = ([np.asarray(p, float).ravel().copy() for p in images]
            if images is not None else
            interpolate(x_initial, x_final, settings.n_images))
    if images is not None and len(path) != settings.n_images + 2:
        raise ValueError(f"{len(path)} images given; expected "
                         f"{settings.n_images + 2} with the endpoints")
    first, last = (obj(path[0]), obj(path[-1])) if ends is None else (
        (float(e), np.asarray(f, float).ravel()) for e, f in ends)
    evaluated = [first, *(obj(p) for p in path[1:-1]), last]
    energies = np.array([e for e, _ in evaluated])
    forces = [f for _, f in evaluated]
    n_inner = len(path) - 2
    width = path[0].size
    mover = OPTIMIZERS[settings.optimizer](max_step=settings.max_step)
    best = _BestBand()
    climbing = None
    climb_stopped = None
    at_climb = None                  # the band when the climbing image switched on
    history = []
    converged = False
    steps = 0
    while True:
        if settings.climb and climbing is None and climb_stopped is None:
            trial, _ = band_forces(path, energies, forces, settings.spring_eV_A2, None)
            if max(max_atom_norm(f) for f in trial) < settings.climb_after_fmax:
                climbing = 1 + int(np.argmax(energies[1:-1]))
                at_climb = ([x.copy() for x in path], energies.copy(),
                            [f.copy() for f in forces], path_length(path))
                mover.reset()
                best = _BestBand()
        elif climbing is not None:
            length = path_length(path)
            if length > settings.climb_stretch_limit * at_climb[3]:
                climb_stopped = (
                    f"step {steps}: the band grew from {at_climb[3]:.2f} to "
                    f"{length:.2f} A with image {climbing} climbing, its highest "
                    f"image {energies.max() - energies[0]:+.3f} eV over the first")
                logger.warning("band: climbing image switched off and the band put "
                               "back as it was when it switched on (%s)", climb_stopped)
                path = [x.copy() for x in at_climb[0]]
                energies = at_climb[1].copy()
                forces = [f.copy() for f in at_climb[2]]
                climbing = None
                mover.reset()
                best = _BestBand()
            else:
                climbing = 1 + int(np.argmax(energies[1:-1]))
        effective, tangents = band_forces(path, energies, forces,
                                          settings.spring_eV_A2, climbing)
        worst = max(max_atom_norm(f) for f in effective)
        history.append(dict(step=steps, fmax=worst,
                            max_energy_eV=float(energies.max()),
                            climbing_index=climbing))
        logger.debug("band step %d: fmax %.4f eV/A, highest image %.5f eV (%+.4f eV over "
                     "the first), climbing image %s, %d force calls", steps, worst,
                     energies.max(), energies.max() - energies[0], climbing,
                     obj.calls - start_calls)
        if worst <= settings.fmax and (climbing is not None or not settings.climb
                                       or climb_stopped is not None):
            converged = True
            break
        if steps >= settings.max_steps:
            break
        if isinstance(mover, LimitedBFGS) and best.lost(
                worst, steps, path, energies, forces, effective):
            logger.info("band: L-BFGS lost it at step %d, fmax %.3f eV/A; back to that of "
                        "%.3f, with FIRE", steps, worst, best.worst)
            path, energies, forces, effective = best.band
            mover = Fire(max_step=settings.max_step)
        inner = np.concatenate(path[1:-1])
        moved = mover.step(inner, np.concatenate(effective))
        for k in range(n_inner):
            path[k + 1] = moved[k * width:(k + 1) * width]
            energies[k + 1], forces[k + 1] = obj(path[k + 1])
        steps += 1
    logger.info("band %s after %d steps: fmax %.4f eV/A, highest image %+.4f eV over the "
                "first, %d force calls", "converged" if converged else "not converged",
                steps, worst, energies.max() - energies[0], obj.calls - start_calls)
    full_tangents = [_end_tangent(path[0], path[1])] + tangents + \
        [_end_tangent(path[-2], path[-1])]
    return NEBResult(images=path, energies_eV=energies, forces=forces,
                     tangents=full_tangents, climbing_index=climbing,
                     converged=converged, steps=steps,
                     force_calls=obj.calls - start_calls,
                     spring_eV_A2=settings.spring_eV_A2, history=history,
                     climb_stopped=climb_stopped)


def path_length(images: Sequence[ArrayLike]) -> float:
    """The length of the band as a polyline through its images, A."""
    return float(sum(np.linalg.norm(b - a) for a, b in pairwise(images)))


def band_maxima(energies: ArrayLike, tolerance_eV: float = 1.0e-3) -> list:
    """The interior images that are local maxima of the band, highest first.

    An image counts when it is above the image before it, not below the one
    after it, and more than ``tolerance_eV`` above the lower of the two.  A
    flat top of equal images counts once, at its first image.  A band across
    an intermediate minimum has one maximum per step.  Only the climbing image
    has converged onto its saddle; the others bracket theirs, and are the
    starts of the searches that refine them.
    """
    e = np.asarray(energies, float)
    found = [i for i in range(1, len(e) - 1)
             if e[i] > e[i - 1] and e[i] >= e[i + 1]
             and e[i] - min(e[i - 1], e[i + 1]) > tolerance_eV]
    return sorted(found, key=lambda i: -e[i])


def _end_tangent(a, b):
    d = b - a
    n = float(np.linalg.norm(d))
    return d / n if n else d


def _hermite(e0, e1, slope0, slope1, length, u):
    """The cubic Hermite energy at fraction ``u`` of a segment ``length`` long."""
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    return h00 * e0 + h10 * length * slope0 + h01 * e1 + h11 * length * slope1


def _slopes(result: NEBResult) -> np.ndarray:
    return np.array([-float(f @ t) for f, t in zip(result.forces, result.tangents)])


def spline_maximum(result: NEBResult, index: int, points: int = 101) -> dict:
    """Where the energy spline of :func:`energy_profile` peaks on the two
    segments beside image ``index``.

    A saddle narrower than the image spacing sits between two images, and
    the highest image is then on one flank of it, where the saddle's
    quadratic region may not reach; a search started there can climb the
    wrong way. The spline knows the slope at every image and puts its
    maximum near the saddle. Returns ``x`` (on the straight segment between
    the two images), ``tangent`` (that segment, unit length), ``energy_eV``
    (the spline's estimate), ``segment`` (its first image) and ``fraction``
    along it.
    """
    n = len(result.images)
    if not 0 < index < n - 1:
        raise ValueError(f"index must be an interior image, 1..{n - 2}")
    e = np.asarray(result.energies_eV, float)
    slope = _slopes(result)
    best = None
    for i in (index - 1, index):
        a, b = np.asarray(result.images[i], float), np.asarray(result.images[i + 1], float)
        length = float(np.linalg.norm(b - a))
        if length <= 0.0:
            continue
        u = np.linspace(0.0, 1.0, int(points))
        values = _hermite(e[i], e[i + 1], slope[i], slope[i + 1], length, u)
        k = int(np.argmax(values))
        if best is None or values[k] > best["energy_eV"]:
            best = dict(x=a + u[k] * (b - a), tangent=(b - a) / length,
                        energy_eV=float(values[k]), segment=i, fraction=float(u[k]))
    if best is None:
        return dict(x=np.asarray(result.images[index], float),
                    tangent=np.asarray(result.tangents[index], float),
                    energy_eV=float(e[index]), segment=index, fraction=0.0)
    return best


def energy_profile(result: NEBResult, points: int = 201) -> dict:
    """The energy along the band as a cubic Hermite spline in path length.

    Each image contributes its energy and its slope ``dE/ds = -F . tau`` -- the
    true force, not the NEB one -- so the spline knows the shape between
    images and its maximum estimates the barrier even when no image sits on
    the saddle.  With a converged climbing image the two agree, and how far
    apart they are is worth recording.
    """
    s = result.reaction_coordinate()
    e = np.asarray(result.energies_eV, float)
    slope = _slopes(result)
    grid = np.linspace(0.0, float(s[-1]), int(points))
    values = np.empty_like(grid)
    for j, g in enumerate(grid):
        i = min(int(np.searchsorted(s, g, side="right")) - 1, len(s) - 2)
        i = max(i, 0)
        length = s[i + 1] - s[i]
        if length <= 0.0:
            values[j] = e[i]
            continue
        values[j] = _hermite(e[i], e[i + 1], slope[i], slope[i + 1], length,
                             (g - s[i]) / length)
    peak = int(np.argmax(values))
    return dict(reaction_coordinate_A=s.tolist(), energies_eV=e.tolist(),
                slopes_eV_A=slope.tolist(), spline_coordinate_A=grid.tolist(),
                spline_energies_eV=values.tolist(),
                spline_max_eV=float(values[peak]),
                spline_max_coordinate_A=float(grid[peak]))
