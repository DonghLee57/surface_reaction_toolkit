"""A transition state with few evaluations: a band, then a saddle search, on a surrogate.

Physics:
    A surrogate is right only near what was evaluated.  So it proposes and the true
    surface, the *oracle*, decides: a saddle is accepted when the oracle's force at it is
    below ``fmax``, the oracle's own Hessian there has exactly one negative curvature and
    puts the stationary point within ``max_newton_step_A``, and the energy is above both
    ends.  A small force is not enough, for it vanishes at minima, at saddles of higher
    order and all along a flat valley, and the Hessian of the surrogate is the
    surrogate's opinion.

Algorithm:
    *The band.*  Each round fits the surrogate, relaxes a climbing-image band on it
    (:mod:`~srxnkit.surrogate.band_relaxation`) and evaluates **one** image: the one that
    reached the limit of what is known; else the one that could be highest,
    by energy plus ``energy_ucb`` standard deviations; else one farther than ``reach_A``
    from all data; else the climbing image.  When there is no such image, and the
    climbing image is known to ``switch_force_std_eV_A`` and flat to
    ``switch_fmax_eV_A``, the band is done.  An image found in a wall is taken back
    between its neighbors.

    *The saddle.*  Each round walks to a saddle of the surrogate
    (:mod:`~srxnkit.surrogate.saddle_walk`) and evaluates where the walk ended.  How far a
    walk may go shrinks when the force found is far from the one predicted, and grows
    back.  Once the oracle's force is below ``fmax`` its Hessian is computed.  With another
    number of negative curvatures than one, the displaced structures enter the surrogate
    and the search goes on: off a saddle of higher order along its extra mode, from a
    minimum back to the band.

    The choice of one image each round by its uncertainty, and the climbing image on a
    Gaussian process, are from the literature (``docs/surrogate_ts_report.md``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings
from ..paths.neb import NEBSettings, interpolate
from ..saddles.curvature import DEFAULT_SEPARATION_A
from ..saddles.objective import as_counted, max_atom_norm
from ..saddles.results import SaddleResult
from .band_relaxation import SurrogateBand, distances_to_known, relax_band
from .derivative_gp import RegressionSettings, SurrogateSurface
from .saddle_walk import WALKS, walk_to_saddle

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import ArrayLike

    from ..saddles.objective import Objective
    from .coordinates import CoordinateMap
    from .model import SurrogateModel

__all__ = ["SurrogateSearchResult", "SurrogateSearchSettings", "surrogate_saddle_search"]

logger = logging.getLogger(__name__)

ACQUISITIONS = ("auto", "force_uncertainty", "climbing", "upper_bound")


@dataclass(frozen=True)
class SurrogateSearchSettings:
    """Settings of :func:`surrogate_saddle_search`.

    Attributes:
        fmax: the oracle's force on an atom at which a saddle is one, eV/A.
        max_evaluations: the most oracle calls of the search, its check not counted.
        refine: ``"rfo"`` or ``"dimer"`` for the second stage; ``"none"`` keeps to the
            band until its climbing image has ``fmax``.
        acquisition: which image is evaluated: ``"auto"`` as described above, or always
            the least certain force, the climbing image, or the highest upper bound.
        verify: compute the oracle's Hessian at the saddle.  Without it a result is
            never ``verified``, and its order is not known.
        max_verifications: the most Hessians, one more after each wrong order.
        reach_A: how far from evaluated structures an image may go, largest atom move.
        max_force_std_eV_A: uncertainty of a force above which an image is not trusted.
        energy_ucb: standard deviations added to the energy of an image to ask whether
            it could be the highest.
        switch_fmax_eV_A: force on the climbing image at which the second stage starts.
        switch_force_std_eV_A: uncertainty of that force, at most.
        walk_reach_A: how far from evaluated structures a walk to the saddle may go.
        curvature_floor_eV_A2: a curvature above minus this is not negative.
        max_newton_step_A: how far, by the oracle's Hessian, the stationary point may
            still be, largest atom move: in a flat valley the force is below ``fmax``
            where nothing is stationary.
        delta_A: displacement of the oracle's Hessian.
        optimize_until: hyperparameters are looked for in every round up to this many
            structures, and then each time their number has grown by a fifth.
    """

    fmax: float = 0.01
    max_evaluations: int = 200
    refine: str = "rfo"
    acquisition: str = "auto"
    verify: bool = True
    max_verifications: int = 3
    reach_A: float = 0.5
    max_force_std_eV_A: float = 0.3
    energy_ucb: float = 2.0
    switch_fmax_eV_A: float = 0.3
    switch_force_std_eV_A: float = 0.3
    walk_reach_A: float = 0.3
    curvature_floor_eV_A2: float = 1.0e-3
    max_newton_step_A: float = 0.1
    delta_A: float = DEFAULT_SEPARATION_A
    optimize_until: int = 15

    def __post_init__(self) -> None:
        if self.max_evaluations < 3:
            raise ValueError("max_evaluations must be 3 or more: the ends are two")
        if self.refine not in ("none", *WALKS):
            raise ValueError(f"refine must be none or one of {WALKS}")
        if self.acquisition not in ACQUISITIONS:
            raise ValueError(f"acquisition must be one of {ACQUISITIONS}")
        check_settings(positive={name: getattr(self, name) for name in (
            "fmax", "max_evaluations", "reach_A", "max_force_std_eV_A", "switch_fmax_eV_A",
            "switch_force_std_eV_A", "walk_reach_A", "max_newton_step_A", "delta_A")},
            not_negative=dict(energy_ucb=self.energy_ucb,
                              curvature_floor_eV_A2=self.curvature_floor_eV_A2))


@dataclass
class SurrogateSearchResult:
    """What :func:`surrogate_saddle_search` found, and what it cost.

    Attributes:
        saddle: the last structure evaluated, with the oracle's energy and forces.
            ``converged`` says that its force is below ``fmax`` and, when that was
            asked for, that the oracle's Hessian makes it a saddle.
        verified: whether that Hessian was computed and the point is a saddle by it.
        curvatures_eV_A2: its eigenvalues, lowest first; ``None`` without it.
        hessian_eV_A2: that Hessian, rigid motion left out; ``None`` without it.
        band: the last band on the surrogate.
        surface: the surrogate, to be asked further.
        search_calls: oracle calls of the search, the two ends included.
        verification_calls: oracle calls of the Hessians.
        prior_calls: calls of the prior.
        rounds: one record per evaluation: ``stage``, ``why``, the oracle's ``fmax``, the
            energy, the error of the energy predicted, and the seconds of fit and search.
        capped: how many structures were too high and entered at their cap.
    """

    saddle: SaddleResult
    verified: bool
    curvatures_eV_A2: np.ndarray | None
    hessian_eV_A2: np.ndarray | None
    band: SurrogateBand | None
    surface: SurrogateModel
    search_calls: int
    verification_calls: int
    prior_calls: int
    rounds: list = field(default_factory=list)
    capped: int = 0

    @property
    def converged(self) -> bool:
        """That of the saddle."""
        return self.saddle.converged


class _Search:
    """The state both stages share: the oracle, the surrogate and the record."""

    def __init__(self, oracle, surface, settings, band_settings):
        self.oracle, self.surface, self.settings = oracle, surface, settings
        self.band_settings, self.rigid = band_settings, oracle.projector.kind
        self.rounds, self.capped, self.optimized_at = [], 0, 0
        self.checked = 0                 # oracle calls of the Hessians
        self.start = oracle.calls
        self.band = None
        self.ends_eV = -np.inf           # the higher end

    @property
    def spent(self):
        return self.oracle.calls - self.start - self.checked

    def known(self):
        return np.array([o.x for o in self.surface.observations])

    def enter(self, x, energy, forces):
        self.capped += self.surface.add(x, energy, forces) == "capped"

    def fit(self):
        n = len(self.surface.observations)
        again = n <= self.settings.optimize_until or n >= 1.2 * self.optimized_at
        if again:
            self.optimized_at = n
        begun = perf_counter()
        self.surface.fit(optimize=again)
        return perf_counter() - begun

    def evaluate(self, x, stage, why, fit_s, search_s):
        """The oracle at ``x``, entered and recorded: energy, forces, those predicted."""
        guess, guessed = self.surface(x)
        begun = perf_counter()
        energy, forces = self.oracle(x)
        oracle_s = perf_counter() - begun
        self.enter(x, energy, forces)
        fmax = max_atom_norm(forces) if np.isfinite(forces).all() else np.inf
        self.rounds.append(dict(
            stage=stage, why=why, energy_eV=energy, fmax=fmax, fit_s=fit_s,
            energy_error_eV=guess - energy, search_s=search_s, oracle_s=oracle_s,
            structures=len(self.surface.observations)))
        logger.debug("surrogate search, evaluation %d (%s, %s): %.5f eV, predicted %.5f, "
                     "fmax %.4f eV/A", self.spent, stage, why, energy, guess, fmax)
        return energy, forces, self.oracle.project(guessed, x)


def _image_to_evaluate(band: SurrogateBand, search: _Search) -> tuple[int, str, bool]:
    """``(image, why, whether the band is done)``."""
    s, inner = search.settings, range(1, len(band.images) - 1)
    known = search.known()
    sure = [search.surface.uncertainty(band.images[i]) for i in inner]
    force_std = np.array([u.force_eV_A for u in sure])
    upper = band.energies_eV[1:-1] + s.energy_ucb * np.array([u.energy_eV for u in sure])
    away = distances_to_known(np.array(band.images[1:-1]), known)
    peak = band.peak
    settled = band.stopped_by is None and band.climbing_index is not None
    top_known = (force_std[peak - 1] <= s.switch_force_std_eV_A
                 and away[peak - 1] <= s.reach_A)
    flat = max_atom_norm(search.oracle.project(band.forces[peak], band.images[peak]))
    rival = 1 + int(np.argmax(upper))
    # an image beside the top shares its hill: only one beyond them is another
    lower = all(upper[i - 1] <= band.energies_eV[peak] or abs(i - peak) <= 1
                for i in inner)
    done = bool(settled and top_known and flat <= s.switch_fmax_eV_A and lower
            and away.max() <= s.reach_A)
    if s.acquisition == "force_uncertainty":
        image, why = 1 + int(np.argmax(force_std)), "force uncertainty"
    elif s.acquisition == "climbing":
        image, why = peak, "climbing image"
    elif s.acquisition == "upper_bound":
        image, why = rival, "upper bound"
    elif band.stopped_by is not None:
        image, why = band.stopped_by, "reach"
    elif settled and lower and away.max() > s.reach_A:
        image, why = 1 + int(np.argmax(away)), "distance"
    elif settled and lower:
        image, why = peak, "climbing image"
    else:
        image, why = rival, "upper bound"
    if away[image - 1] < search.surface.settings.min_separation_A:
        image, why = 1 + int(np.argmax(force_std)), "force uncertainty"
    return image, why, done


def _withdrawn(images: list, search: _Search) -> list:
    """``images`` with those beside a structure that was too high taken back: onto the
    straight line between the nearest images that are not, and off a wall that is there
    too, along the force found at it."""
    s, observations = search.settings, search.surface.observations
    near = [search.surface.nearest(x) for x in images]
    bad = [observations[k].capped and gap <= s.reach_A for k, gap in near]
    bad[0] = bad[-1] = False
    out = list(images)
    for i in np.flatnonzero(bad):
        a = max(k for k in range(i) if not bad[k])
        b = min(k for k in range(i + 1, len(images)) if not bad[k])
        x = images[a] + (images[b] - images[a]) * (i - a) / (b - a)
        k, gap = search.surface.nearest(x)
        push = max_atom_norm(observations[k].forces)
        if observations[k].capped and gap < 0.5 * s.reach_A and push > 0.0:
            x = x + s.reach_A * observations[k].forces / push
        out[i] = x
    return out


def _band_stage(search: _Search, images: list) -> tuple:
    """Rounds of the band.  Returns ``(images, x, mode, energy, forces, found)``: the
    band, its climbing image as last evaluated, and whether that is a stationary point."""
    s = search.settings
    last = s.switch_fmax_eV_A
    x = mode = energy = forces = None
    while search.spent < s.max_evaluations:
        fit_s, begun = search.fit(), perf_counter()
        band = relax_band(search.surface, images, search.band_settings, reach_A=s.reach_A,
                          fmax=float(np.clip(0.1 * last, 0.3 * s.fmax, 0.05)),
                          rigid=search.rigid)
        search.band, images = band, band.images
        image, why, done = _image_to_evaluate(band, search)
        if done:
            image, why = band.peak, "climbing image"
        search_s = perf_counter() - begun
        x, mode = band.images[image].copy(), band.tangents[image - 1]
        energy, forces, _ = search.evaluate(x, "band", why, fit_s, search_s)
        left = search.rounds[-1]["fmax"]
        if search.surface.observations[search.surface.nearest(x)[0]].capped:
            images = _withdrawn(images, search)
            continue
        if image == band.peak:
            last = left
            if left <= s.fmax and done:
                return images, x, mode, energy, forces, True
            if done and s.refine != "none" and left <= 2.0 * s.switch_fmax_eV_A:
                return images, x, mode, energy, forces, False
    return images, x, mode, energy, forces, False


def _saddle_stage(search: _Search, x, mode, energy, forces) -> tuple:
    """Rounds of the walk.  Returns ``(x, mode, energy, forces, found)``; not found when
    the evaluations are spent or five rounds in a row brought no smaller force."""
    s = search.settings
    reach, best, stale = s.walk_reach_A, np.inf, 0
    while search.spent < s.max_evaluations and stale < 5:
        fit_s, begun = search.fit(), perf_counter()
        walk = walk_to_saddle(search.surface, x, mode, method=s.refine, reach_A=reach,
                              max_force_std_eV_A=s.max_force_std_eV_A, fmax=0.1 * s.fmax,
                              max_step_A=min(0.1, reach), rigid=search.rigid)
        found = search.evaluate(walk.x, "saddle", walk.reason, fit_s, perf_counter() - begun)
        left = search.rounds[-1]["fmax"]
        if search.surface.observations[search.surface.nearest(walk.x)[0]].capped:
            reach, stale = max(0.5 * reach, 0.1 * s.walk_reach_A), stale + 1
            continue                     # into a wall: again from where it began
        x, mode, (energy, forces, guessed) = walk.x, walk.mode, found
        if left <= s.fmax:
            return x, mode, energy, forces, True
        wrong = max_atom_norm(forces - guessed)
        if wrong > s.max_force_std_eV_A:
            reach = max(0.5 * reach, 0.1 * s.walk_reach_A)
        elif wrong < 0.3 * s.max_force_std_eV_A:
            reach = min(1.5 * reach, s.walk_reach_A)
        best, stale = (left, 0) if left < 0.9 * best else (best, stale + 1)
    return x, mode, energy, forces, False


@dataclass
class _Order:
    """The oracle's Hessian ``h`` at a point, its eigenvalues and modes (rows, Cartesian)
    outside rigid motion, and one displaced structure for each direction of ``basis``."""

    h: np.ndarray
    values: np.ndarray
    modes: np.ndarray
    basis: np.ndarray
    displaced: list

    def refused(self, energy: float, forces: np.ndarray, ends: float,
                settings: SurrogateSearchSettings) -> str:
        """Why the point is no saddle between ends of at most the energy ``ends``, or
        nothing if it is one."""
        negative = int((self.values < -settings.curvature_floor_eV_A2).sum())
        if negative != 1:
            return f"{negative} negative curvatures"
        away = max_atom_norm(self.modes.T @ ((self.modes @ forces) / self.values))
        if away > settings.max_newton_step_A:
            return f"flat: the stationary point is {away:.2g} A away"
        return "" if energy > ends else "not above both ends"


def _oracle_order(search: _Search, x) -> _Order:
    """By central differences, two calls for each direction that is not rigid motion."""
    delta, basis = search.settings.delta_A, search.oracle.projector.complement(x)
    before, columns, displaced = search.oracle.calls, [], []
    for v in basis.T:
        ahead, behind = (x + sign * delta * v for sign in (1.0, -1.0))
        energy, forces = search.oracle(ahead)
        columns.append(-(forces - search.oracle(behind)[1]) / (2.0 * delta))
        displaced.append((ahead, energy, forces))
    search.checked += search.oracle.calls - before
    h = np.array(columns) @ basis
    h = 0.5 * (h + h.T)
    values, vectors = np.linalg.eigh(h)
    return _Order(basis @ h @ basis.T, values, (basis @ vectors).T, basis, displaced)


def _learn_curvature(search: _Search, order: _Order, most: int = 12) -> None:
    """Enter displaced structures of a Hessian of the wrong order, those most along its
    negative modes, or its lowest, first."""
    count = max(int((order.values < 0.0).sum()), 1)
    weight = ((order.modes[:count] @ order.basis) ** 2).sum(axis=0)
    for k in np.argsort(-weight)[:most]:
        search.enter(*order.displaced[k])


def surrogate_saddle_search(objective: Callable, x_initial: ArrayLike, x_final: ArrayLike,
                            settings: SurrogateSearchSettings = SurrogateSearchSettings(),
                            *, band: NEBSettings = NEBSettings(),
                            images: Sequence[ArrayLike] | None = None,
                            ends: Sequence[tuple] | None = None,
                            coordinates: CoordinateMap | None = None,
                            prior: Objective | None = None,
                            regression: RegressionSettings = RegressionSettings(),
                            model: SurrogateModel | None = None,
                            rigid: str = "none") -> SurrogateSearchResult:
    """The saddle on the way from ``x_initial`` to ``x_final``, with few evaluations.

    Args:
        objective: the oracle, ``x -> (energy eV, forces eV/A)``.
        x_initial: flat coordinates of one end, A; as for a band both ends should be
            minima, their atoms in one order.
        x_final: of the other.
        settings: of the search.
        band: images, spring and climbing of the band; its ``fmax`` is not used.
        images: a first band with its ends, in place of the straight line.
        ends: ``((energy, forces), (energy, forces))`` when known; two calls if not.
        coordinates: the features of the surrogate; Cartesian by default.
        prior: a cheap objective whose difference to the oracle is learned.
        regression: what the surrogate assumes.
        model: any other surrogate with nothing observed yet, in place of the Gaussian
            process that ``coordinates``, ``prior`` and ``regression`` describe.
        rigid: rigid motion that costs nothing, ``"none"``, ``"translations"`` or
            ``"all"``; projected out of all forces, the prior's too.

    Returns:
        The result; not converged, with the ``reason`` in ``saddle``, when the
        evaluations ran out or no point of order one was found.
    """
    oracle = as_counted(objective, rigid)
    path = ([np.asarray(p, float).ravel().copy() for p in images] if images is not None
            else interpolate(x_initial, x_final, band.n_images))
    if len(path) < 3:
        raise ValueError("a band needs at least one movable image")
    if model is None:
        model = SurrogateSurface(coordinates, prior, regression)
    elif model.observations or coordinates is not None or prior is not None:
        raise ValueError("a model comes with its own coordinates and prior, and empty")
    surface = model
    surface.project_prior(oracle.projector)
    search = _Search(oracle, surface, settings, band)
    for x, known in zip((path[0], path[-1]), ends or (None, None)):
        search.enter(x, *(known if known is not None else oracle(x)))
    search.ends_eV = max(o.energy_eV for o in surface.observations)
    path, x, mode, energy, forces, found, order, reason = _until_verified(search, path)
    surface.fit(optimize=False)          # the last evaluations are not in it yet
    verified = order is not None and found and not reason
    converged = found and (verified or not settings.verify)
    mode = order.modes[0] if verified else mode / np.linalg.norm(mode)
    saddle = SaddleResult(
        method=f"surrogate_band+{settings.refine}", x=x, energy_eV=energy, forces=forces,
        curvature_eV_A2=float(order.values[0] if verified
                              else mode @ surface.hessian(x) @ mode),
        mode=mode, converged=converged, steps=len(search.rounds),
        force_calls=oracle.calls - search.start, reason="" if converged else reason,
        history=search.rounds, start_energy_eV=float(surface.observations[0].energy_eV))
    logger.info("surrogate search %s: %d evaluations and %d for the order%s",
                "converged" if converged else "stopped", search.spent, search.checked,
                f" ({saddle.reason})" if saddle.reason else "")
    return SurrogateSearchResult(
        saddle=saddle, verified=verified,
        curvatures_eV_A2=None if order is None else order.values,
        hessian_eV_A2=None if order is None else order.h, band=search.band,
        surface=surface, search_calls=search.spent, verification_calls=search.checked,
        prior_calls=surface.prior_calls, rounds=search.rounds,
        capped=search.capped)


def _until_verified(search: _Search, path: list) -> tuple:
    """Both stages in turn until the oracle finds a saddle, or a limit.
    Returns ``(path, x, mode, energy, forces, found, order, reason)``; ``order`` is that
    of ``x`` or ``None``."""
    s = search.settings
    order, checks, returns, from_band = None, 0, 0, True
    while True:
        found = False
        if from_band:
            path, x, mode, energy, forces, found = _band_stage(search, path)
        if not found and s.refine != "none":
            x, mode, energy, forces, found = _saddle_stage(search, x, mode, energy, forces)
        if not found:
            order, returns, from_band = None, returns + 1, True
            if search.spent >= s.max_evaluations:
                return path, x, mode, energy, forces, False, None, "evaluation limit"
            if returns > 3:
                return (path, x, mode, energy, forces, False, None,
                        "no saddle where the band led, four times")
            continue
        if not s.verify:
            return path, x, mode, energy, forces, True, None, ""
        order, checks = _oracle_order(search, x), checks + 1
        reason = order.refused(energy, forces, search.ends_eV, s)
        if not reason or checks >= s.max_verifications or search.spent >= s.max_evaluations:
            return path, x, mode, energy, forces, True, order, reason
        logger.info("surrogate search: %s where the force vanishes; going on", reason)
        _learn_curvature(search, order)
        negative = int((order.values < -s.curvature_floor_eV_A2).sum())
        from_band = negative < 2
        if not from_band:
            climbed = int(np.argmax(np.abs(order.modes[:negative] @ mode)))
            mode = order.modes[climbed]
            extra = order.modes[1 if climbed == 0 else 0]
            x = x + 0.1 * extra / max_atom_norm(extra)
            energy, forces, _ = search.evaluate(x, "saddle", "extra mode", search.fit(), 0.0)
