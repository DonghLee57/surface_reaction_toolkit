"""Which way to push next: ARTn searches as a sequential design of experiments.

An ARTn search from a minimum is an experiment. Its input is a push
direction, a unit vector over the atoms allowed to move first. Its output is
a saddle (its energy and its unstable mode) or a failure (the curvature never
turned negative). Two pushes close together usually end on the same saddle.
Random pushes therefore spend most of their trials re-finding the saddles
found already, and they find the low saddles no sooner than the high ones.
This module chooses the next push from what the earlier ones gave, the way a
sequential design (Bayesian optimization) chooses its next experiment:

* **Space-filling start.** The softest modes of the minimum, both signs, come
  first. They are the lowest-curvature eigenvectors of the Hessian over the
  pushed coordinates, and lead to the lowest saddles as long as the surface
  stays harmonic. Without them the first pushes are spread as far apart as
  possible.
* **Memory.** A direction within ``explained_cosine`` of an earlier push, or
  of the unstable mode of a saddle found already, is taken as explained: it
  would most likely end on the same saddle again. Candidates are drawn from
  the rest.
* **Acquisition.** A Gaussian process over directions models the saddle
  energy. Its kernel is ``exp(-(1 - cos)/length)`` on the sphere, fitted to
  the successful pushes. Each candidate is scored by its expected
  improvement on the lowest saddle found, times its estimated chance of
  converging at all (kernel-weighted over the failed pushes). The best
  candidate is the next push.

The aim is the lowest saddles out of a minimum in few searches: those are the
steps a lower route between two minima is made of. Pure: directions are
vectors in the coordinate space of an objective, and the caller runs the
searches and reports what they found.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import erf

__all__ = ["PushDesign", "PushTrial", "pushed_hessian", "soft_directions", "stiffness_quotient"]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float).ravel()
    n = np.linalg.norm(v)
    if n == 0.0:
        raise ValueError("a push direction cannot be zero")
    return v / n


def pushed_hessian(objective, x, coordinates, delta: float = 0.01) -> tuple[np.ndarray, int]:
    """The Hessian block over the flat ``coordinates`` at ``x``, symmetrized,
    by central differences of the forces; and its cost in force calls (two
    per coordinate)."""
    x = np.asarray(x, float).ravel()
    idx = np.asarray(coordinates, int)
    block = np.zeros((idx.size, idx.size))
    for j, i in enumerate(idx):
        step = np.zeros_like(x)
        step[i] = delta
        _, f_plus = objective(x + step)
        _, f_minus = objective(x - step)
        block[:, j] = -(np.asarray(f_plus)[idx] - np.asarray(f_minus)[idx]) / (2 * delta)
    return 0.5 * (block + block.T), 2 * idx.size


def stiffness_quotient(block, coordinates, direction) -> float:
    """How stiff a push is against the softest mode: the curvature along
    ``direction`` (restricted to ``coordinates``), ``d.H.d / d.d``, over the
    lowest eigenvalue of ``block``. 1 is the softest mode itself."""
    d = np.asarray(direction, float).ravel()[np.asarray(coordinates, int)]
    softest = max(float(np.linalg.eigvalsh(block)[0]), 1e-6)
    return float(d @ block @ d / (d @ d)) / softest


def soft_directions(objective, x, coordinates, count: int = 3,
                    stiffness_ratio: float = 3.0,
                    delta: float = 0.01) -> tuple[list, int]:
    """Up to ``count`` lowest-curvature directions at the minimum ``x`` over
    the flat ``coordinates``, both signs, softest first, as full-length unit
    vectors; and the force calls the partial Hessian cost (two per
    coordinate).

    A mode stiffer than ``stiffness_ratio`` times the softest is left out. A
    stiff direction rarely leads to a saddle within an ARTn push, and on the
    ring of ``examples/transitions/lower_route.py`` the radial and
    out-of-plane modes never did."""
    x = np.asarray(x, float).ravel()
    idx = np.asarray(coordinates, int)
    block, calls = pushed_hessian(objective, x, idx, delta)
    values, vectors = np.linalg.eigh(block)
    out = []
    order = np.argsort(values)
    softest = max(float(values[order[0]]), 1e-6)
    for k in order[:count]:
        if values[k] > stiffness_ratio * softest:
            break
        v = np.zeros_like(x)
        v[idx] = vectors[:, k]
        out += [v / np.linalg.norm(v), -v / np.linalg.norm(v)]
    return out, calls


@dataclass
class PushTrial:
    """One search: its push, and what it gave."""

    direction: np.ndarray
    converged: bool
    energy_eV: float | None = None
    #: the saddle's unstable mode, oriented along the push
    mode: np.ndarray | None = None
    #: the caller's name for the saddle (to tell new from re-found)
    saddle: int | None = None
    chosen_by: str = ""


@dataclass
class PushDesign:
    """Push directions for ARTn searches from one minimum, chosen in turn.

    ``coordinates`` are the flat indices a push may move (``x.size`` all of
    them when ``None``). ``dimension`` is the length of the full direction
    vector. ``prior`` holds directions to try first, the soft modes of
    :func:`soft_directions` for instance. ``candidates`` random directions
    are scored at each step.
    """

    dimension: int
    coordinates: np.ndarray | None = None
    prior: list = field(default_factory=list)
    seed: int = 0
    candidates: int = 512
    explained_cosine: float = 0.8
    length: float = 0.3
    trials: list = field(default_factory=list)

    def __post_init__(self):
        self.coordinates = (np.arange(self.dimension) if self.coordinates is None
                            else np.asarray(self.coordinates, int))
        self.prior = [_unit(v) for v in self.prior]
        self._rng = np.random.default_rng(self.seed)

    # -- what is known ---------------------------------------------------------
    def record(self, direction, *, converged: bool, energy_eV=None, mode=None,
               saddle=None, chosen_by: str = "") -> PushTrial:
        d = _unit(direction)
        m = None
        if mode is not None:
            m = np.zeros(self.dimension)
            m[self.coordinates] = np.asarray(mode, float).ravel()[self.coordinates]
            if np.linalg.norm(m) > 0.0:
                m = m / np.linalg.norm(m)
                if m @ d < 0.0:
                    m = -m
            else:
                m = None
        trial = PushTrial(d, bool(converged), None if energy_eV is None else float(energy_eV),
                          m, saddle, chosen_by)
        self.trials.append(trial)
        return trial

    def _explained(self) -> np.ndarray:
        rows = [t.direction for t in self.trials]
        rows += [t.mode for t in self.trials if t.mode is not None]
        return np.array(rows) if rows else np.zeros((0, self.dimension))

    @property
    def lowest_eV(self) -> float | None:
        found = [t.energy_eV for t in self.trials if t.converged and t.energy_eV is not None]
        return min(found) if found else None

    # -- the next push ---------------------------------------------------------
    def _random(self, n: int) -> np.ndarray:
        out = np.zeros((n, self.dimension))
        out[:, self.coordinates] = self._rng.normal(size=(n, self.coordinates.size))
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def _kernel(self, a, b) -> np.ndarray:
        return np.exp(-(1.0 - np.clip(a @ b.T, -1.0, 1.0)) / self.length)

    def _expected_improvement(self, candidates) -> np.ndarray | None:
        done = [t for t in self.trials if t.converged and t.energy_eV is not None]
        if len(done) < 2:
            return None
        X = np.array([t.direction for t in done])
        y = np.array([t.energy_eV for t in done])
        mean = y.mean()
        scale = max(y.std(), 1e-3) ** 2
        K = scale * self._kernel(X, X) + 1e-8 * scale * np.eye(len(y))
        Ks = scale * self._kernel(candidates, X)
        alpha = np.linalg.solve(K, y - mean)
        mu = mean + Ks @ alpha
        var = scale - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T))
        sigma = np.sqrt(np.clip(var, 1e-12, None))
        z = (y.min() - mu) / sigma
        cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
        pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        return (y.min() - mu) * cdf + sigma * pdf

    def _success(self, candidates) -> np.ndarray:
        if not self.trials:
            return np.ones(len(candidates))
        X = np.array([t.direction for t in self.trials])
        failed = np.array([not t.converged for t in self.trials], float)
        w = self._kernel(candidates, X)
        # one pseudo-trial of prior success keeps an untried region open
        return 1.0 - (w @ failed) / (w.sum(axis=1) + 1.0)

    def propose(self) -> tuple[np.ndarray, str]:
        """The next push, and how it was chosen: ``"soft mode"``, ``"spread"``
        or ``"expected improvement"``."""
        explained = self._explained()
        for v in self.prior:
            if not explained.size or (explained @ v).max() < self.explained_cosine:
                self.prior = [p for p in self.prior if p is not v]
                return v, "soft mode"
        self.prior = []
        candidates = self._random(self.candidates)
        if explained.size:
            nearest = (candidates @ explained.T).max(axis=1)
            fresh = nearest < self.explained_cosine
            if fresh.any():
                candidates, nearest = candidates[fresh], nearest[fresh]
            success = self._success(candidates)
            score = self._expected_improvement(candidates)
            if score is not None:
                score = score * success
                if np.isfinite(score).any() and score.max() > 0.0:
                    return candidates[int(np.argmax(score))], "expected improvement"
            # farthest from everything seen, where pushes have not failed
            return candidates[int(np.argmax((1.0 - nearest) * success))], "spread"
        return candidates[0], "spread"
