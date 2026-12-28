"""The coordinates in which a surrogate measures how alike two structures are.

Physics:
    A Gaussian process on features ``q(x)`` is one on the Cartesian ``x`` with the
    covariance ``k(q(x), q(x'))``.  With ``J = dq/dx`` the chain rule gives::

        gradient   J^T dE/dq
        Hessian    J^T (d2E/dq2) J + sum_k (dE/dq_k) d2q_k/dx2

    The second term of the Hessian is not small away from a stationary point of the
    *features'* energy, and without it the number of negative curvatures is wrong.

    :class:`CartesianCoordinates` are the coordinates of the atoms that move.
    :class:`InverseDistances` are ``f(r) / r`` of pairs of atoms, unchanged by any
    rigid motion, and by a mirror: two enantiomers are one point.  With atoms held, the
    pairs of a moving and a held atom are features too, so the motion of the moving
    atoms relative to the held ones is seen.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_settings, neighbors_within, spanning_cell

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["CartesianCoordinates", "CoordinateMap", "InverseDistances", "smooth_cutoff"]


class CoordinateMap(ABC):
    """Features ``q(x)`` of flat Cartesian coordinates ``x`` (A), twice differentiable.

    ``rigid_invariant`` says that no motion of all atoms as a whole changes them, so a
    force made from them has no part along one.
    """

    rigid_invariant = False

    @abstractmethod
    def features(self, x: np.ndarray) -> np.ndarray:
        """``(I, Q)`` features of ``(I, D)`` coordinates."""

    @abstractmethod
    def pullback(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``J^T w``, ``(I, D)``, of ``(I, D)`` coordinates and ``(I, Q)`` weights."""

    @abstractmethod
    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """``dq/dx``, ``(Q, D)``, at one point."""

    @abstractmethod
    def weighted_curvature(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``sum_k w_k d2q_k/dx2``, ``(D, D)``, at one point."""

    def features_per_angstrom(self, x: np.ndarray) -> float:
        """How far the features go, root mean square over the coordinates, for 1 A."""
        j = self.jacobian(x)
        return float(np.sqrt((j**2).sum() / max(j.shape[1], 1)))


class CartesianCoordinates(CoordinateMap):
    """The coordinates themselves, A."""

    def features(self, x: np.ndarray) -> np.ndarray:
        """``x``."""
        return np.atleast_2d(np.asarray(x, float))

    def pullback(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The weights."""
        return np.atleast_2d(weights)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """The unit matrix."""
        return np.eye(np.size(x))

    def weighted_curvature(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Zero."""
        return np.zeros((np.size(x), np.size(x)))


def smooth_cutoff(r: np.ndarray, start: float, stop: float) -> tuple[np.ndarray, ...]:
    """A step from 1 at ``start`` to 0 at ``stop`` (A), with its first two derivatives.

    ``1 - 10 t^3 + 15 t^4 - 6 t^5``: value, slope and curvature are continuous."""
    width = stop - start
    t = np.clip((r - start) / width, 0.0, 1.0)
    return (1.0 - t**3 * (10.0 - 15.0 * t + 6.0 * t**2),
            -30.0 * t**2 * (1.0 - t) ** 2 / width,
            -60.0 * t * (1.0 - t) * (1.0 - 2.0 * t) / width**2)


class InverseDistances(CoordinateMap):
    """``f(r) / r`` of pairs of atoms, ``1/A``.

    Algorithm:
        The pairs are a fixed list: every pair of moving atoms and every pair of a
        moving and a held atom that comes within ``cutoff_A + skin_A`` of each other
        in any structure of ``references``.  In a cell each periodic image is a pair of
        its own, so no nearest image changes over and no feature has a kink.  ``f`` is
        :func:`smooth_cutoff` over the last ``taper`` of the cutoff, so a pair fades
        out; a pair that was never near in ``references`` is no feature.  Without a
        cutoff (no cell) all pairs count and ``f = 1``.

    Args:
        references: ``(I, n, 3)`` positions of all atoms, A, along the path expected.
        active: indices of the atoms that move, in the order of ``x``; all by default.
        cell: ``(3, 3)`` cell, A, with ``pbc``.
        cutoff_A: where a pair stops to count.  Required with periodic directions.
        taper: the part of the cutoff over which it fades out.
        skin_A: how much farther pairs are listed, for structures off the path.
    """

    def __init__(self, references: ArrayLike, active: Sequence[int] | None = None, *,
                 cell: ArrayLike | None = None,
                 pbc: Sequence[bool] = (False, False, False),
                 cutoff_A: float | None = None, taper: float = 0.4,
                 skin_A: float = 1.0):
        frames = np.asarray(references, float)
        frames = frames[None] if frames.ndim == 2 else frames
        n = frames.shape[1]
        self.active = np.arange(n) if active is None else np.asarray(active, int)
        pbc = np.broadcast_to(np.asarray(pbc, bool), 3)
        periodic = cell is not None and bool(pbc.any())
        lattice = (spanning_cell(np.asarray(cell, float), pbc) if periodic
                   else np.eye(3))
        if cutoff_A is None:
            if periodic:
                raise ValueError("inverse distances in a cell need a cutoff: the images "
                                 "of a pair do not end")
        else:
            check_settings(positive=dict(cutoff_A=cutoff_A, taper=taper),
                           not_negative=dict(skin_A=skin_A))
        self.cutoff_A, self.taper = cutoff_A, min(float(taper), 1.0)
        self.held = frames[0].copy()
        pairs = self._listed(frames, None if cutoff_A is None else cutoff_A + skin_A,
                             lattice, pbc if periodic else np.zeros(3, bool))
        if not pairs:
            raise ValueError("no pair of atoms is within the cutoff: nothing to measure")
        self.i, self.j = (np.array([p[k] for p in pairs], int) for k in (0, 1))
        self.shift = np.array([p[2:] for p in pairs], float) @ lattice
        place = np.full(n, -1)
        place[self.active] = np.arange(self.active.size)
        self.pi, self.pj = place[self.i], place[self.j]
        self.rigid_invariant = self.active.size == n and not periodic

    def _listed(self, frames, reach, lattice, pbc):
        moving = np.zeros(frames.shape[1], bool)
        moving[self.active] = True
        if reach is None:
            n = frames.shape[1]
            return [(i, j, 0, 0, 0) for i in range(n) for j in range(i + 1, n)
                    if moving[i] or moving[j]]
        found, inverse = set(), np.linalg.inv(lattice)
        for x in frames:
            i, j, shift = neighbors_within(x, reach, cell=lattice, pbc=pbc,
                                           of=self.active)
            images = np.round(shift @ inverse).astype(int)
            for a, b, s in zip(i.tolist(), j.tolist(), images.tolist()):
                if a != b:                     # an atom and its own image: a constant
                    found.add((a, b, *s) if a < b else (b, a, *(-k for k in s)))
        return sorted(found)

    def _vectors(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        full = np.broadcast_to(self.held, (len(x), *self.held.shape)).copy()
        full[:, self.active] = x.reshape(len(x), -1, 3)
        v = full[:, self.j] - full[:, self.i] + self.shift
        return v, np.sqrt((v**2).sum(axis=2))

    def _radial(self, r):
        """``f/r`` and its first two derivatives by ``r``."""
        q, q1, q2 = 1.0 / r, -1.0 / r**2, 2.0 / r**3
        if self.cutoff_A is None:
            return q, q1, q2
        f, f1, f2 = smooth_cutoff(r, (1.0 - self.taper) * self.cutoff_A, self.cutoff_A)
        return f * q, f1 * q + f * q1, f2 * q + 2.0 * f1 * q1 + f * q2

    def features(self, x: np.ndarray) -> np.ndarray:
        """``f(r) / r`` of every pair, ``(I, Q)``."""
        return self._radial(self._vectors(x)[1])[0]

    def pullback(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``J^T w``, ``(I, D)``."""
        v, r = self._vectors(x)
        along = (np.atleast_2d(weights) * self._radial(r)[1] / r)[..., None] * v
        out = np.zeros((len(v), self.active.size, 3))
        for place, sign in ((self.pi, -1.0), (self.pj, 1.0)):
            here = place >= 0
            np.add.at(out, (slice(None), place[here]), sign * along[:, here])
        return out.reshape(len(v), -1)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """``dq/dx``, ``(Q, D)``."""
        v, r = self._vectors(x)
        row = (self._radial(r)[1] / r)[0][:, None] * v[0]
        out = np.zeros((self.i.size, self.active.size, 3))
        for place, sign in ((self.pi, -1.0), (self.pj, 1.0)):
            here = np.flatnonzero(place >= 0)
            out[here, place[here]] += sign * row[here]
        return out.reshape(self.i.size, -1)

    def weighted_curvature(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``sum_k w_k d2q_k/dx2``, ``(D, D)``: for each pair ``q'' e e^T
        + (q'/r) (1 - e e^T)`` on both atoms, and its negative between them."""
        v, r = self._vectors(x)
        _, q1, q2 = (part[0] for part in self._radial(r))
        e, r = v[0] / r[0][:, None], r[0]
        w = np.asarray(weights, float).ravel()
        ee = np.einsum("pi,pj->pij", e, e)
        block = (w * q2)[:, None, None] * ee + (w * q1 / r)[:, None, None] * (np.eye(3) - ee)
        n = self.active.size
        out = np.zeros((n, n, 3, 3))
        for a, b, sign in ((self.pi, self.pi, 1.0), (self.pj, self.pj, 1.0),
                           (self.pi, self.pj, -1.0), (self.pj, self.pi, -1.0)):
            here = (a >= 0) & (b >= 0)
            np.add.at(out, (a[here], b[here]), sign * block[here])
        return out.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
