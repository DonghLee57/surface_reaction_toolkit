"""The objective every search here calls, and what it is allowed to move.

An objective is ``x -> (energy, forces)`` over a flat vector of ``3 n`` Cartesian
coordinates in A, energy in eV and forces in eV/A.  Which atoms those ``n`` are
is the caller's decision; frozen atoms simply are not in ``x``.

**Rigid-body motion is projected, not ignored.**  An isolated molecule can
translate and rotate for free, and a periodic cell can translate.  Those
directions have zero curvature, so a finite-difference curvature along them is
pure noise whose sign is arbitrary -- and a minimum-mode search that lands on
one reports a "saddle" that is a rotation.  :class:`RigidProjector` removes them
from forces and from every trial mode, so no algorithm here can follow one.
Removing rotations is only exact for a structure nothing else holds in place:
in a periodic cell, or with a frozen substrate, they are real (if soft) modes,
and the caller decides which projection applies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..numerics import on_one_line

__all__ = [
    "RIGID_KINDS",
    "CountedObjective",
    "Objective",
    "RigidProjector",
    "max_atom_norm",
    "rigid_basis",
]

#: ``x -> (energy eV, forces eV/A)``, both over the same flat ``3 n`` vector.
Objective = Callable[[np.ndarray], tuple[float, np.ndarray]]

#: What may move rigidly: nothing, translations only, or translations and
#: rotations.
RIGID_KINDS = ("none", "translations", "all")


def max_atom_norm(vector: np.ndarray) -> float:
    """The largest per-atom length of a flat ``3 n`` vector.

    The convergence criterion of every search here: ``fmax`` is the largest
    force on any one atom, which is what ASE and most simulation codes report, not the norm
    of the whole vector (that grows with the system size).
    """
    v = np.asarray(vector, float).reshape(-1, 3)
    return float(np.linalg.norm(v, axis=1).max()) if v.size else 0.0


def rigid_basis(x: np.ndarray, kind: str) -> np.ndarray:
    """Orthonormal rows spanning the rigid motions of the configuration ``x``.

    ``(k, 3 n)`` with ``k`` = 0, 3, or 6 (5 for a linear arrangement, whose
    rotation about its own axis moves nothing: see
    :func:`~srxnkit.numerics.on_one_line`).  Rotations are taken about the
    geometric center; with the translations included, any center spans the
    same space.
    """
    if kind not in RIGID_KINDS:
        raise ValueError(f"rigid must be one of {list(RIGID_KINDS)}, got {kind!r}")
    positions = np.asarray(x, float).reshape(-1, 3)
    n = positions.shape[0]
    if kind == "none" or n == 0:
        return np.zeros((0, 3 * n))
    vectors = []
    for axis in range(3):
        t = np.zeros((n, 3))
        t[:, axis] = 1.0
        vectors.append(t.ravel())
    if kind == "all":
        centered = positions - positions.mean(axis=0)
        for axis in range(3):
            omega = np.zeros(3)
            omega[axis] = 1.0
            vectors.append(np.cross(omega, centered).ravel())
    matrix = np.asarray(vectors)
    _u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    keep = s > 1.0e-8 * max(float(s.max()), 1.0)
    if kind == "all" and on_one_line(positions):
        # a turn about the line itself: what it moves is a bend, not a rotation
        keep[5:] = False
    return vt[keep]


@dataclass
class RigidProjector:
    """Removes rigid-body components from forces and trial directions."""

    kind: str = "none"

    def __post_init__(self) -> None:
        if self.kind not in RIGID_KINDS:
            raise ValueError(f"rigid must be one of {list(RIGID_KINDS)}, "
                             f"got {self.kind!r}")

    def basis(self, x: np.ndarray) -> np.ndarray:
        """Orthonormal directions at ``x`` in which everything moves as a whole."""
        return rigid_basis(x, self.kind)

    def project(self, vector: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``vector`` with its component along every rigid motion at ``x`` removed."""
        v = np.asarray(vector, float).ravel()
        if self.kind == "none":
            return v.copy()
        b = self.basis(x)
        return v - b.T @ (b @ v)

    def complement(self, x: np.ndarray) -> np.ndarray:
        """Orthonormal columns spanning everything that is not rigid motion."""
        n = np.asarray(x).size
        b = self.basis(x)
        if not b.shape[0]:
            return np.eye(n)
        # the null space of the rigid rows
        _, _s, vt = np.linalg.svd(b, full_matrices=True)
        return vt[b.shape[0]:].T


class CountedObjective:
    """An objective that counts its calls and applies a rigid projection.

    Every search returns how many force evaluations it spent, because that --
    not the iteration count -- is what a saddle search costs, and comparing two
    methods by iterations compares nothing.
    """

    def __init__(self, function: Objective, projector: RigidProjector | None = None):
        self.function = function
        self.projector = projector or RigidProjector("none")
        self.calls = 0

    def __call__(self, x) -> tuple[float, np.ndarray]:
        x = np.asarray(x, float).ravel()
        if not x.size or not np.isfinite(x).all():
            raise ValueError("no coordinates to move" if not x.size else
                             "the coordinates are not finite")
        energy, forces = self.function(x)
        self.calls += 1
        forces = np.asarray(forces, float).ravel()
        if forces.shape != x.shape:
            raise ValueError(f"objective returned {forces.size} force components "
                             f"for {x.size} coordinates")
        return float(energy), self.projector.project(forces, x)

    def project(self, vector: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``vector`` without what moves everything as a whole."""
        return self.projector.project(vector, x)


def as_counted(objective: Callable, rigid: str = "none") -> CountedObjective:
    """``objective`` wrapped for counting, unless it already is."""
    if isinstance(objective, CountedObjective):
        return objective
    return CountedObjective(objective, RigidProjector(rigid))
