"""Curvature of the energy surface from forces alone.

Every method here needs the lowest-curvature direction at a point and none of
them can afford the Hessian for a large system, so the Hessian is only ever
applied to a vector:

    H v  ~  -(F(x + h v) - F(x)) / h

-- one force call per product (the dimer of Henkelman and Jonsson,
J. Chem. Phys. 111, 7010 (1999), is exactly this with ``h`` the dimer
separation).  On top of the product sit two ways of finding the lowest mode:
dimer rotation, a Rayleigh-Ritz step in the plane of the current mode and its
rotational force (Kastner and Sherwood, J. Chem. Phys. 128, 014106 (2008)), and
Lanczos (as in ARTn, Malek and Mousseau, Phys. Rev. E 62, 7723 (2000)), which
converges in fewer products when the lowest mode is not already close.  With an
approximate Hessian at hand :func:`davidson_lowest` takes fewer still: the
approximation turns each residual into the next direction (Davidson,
J. Comput. Phys. 17, 87 (1975)), and what is returned is of the forces, not of it.

The full finite-difference Hessian is here too, for what is small enough to
afford it: eigenvector following and the order check of a final saddle.

Curvatures are Cartesian, eV/A^2.  The **number** of negative ones is the same
in mass-weighted coordinates (a congruence transform keeps the inertia of a
symmetric matrix), so a saddle's order does not depend on the metric -- only
the size of its imaginary frequency does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import unit_vector

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import ArrayLike

__all__ = [
    "DEFAULT_SEPARATION_A",
    "LowestMode",
    "davidson_lowest",
    "finite_difference_hessian",
    "hessian_vector",
    "lanczos_lowest",
    "project_rigid_hessian",
    "rotate_dimer",
]

#: The finite-difference step along a mode, A.  The usual dimer separation:
#: small enough that the third derivative does not matter, large enough that
#: force noise of 1e-4 eV/A stays 1e-2 eV/A^2 in the curvature.
DEFAULT_SEPARATION_A = 0.01
#: the least difference of curvatures :func:`davidson_lowest` divides by, eV/A^2
LEAST_GAP_EV_A2 = 1.0


@dataclass
class LowestMode:
    """The direction of least curvature, and what finding it took.  ``residual_eV_A2``
    is the length of ``H v - c v``: a curvature of the Hessian is within it of ``c``."""

    curvature_eV_A2: float
    vector: np.ndarray
    force_calls: int
    converged: bool
    iterations: int
    residual_eV_A2: float = float("nan")


def hessian_vector(objective: Callable, x: np.ndarray, forces: np.ndarray,
                   v: np.ndarray, h: float = DEFAULT_SEPARATION_A,
                   central: bool = False) -> np.ndarray:
    """``H v`` by finite difference of the forces along the unit vector ``v``."""
    v = unit_vector(np.ravel(v), "a mode")
    if central:
        _, f_plus = objective(x + h * v)
        _, f_minus = objective(x - h * v)
        return -(f_plus - f_minus) / (2.0 * h)
    _, f_plus = objective(x + h * v)
    return -(f_plus - forces) / h


def _project(objective, v, x):
    projector = getattr(objective, "project", None)
    return projector(v, x) if projector else np.asarray(v, float)


def lanczos_lowest(objective: Callable, x: np.ndarray, forces: np.ndarray,
                   start: np.ndarray, *, h: float = DEFAULT_SEPARATION_A,
                   max_iterations: int = 20, tolerance: float = 1.0e-2,
                   min_iterations: int = 2,
                   residual_eV_A2: float | None = None) -> LowestMode:
    """The lowest eigenpair of the Hessian at ``x`` by Lanczos.

    Converged when the lowest Ritz value changes by less than ``tolerance`` of
    its size between iterations, after at least ``min_iterations`` -- from a
    random start the first Ritz values can sit still on a mode that is not the
    lowest, so a test for *any* negative curvature asks for more.  With
    ``residual_eV_A2`` it is converged when the residual is below that instead: a Ritz
    value that sits still beside a soft mode has one.  Full reorthogonalization: the subspace is a
    few tens of vectors, and without it a finite-difference Lanczos produces
    ghost copies of the lowest mode.  The returned vector has the sign of
    ``start``, so a search following it does not flip direction.
    """
    calls = 0
    q = unit_vector(np.ravel(_project(objective, start, x)), "a mode")
    basis = [q]
    alphas, betas = [], []
    previous = None
    value, ritz = np.inf, np.array([1.0])
    converged = False
    for iteration in range(1, int(max_iterations) + 1):
        w = hessian_vector(objective, x, forces, basis[-1], h)
        calls += 1
        w = _project(objective, w, x)
        alphas.append(float(basis[-1] @ w))
        for b in basis:                         # full reorthogonalization
            w = w - (b @ w) * b
        t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        evals, evecs = np.linalg.eigh(t)
        value, ritz = float(evals[0]), evecs[:, 0]
        beta = float(np.linalg.norm(w))
        residual = beta * abs(float(ritz[-1]))
        if residual_eV_A2 is not None:
            if iteration >= min_iterations and residual <= residual_eV_A2:
                converged = True
                break
        elif (previous is not None and iteration >= min_iterations
                and abs(value - previous) <= tolerance * max(abs(value), 1.0e-3)):
            converged = True
            break
        previous = value
        if beta < 1.0e-10:
            converged = True
            break
        betas.append(beta)
        basis.append(w / beta)
    vector = np.asarray(basis[:len(ritz)]).T @ ritz
    vector = unit_vector(vector)
    if vector @ q < 0.0:
        vector = -vector
    return LowestMode(curvature_eV_A2=value, vector=vector, force_calls=calls,
                      converged=converged, iterations=iteration, residual_eV_A2=residual)


def davidson_lowest(objective: Callable, x: np.ndarray, forces: np.ndarray,
                    start: np.ndarray, hessian: np.ndarray, *,
                    against: Iterable[np.ndarray] = (), h: float = DEFAULT_SEPARATION_A,
                    max_iterations: int = 15, min_iterations: int = 1,
                    tolerance: float = 0.1,
                    residual_floor_eV_A2: float = 0.05,
                    seen: list | None = None) -> LowestMode:
    """The lowest eigenpair of the Hessian at ``x``, helped by an approximate one.

    One force call an iteration, whatever the number of coordinates.  ``hessian`` only
    chooses the directions; the curvature is that of the force products.  ``against``:
    unit vectors kept out, for the lowest mode beside those known.  Converged when the
    residual is below ``tolerance`` of the curvature or below ``residual_floor_eV_A2``,
    after ``min_iterations``: any eigenvector has no residual, not the lowest alone, and
    a start without the lowest in it settles on another.
    Each displaced structure is appended to ``seen`` as ``(x, energy, forces)``.
    """
    against = [np.asarray(a, float).ravel() for a in against]

    def kept(v):
        v = _project(objective, v, x)
        for a in against:
            v = v - (a @ v) * a
        return v

    values, vectors = np.linalg.eigh(np.asarray(hessian, float))
    v = q = unit_vector(kept(np.ravel(start)), "a mode")
    basis, products = [], []
    curvature, vector, left, converged = np.inf, q, np.inf, False
    for iteration in range(1, max(int(max_iterations), 1) + 1):
        energy, displaced = objective(x + h * v)
        if seen is not None:
            seen.append((x + h * v, energy, displaced))
        basis.append(v)
        products.append(kept(-(displaced - forces) / h))
        b, p = np.array(basis), np.array(products)
        small = b @ p.T
        ritz, y = np.linalg.eigh(0.5 * (small + small.T))
        curvature, vector = float(ritz[0]), unit_vector(y[:, 0] @ b)
        residual = y[:, 0] @ p - curvature * vector
        left = float(np.linalg.norm(residual))
        if iteration >= min_iterations and left <= max(tolerance * abs(curvature),
                                                       residual_floor_eV_A2):
            converged = True
            break
        gap = values - curvature
        gap = np.where(np.abs(gap) < LEAST_GAP_EV_A2, LEAST_GAP_EV_A2, gap)
        v = kept(vectors @ ((vectors.T @ residual) / gap))
        before = float(np.linalg.norm(v))
        for _again in range(2):
            v = v - b.T @ (b @ v)
        if np.linalg.norm(v) <= 1.0e-4 * before:        # nothing new to ask
            converged = True
            break
        v = unit_vector(v)
    if vector @ q < 0.0:
        vector = -vector
    return LowestMode(curvature_eV_A2=curvature, vector=vector, force_calls=len(basis),
                      converged=converged, iterations=len(basis), residual_eV_A2=left)


def rotate_dimer(objective: Callable, x: np.ndarray, forces: np.ndarray,
                 mode: np.ndarray, *, h: float = DEFAULT_SEPARATION_A,
                 max_rotations: int = 10,
                 angle_tolerance: float = np.radians(2.0)) -> LowestMode:
    """Rotate a dimer at ``x`` toward the lowest-curvature direction.

    Each rotation costs one force call: ``H n`` is carried forward by
    linearity, so only the trial direction needs a new product.  Stops when the
    optimal rotation angle falls below ``angle_tolerance``.
    """
    n = unit_vector(np.ravel(_project(objective, mode, x)), "a mode")
    hn = _project(objective, hessian_vector(objective, x, forces, n, h), x)
    calls = 1
    converged = False
    rotations = 0
    for rotations in range(1, int(max_rotations) + 1):
        c = float(n @ hn)
        gradient = hn - c * n                    # half the gradient of n.Hn on the sphere
        size = float(np.linalg.norm(gradient))
        if size < 1.0e-12:
            converged = True
            break
        theta = -gradient / size
        h_theta = _project(objective, hessian_vector(objective, x, forces, theta, h), x)
        calls += 1
        off = 0.5 * (float(n @ h_theta) + float(theta @ hn))
        block = np.array([[c, off], [off, float(theta @ h_theta)]])
        _, vectors = np.linalg.eigh(block)
        a, b = vectors[:, 0]
        if a < 0.0:
            a, b = -a, -b
        angle = float(np.arctan2(b, a))
        new = a * n + b * theta
        scale = float(np.linalg.norm(new))
        n, hn = new / scale, (a * hn + b * h_theta) / scale
        if abs(angle) < angle_tolerance:
            converged = True
            break
    return LowestMode(curvature_eV_A2=float(n @ hn), vector=n, force_calls=calls,
                      converged=converged, iterations=rotations)


def finite_difference_hessian(objective: Callable, x: np.ndarray,
                              delta: float = DEFAULT_SEPARATION_A,
                              coordinates: Iterable[int] | None = None) -> tuple[np.ndarray, int]:
    """The symmetrized central-difference Hessian, eV/A^2, and its cost in
    force calls, two per coordinate.  ``coordinates`` (flat indices) asks for
    the block over them only, the others held."""
    x = np.asarray(x, float).ravel()
    chosen = (np.arange(x.size) if coordinates is None
              else np.asarray(coordinates, int).ravel())
    hessian = np.zeros((chosen.size, chosen.size))
    for column, i in enumerate(chosen):
        step = np.zeros(x.size)
        step[i] = delta
        _, f_plus = objective(x + step)
        _, f_minus = objective(x - step)
        change = np.ravel(f_plus) - np.ravel(f_minus)
        hessian[:, column] = -change[chosen] / (2.0 * delta)
    return 0.5 * (hessian + hessian.T), 2 * chosen.size


def project_rigid_hessian(hessian: np.ndarray, positions: ArrayLike, masses: np.ndarray,
                          kind: str) -> np.ndarray:
    """The Cartesian Hessian with rigid translations/rotations projected out.

    The projection is done in mass-weighted coordinates about the center of
    mass (the Eckart conditions), which is the only frame where a rigid motion
    is exactly an eigenvector with eigenvalue zero.  Without it, a molecule
    whose residual force is not exactly zero shows its rotations as modes of a
    few meV with either sign -- imaginary half the time -- because the Hessian
    of a rotationally invariant energy is rotation-invariant only where the
    gradient vanishes.
    """
    from .objective import rigid_basis
    h = np.asarray(hessian, float)
    m = np.repeat(np.asarray(masses, float).ravel(), 3)
    x = np.asarray(positions, float).reshape(-1, 3)
    if kind == "none" or not h.size:
        return h.copy()
    root = np.sqrt(m)
    com = (x * np.asarray(masses, float).ravel()[:, None]).sum(axis=0) /         float(np.sum(masses))
    rows = []
    for row in rigid_basis((x - com).ravel(), kind):
        rows.append(row * root)              # a rigid motion, mass-weighted
    q, _ = np.linalg.qr(np.asarray(rows).T)
    projector = np.eye(h.shape[0]) - q @ q.T
    d = h / np.outer(root, root)
    d = projector @ d @ projector
    return 0.5 * (d + d.T) * np.outer(root, root)
