"""Numerical primitives shared across layers, with no physical meaning.

A dependency leaf: this module imports NumPy and :mod:`.accel` alone.  It holds only what more than one domain needs and what no domain owns -- a
library-version compatibility binding, the shortest periodic image of a
displacement, rotations -- not a physical estimator.  A function that knows
about work, modes or phases belongs in that domain instead.

Rotations are here, as plain functions of arrays, because placing a molecule
along a bond, fitting an ideal arrangement of bonds, aligning two
configurations and generating a molecular point group each need one, and
each used to carry its own: a correction to one (the antiparallel case of
:func:`rotation_onto`, the reflection Kabsch must not return) is a
correction to all.  They are in this leaf rather than in ``surfaces``
because ``symmetry``, which ``surfaces`` depends on, needs them too.
Every rotation returned is proper (determinant +1): a molecule turned by one
is the same molecule, never its mirror image.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .accel import compiled, threads

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import ArrayLike

#: NumPy renamed ``trapz`` to ``trapezoid`` in 2.0 and removed the old name, so
#: neither spelling works on both.  Bind once here rather than branching at
#: every call site: a version guard buried in a hot function is a version guard
#: nobody reads.  ``numpy>=1.24`` in ``pyproject.toml`` is honest with this in
#: place.  Every sampled-curve integral in the library goes through this name.
trapezoid = getattr(np, "trapezoid", None) or np.trapz

__all__ = [
    "compiled_lattice",
    "kabsch_align",
    "kabsch_rotation",
    "minimum_image",
    "on_one_line",
    "ordered_pairs",
    "reduced_lattice",
    "rotation_about",
    "rotation_onto",
    "trapezoid",
    "unit_vector",
]


def ordered_pairs(pairs: Iterable[tuple]) -> set:
    """``pairs`` of numbers, such as bonds, as a set of pairs of integers, the lower first."""
    return {(min(int(i), int(j)), max(int(i), int(j))) for i, j in pairs}


def reduced_lattice(cell: ArrayLike, pbc: Sequence[bool]) -> np.ndarray:
    """``cell`` with its periodic rows replaced by the shortest vectors that
    span the same lattice (Minkowski-reduced), the others as they are.  A cell
    that is reduced already comes back unchanged."""
    c = np.array(cell, float)
    if not np.isfinite(c).all():
        raise ValueError("the cell is not finite")
    axes = np.flatnonzero(np.asarray(pbc, bool))
    if len(axes) < 2:
        return c
    return np.array(_reduced(c.tobytes(), c.shape, tuple(axes.tolist()))).reshape(c.shape)


@lru_cache(maxsize=256)
def _reduced(raw: bytes, shape: tuple, axes: tuple) -> tuple:
    c = np.frombuffer(raw).reshape(shape).copy()
    turned = True
    while turned:
        turned = False
        for k in axes:                 # take the others off each while it helps
            others = [i for i in axes if i != k]
            fit = np.round(np.linalg.lstsq(c[others].T, c[k], rcond=None)[0])
            best, length = c[k].copy(), np.linalg.norm(c[k])
            for step in np.ndindex(*(3,) * len(others)):
                v = c[k] - (fit + np.array(step) - 1.0) @ c[others]
                if np.linalg.norm(v) < length * (1.0 - 1e-9):
                    best, length, turned = v, np.linalg.norm(v), True
            c[k] = best
    return tuple(c.ravel().tolist())


def minimum_image(d: ArrayLike, cell: ArrayLike, pbc: Sequence[bool]) -> np.ndarray:
    """The shortest image of each displacement ``d`` (..., k) in the lattice
    whose rows are ``cell`` (k, k), along the axes where ``pbc`` is true --
    k = 3 for a crystal or slab, k = 2 for in-plane vectors of a surface.

    Rounding the fractional coordinates gives the shortest image only in an
    orthogonal cell.  In a skewed one -- the 60-degree cell of a hexagonal
    surface -- ``0.4 a1 + 0.4 a2`` rounds to itself, of length ``0.69 a``,
    while its image ``-0.6 a1 + 0.4 a2`` is ``0.53 a``; a bond of a 2x2
    (111) cell is missed that way.  So after rounding, the images one lattice
    vector away along each periodic axis are compared and the shortest kept.
    That is exact for the shortest vectors that span the lattice, and those are
    taken in place of ``cell`` when it is made of longer ones
    (:func:`reduced_lattice`).
    """
    d = np.asarray(d, float)
    pbc = np.asarray(pbc, bool)
    if not pbc.any():
        return d.copy()
    if not np.isfinite(d).all():
        raise ValueError("a displacement is not finite")
    c = np.asarray(cell, float)
    lattice = _lattice(c.tobytes(), c.shape, tuple(pbc.tolist()))
    fast = compiled()
    if fast is not None and c.shape == (3, 3) and d.size:
        return fast.minimum_image(d.reshape(-1, 3), compiled_lattice(cell, pbc),
                                  threads()).reshape(d.shape)
    c, inverse, steps, sure = lattice
    f = _times(d, inverse)
    f[..., pbc] -= np.round(f[..., pbc])
    best = _times(f, c)
    if not len(steps):
        return best
    shape, best = best.shape, best.reshape(-1, best.shape[-1])
    unsure = np.flatnonzero(np.linalg.norm(best, axis=1) >= sure)
    if len(unsure):
        best[unsure] = _nearest_image(f.reshape(best.shape)[unsure], c, steps)
    return best.reshape(shape)


@lru_cache(maxsize=256)
def _lattice(raw: bytes, shape: tuple, pbc: tuple) -> tuple:
    """``(cell, inverse, steps, sure)``: the cell of shortest vectors, the
    lattice steps to compare after rounding, none where that is exact, and
    the length under which a vector has no shorter image."""
    along = np.array(pbc)
    c = reduced_lattice(np.frombuffer(raw).reshape(shape), along)
    try:
        inverse = np.linalg.inv(c)
    except np.linalg.LinAlgError:
        raise ValueError("the vectors of the cell do not span a lattice") from None
    gram = c @ c.T
    if np.abs(gram - np.diag(np.diag(gram))).max() <= 1.0e-12 * gram.max():
        steps, sure = np.zeros((0, len(c))), np.inf    # orthogonal: rounding is exact
    else:
        steps = np.array([v for v in np.ndindex(*(3 if p else 1 for p in pbc))], float)
        steps[:, along] -= 1.0
        steps = steps[np.any(steps != 0.0, axis=1)]
        # nearer than half the shortest lattice vector, there is no shorter image
        sure = float(np.linalg.norm(steps @ c, axis=1).min() / 2)
    for part in (c, inverse, steps):
        part.flags.writeable = False
    return c, inverse, steps, sure


def compiled_lattice(cell: ArrayLike, pbc: Sequence[bool]) -> object:
    """The lattice as :func:`~.accel.compiled` loops take it."""
    c = np.asarray(cell, float)
    return _compiled_lattice(c.tobytes(), c.shape, tuple(np.asarray(pbc, bool).tolist()))


@lru_cache(maxsize=256)
def _compiled_lattice(raw: bytes, shape: tuple, pbc: tuple):
    c, inverse, steps, sure = _lattice(raw, shape, pbc)
    return compiled().Lattice(c, inverse, np.array(pbc), steps, sure)


def _times(f, m) -> np.ndarray:
    """``f @ m`` added up row by row of ``m``: a library's product rounds as its
    processor and the length of ``f`` have it, and of two images as short as
    each other one or the other would be taken."""
    if f.size > 1500:              # by column: the same sums, long loops
        out = np.empty(f.shape)
        for c in range(len(m)):
            total = f[..., 0] * m[0, c]
            for k in range(1, len(m)):
                total += f[..., k] * m[k, c]
            out[..., c] = total
        return out
    out = f[..., :1] * m[0]
    for k in range(1, len(m)):
        out += f[..., k:k + 1] * m[k]
    return out


def _nearest_image(f, c, steps):
    """The shortest of ``(f + step) @ c`` over ``steps`` and none, for each row."""
    best = _times(f, c)
    if len(f) * len(steps) < 1000:             # few: all at once is quicker
        every = np.concatenate([best[None], _times(f[None] + steps[:, None], c)])
        which = np.linalg.norm(every, axis=-1).argmin(axis=0)
        return every[which, np.arange(len(f))]
    best_n = np.linalg.norm(best, axis=-1)
    for s in steps:
        trial = _times(f + s, c)
        n = np.linalg.norm(trial, axis=-1)
        better = n < best_n
        best[better] = trial[better]
        best_n = np.where(better, n, best_n)
    return best


def unit_vector(v: ArrayLike, what: str = "a direction") -> np.ndarray:
    """``v``, of any shape, over its length; one too short to have a
    direction is refused by the name ``what``."""
    v = np.asarray(v, float)
    length = float(np.linalg.norm(v))
    if not 1.0e-12 <= length < np.inf:
        raise ValueError(f"{what} " + ("of zero length" if length < 1.0
                                       else "that is not finite"))
    return v / length


def _cross_matrix(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


#: atoms within this of one line are a linear molecule, A: looser than any
#: relaxation leaves one, and tighter than a bent molecule comes to
LINEAR_TOLERANCE_A = 0.02


def on_one_line(positions: ArrayLike, tolerance_A: float = LINEAR_TOLERANCE_A) -> bool:
    """Whether every point is within ``tolerance_A`` of one line, the best
    fit through their center.  A linear molecule is never exactly so after a
    relaxation, and its bends are two for each, not one and a rotation."""
    x = np.asarray(positions, float).reshape(-1, 3)
    if len(x) < 3:
        return True
    if not np.isfinite(x).all():
        raise ValueError("the positions are not finite")
    x = x - x.mean(axis=0)
    along = np.linalg.svd(x, full_matrices=False)[2][0]
    off = x - np.outer(x @ along, along)
    return bool(np.linalg.norm(off, axis=1).max() <= tolerance_A)


def rotation_about(axis: ArrayLike, angle: ArrayLike) -> np.ndarray:
    """The rotation by ``angle`` (radians) about ``axis`` (Rodrigues); for an
    array of angles, one rotation each, ``(..., 3, 3)``."""
    k = _cross_matrix(unit_vector(axis, "a rotation axis"))
    angle = np.asarray(angle, float)[..., None, None]
    if not np.isfinite(angle).all():
        raise ValueError("a rotation angle is not finite")
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def rotation_onto(vector: ArrayLike, target: ArrayLike) -> np.ndarray:
    """The smallest rotation taking the direction of ``vector`` onto that of
    ``target``.  When they are opposite it is a half turn about an axis
    perpendicular to both -- a rotation, not the inversion ``-1``, which would
    turn a chiral or unsymmetric molecule into its mirror image."""
    a, b = unit_vector(vector), unit_vector(target)
    v = np.cross(a, b)
    c, s = float(a @ b), float(np.linalg.norm(v))
    if s < (1e-12 if c > 0 else 1e-8):
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = _cross_matrix(v)
    # the same number twice: near a half turn 1 + c is all round-off, or zero
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c) if c > 0 else (1.0 - c) / s**2)


def kabsch_rotation(source: np.ndarray,
                    target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The proper rotation ``R`` minimizing ``sum |R s_i - t_i|^2`` over the
    rows of ``source`` and ``target`` (no translation), and the singular
    values of their covariance: fewer than two non-zero ones mean the points
    lie on a line and leave the rotation about it free."""
    h = np.asarray(source, float).T @ np.asarray(target, float)
    if not np.isfinite(h).all():
        raise ValueError("the points to superpose are not finite")
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, s


def kabsch_align(reference_positions: ArrayLike, positions: ArrayLike) -> np.ndarray:
    """``positions`` rotated and translated onto ``reference_positions``."""
    p = np.asarray(positions, float)
    q = np.asarray(reference_positions, float)
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    rotation, _ = kabsch_rotation(p - pc, q - qc)
    return (p - pc) @ rotation.T + qc
