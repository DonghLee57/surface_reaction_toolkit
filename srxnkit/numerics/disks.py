"""Disks in a plane and directions over a hemisphere: areas and even samples.

What a molecule covers of a surface, or shows to a beam, is the union of the disks its
atoms project to.  :func:`union_of_disks` integrates along the boundary of the union
(Green's theorem), arc by arc, so there is no grid and nothing to converge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["DiskUnion", "hemisphere_directions", "union_of_disks"]

#: points on one arc; the integrands are of fourth degree in sine and cosine
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


@dataclass(frozen=True, eq=False)
class DiskUnion:
    """The union of some disks: ``area``, ``centroid``, and ``second_moments``, the 2 x 2
    mean of ``(x - centroid)(x - centroid)`` over the area."""

    area: float
    centroid: np.ndarray
    second_moments: np.ndarray


def _outer_arcs(k: int, centers: np.ndarray, radii: np.ndarray) -> list:
    """The pieces ``(start, end)`` of circle ``k`` that no other disk covers, in angles;
    of equal disks at one place the first has them."""
    apart = np.delete(centers, k, axis=0) - centers[k]
    others, r = np.delete(radii, k), radii[k]
    first = np.delete(np.arange(len(radii)), k) < k
    d = np.hypot(*apart.T)
    slack = 1e-12 * max(1.0, float(radii.max()))
    inside = d + r <= others + slack
    if (inside & ((others > r + slack) | first)).any():
        return []
    cuts = ~inside & (d < r + others) & (d + others > r)
    if not cuts.any():
        return [(0.0, 2.0 * np.pi)]
    d, others, apart = d[cuts], others[cuts], apart[cuts]
    half = np.arccos(np.clip((r * r + d * d - others**2) / (2.0 * r * d), -1.0, 1.0))
    start = (np.arctan2(apart[:, 1], apart[:, 0]) - half) % (2.0 * np.pi)
    order = np.argsort(start)
    start, end = start[order], (start + 2.0 * half)[order]
    reached = np.maximum.accumulate(end)
    arcs = [(a, b) for a, b in zip(reached[:-1], start[1:]) if b > a]
    if start[0] + 2.0 * np.pi > reached[-1]:
        arcs.append((reached[-1], start[0] + 2.0 * np.pi))
    # an arc that ends past a full turn may be covered at its beginning
    past = reached[-1] - 2.0 * np.pi
    return [(max(a, past), b) for a, b in arcs if b > past]


def union_of_disks(centers: ArrayLike, radii: ArrayLike) -> DiskUnion:
    """The area the disks at ``centers``, ``(n, 2)``, cover together, where its middle is
    and how it is spread.  Exact but for rounding."""
    p, r = np.asarray(centers, float).reshape(-1, 2), np.asarray(radii, float).ravel()
    if not len(p) or len(p) != len(r):
        raise ValueError("there must be disks, each with a center and a radius")
    if not (np.isfinite(p).all() and np.isfinite(r).all() and (r > 0.0).all()):
        raise ValueError("centers must be finite and radii positive")
    origin = p.mean(axis=0)
    p = p - origin
    total = np.zeros(6)
    for k in range(len(p)):
        for a, b in _outer_arcs(k, p, r):
            t = 0.5 * (a + b) + 0.5 * (b - a) * _NODES
            w = 0.5 * (b - a) * _WEIGHTS
            x, y = p[k, 0] + r[k] * np.cos(t), p[k, 1] + r[k] * np.sin(t)
            dx, dy = -r[k] * np.sin(t) * w, r[k] * np.cos(t) * w
            total += [0.5 * (x @ dy - y @ dx), 0.5 * (x * x) @ dy, -0.5 * (y * y) @ dx,
                      (x**3) @ dy / 3.0, -(y**3) @ dx / 3.0, 0.5 * (x * x * y) @ dy]
    area, mx, my, xx, yy, xy = total
    middle = np.array([mx, my]) / area
    return DiskUnion(float(area), middle + origin,
                     np.array([[xx, xy], [xy, yy]]) / area - np.outer(middle, middle))


def hemisphere_directions(n: int) -> np.ndarray:
    """``n`` unit vectors spread evenly over the half of the sphere above the xy plane, on
    a Fibonacci spiral: each stands for the same solid angle, ``2 pi / n``."""
    if isinstance(n, bool) or int(n) != n or n < 1:
        raise ValueError("the number of directions must be a whole number above 0")
    k = np.arange(int(n)) + 0.5
    z, turn = k / n, np.pi * (1.0 + 5.0**0.5) * k
    across = np.sqrt(1.0 - z * z)
    return np.column_stack([across * np.cos(turn), across * np.sin(turn), z])
