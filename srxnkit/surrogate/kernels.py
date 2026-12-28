"""Radial covariance functions and their derivatives.

Physics:
    A stationary, isotropic kernel depends on two points only through
    ``u = |q - q'|^2 / l^2``.  Written as ``k = s^2 g(u)`` every derivative by the
    coordinates is a polynomial in the scaled displacement ``d = (q - q') / l`` times
    a derivative of ``g`` by ``u``::

        dk/dq_i               =  2 g'  d_i / l
        d2k/dq_i dq_j         =  (4 g'' d_i d_j + 2 g' delta_ij) / l^2
        d3k/dq_i dq_j dq_k    =  (8 g''' d_i d_j d_k
                                  + 4 g'' (delta_ij d_k + delta_ik d_j + delta_jk d_i)) / l^3

    A derivative by ``q'`` in place of ``q`` changes the sign.

Algorithm:
    For the Matern-5/2 kernel ``g'`` and ``g''`` are finite at zero distance, and only
    ``g'''`` goes as ``1 / r`` with ``r = sqrt(u)``.  It appears multiplied by three
    factors ``d``, so what is returned is ``r g'''``, finite everywhere, and the caller
    multiplies by ``d_i d_j (d_k / r)``: a unit vector, taken as zero at zero distance,
    where the third derivative vanishes.  Nothing is a difference of large terms.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = ["KERNELS", "Kernel", "matern52", "squared_exponential"]

_ROOT5 = float(np.sqrt(5.0))


def squared_exponential(u: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(g, g', g'', r g''')`` of ``g = exp(-u / 2)``, the RBF kernel.

    Args:
        u: squared scaled distances, without unit, of any shape.
    """
    g = np.exp(-0.5 * u)
    return g, -0.5 * g, 0.25 * g, -0.125 * np.sqrt(u) * g


def matern52(u: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(g, g', g'', r g''')`` of ``g = (1 + sqrt(5) r + 5 u / 3) exp(-sqrt(5) r)``.

    Args:
        u: squared scaled distances, without unit, of any shape.
    """
    r = np.sqrt(u)
    e = np.exp(-_ROOT5 * r)
    return ((1.0 + _ROOT5 * r + 5.0 * u / 3.0) * e, -(5.0 / 6.0) * (1.0 + _ROOT5 * r) * e,
            (25.0 / 12.0) * e, -(25.0 * _ROOT5 / 24.0) * e)


@dataclass(frozen=True)
class Kernel:
    """A radial kernel by name; ``derivatives`` is ``u -> (g, g', g'', r g''')``."""

    name: str
    derivatives: Callable[[np.ndarray], tuple[np.ndarray, ...]]

    def tensors(self, a: np.ndarray, b: np.ndarray, length: float) -> tuple:
        """``k(a, b)`` of unit variance with its first three derivatives by ``a``.

        Written out as whole tensors, for checks; the regression contracts them
        without forming them.

        Args:
            a: ``(Q,)`` coordinates.
            b: ``(Q,)`` coordinates, in the same unit.
            length: length scale, in that unit.

        Returns:
            Arrays of shape ``()``, ``(Q,)``, ``(Q, Q)`` and ``(Q, Q, Q)``.
        """
        d = (np.asarray(a, float) - np.asarray(b, float)) / length
        u = float(d @ d)
        g, g1, g2, rg3 = (float(v) for v in self.derivatives(np.asarray(u)))
        unit = d / np.sqrt(u) if u > 0.0 else np.zeros_like(d)
        eye = np.eye(d.size)
        third = 8.0 * rg3 * np.einsum("i,j,k->ijk", d, d, unit) + 4.0 * g2 * (
            np.einsum("ij,k->ijk", eye, d) + np.einsum("ik,j->ijk", eye, d)
            + np.einsum("jk,i->ijk", eye, d))
        return (g, 2.0 * g1 * d / length,
                (4.0 * g2 * np.outer(d, d) + 2.0 * g1 * eye) / length**2,
                third / length**3)


#: the kernels a surrogate can be made with
KERNELS = {"rbf": Kernel("rbf", squared_exponential),
           "matern52": Kernel("matern52", matern52)}
