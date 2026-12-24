"""Small numerical pieces every layer uses.

    primitives  the shortest periodic image of a displacement, the shortest
                vectors of a lattice, proper rotations (Rodrigues, onto a
                direction, Kabsch), unit vectors, the trapezoid rule under either NumPy spelling
    units       CODATA constants and the conversions between eV, K, THz,
                bar and amu
"""

from __future__ import annotations

from . import units
from .primitives import (
    kabsch_align,
    kabsch_rotation,
    minimum_image,
    reduced_lattice,
    rotation_about,
    rotation_onto,
    trapezoid,
    unit_vector,
)

__all__ = [
    "kabsch_align",
    "kabsch_rotation",
    "minimum_image",
    "reduced_lattice",
    "rotation_about",
    "rotation_onto",
    "trapezoid",
    "unit_vector",
    "units",
]
