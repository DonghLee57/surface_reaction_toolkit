"""Small numerical pieces every layer uses.

    primitives  the shortest periodic image of a displacement, the shortest
                vectors of a lattice, proper rotations (Rodrigues, onto a
                direction, Kabsch), whether atoms lie on one line, unit
                vectors, the trapezoid rule under either NumPy spelling
    neighbors   the pairs of atoms within a cutoff, every periodic image counted
    checks      refusals of coordinates, cells and settings that are not finite,
                empty, of the wrong length or on the wrong side of zero;
                settings given as keywords or as one record
    units       CODATA constants and the conversions between eV, K, THz,
                bar and amu
"""

from __future__ import annotations

from . import units
from .checks import check_cell, check_positions, check_settings, settings_from
from .neighbors import neighbors_within, spanning_cell
from .primitives import (
    kabsch_align,
    kabsch_rotation,
    minimum_image,
    on_one_line,
    reduced_lattice,
    rotation_about,
    rotation_onto,
    trapezoid,
    unit_vector,
)

__all__ = [
    "check_cell",
    "check_positions",
    "check_settings",
    "kabsch_align",
    "kabsch_rotation",
    "minimum_image",
    "neighbors_within",
    "on_one_line",
    "reduced_lattice",
    "rotation_about",
    "rotation_onto",
    "settings_from",
    "spanning_cell",
    "trapezoid",
    "unit_vector",
    "units",
]
