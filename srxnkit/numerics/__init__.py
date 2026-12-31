"""Small numerical pieces every layer uses.

    primitives  the shortest periodic image of a displacement, the shortest
                vectors of a lattice, proper rotations (Rodrigues, onto a
                direction, Kabsch), whether atoms lie on one line, unit
                vectors, the trapezoid rule under either NumPy spelling
    neighbors   the pairs of atoms within a cutoff, every periodic image counted
    disks       the area disks cover together, directions spread evenly over a
                hemisphere
    accel       whether the compiled inner loops are used, on how many threads
                (:mod:`~srxnkit.numerics.build_kernels` compiles them)
    parallel    a function of many items in several processes, one thread each,
                where that is worth it and the calculator allows it
    checks      refusals of coordinates, cells and settings that are not finite,
                empty, of the wrong length or on the wrong side of zero;
                settings given as keywords or as one record
    units       CODATA constants and the conversions between eV, K, THz,
                bar and amu
"""

from __future__ import annotations

from . import accel, units
from .accel import accel_available, accelerated, set_threads
from .checks import check_cell, check_positions, check_settings, settings_from
from .disks import DiskUnion, hemisphere_directions, union_of_disks
from .neighbors import neighbors_within, spanning_cell
from .parallel import (
    MODEL_RECORD,
    calculator_parallel_safe,
    calculator_workers,
    effective_workers,
    parallel_map,
    parallel_tree,
)
from .primitives import (
    kabsch_align,
    kabsch_rotation,
    minimum_image,
    on_one_line,
    ordered_pairs,
    reduced_lattice,
    rotation_about,
    rotation_onto,
    trapezoid,
    unit_vector,
)

__all__ = [
    "MODEL_RECORD",
    "DiskUnion",
    "accel",
    "accel_available",
    "accelerated",
    "calculator_parallel_safe",
    "calculator_workers",
    "check_cell",
    "check_positions",
    "check_settings",
    "effective_workers",
    "hemisphere_directions",
    "kabsch_align",
    "kabsch_rotation",
    "minimum_image",
    "neighbors_within",
    "on_one_line",
    "ordered_pairs",
    "parallel_map",
    "parallel_tree",
    "reduced_lattice",
    "rotation_about",
    "rotation_onto",
    "set_threads",
    "settings_from",
    "spanning_cell",
    "trapezoid",
    "union_of_disks",
    "unit_vector",
    "units",
]
