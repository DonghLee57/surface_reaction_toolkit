"""First images of a band in which ligands go around their metal.

Images interpolated atom by atom know nothing of bonds.  A ligand that ends on
the other side of its metal is drawn straight through it, and two ligands
that trade places through each other.  How the two ends are numbered decides
whether that happens: the same two structures can need no ligand to move, or
all of them, by which of the equal ligands is called which.  Both are settled
here from the bond graph.

**Numbering** (:func:`match_ligands`, in :mod:`.ligand_numbering`).  Of the
numberings that break no bond, the one whose way is least.

**Images** (:func:`ligand_images`).  Each ligand turns about its metal and
within itself, by the cheapest way that meets no other
(:mod:`.ligand_ways`).

:func:`image_report`, in :mod:`.image_checks`, measures any set of images,
whatever made it.

What is not known here is the energy: the images are where a band starts, not
where it ends.  Plain data throughout: symbols, positions, bonds as index
pairs.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.roles import StructureRoles
from ..numerics import ordered_pairs
from .image_checks import ImageReport, image_report
from .ligand_numbering import ASSIGNMENTS_LISTED, MAPS_TRIED, match_ligands
from .ligand_ways import (
    AXIS_TILTS,
    BOWS_A,
    OVERLAP_LEFT_A,
    OVERLAP_PRICE_A,
    PAIRS_AT_ONCE,
    PASSING_TURNS,
    PATH_STEPS,
    STRAIN_PRICE,
    WIDE_SWING,
    cheapest_motion,
    checked_ends,
    unwrapped_onto,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = [
    "ASSIGNMENTS_LISTED",
    "AXIS_TILTS",
    "BOWS_A",
    "MAPS_TRIED",
    "OVERLAP_LEFT_A",
    "OVERLAP_PRICE_A",
    "PAIRS_AT_ONCE",
    "PASSING_TURNS",
    "PATH_STEPS",
    "STRAIN_PRICE",
    "WIDE_SWING",
    "ImageReport",
    "image_report",
    "ligand_images",
    "match_ligands",
]


def ligand_images(positions: ArrayLike, final: ArrayLike, symbols: Sequence[str],
                  bonds: Iterable, bonds_final: Iterable | None = None, *,
                  n_images: int = 7, held: Iterable = (), cell: ArrayLike | None = None,
                  pbc: Sequence[bool] = (False, False, False), unwrap: bool = True,
                  roles: StructureRoles | None = None) -> np.ndarray:
    """``(n_images + 2, atoms, 3)``: images from ``positions`` to ``final``,
    both included, atoms in one order (:func:`match_ligands` finds it).

    ``bonds`` and ``bonds_final`` are the graphs of the two ends (one, when no
    bond changes); what they share stays whole.  ``held`` atoms are the
    substrate, interpolated as they are.  In a periodic cell each molecule of
    the final end is taken in the image nearest the initial one, unless
    ``unwrap`` is false: then the ends are taken where they are.

    ``roles`` -- what the atoms are there for.  Its ligands go around the
    precursor's atom that holds them, a metal or not, each group a ligand; the
    substrate, inhibitors, spectators and frozen atoms are ``held``, and in the way.
    """
    if n_images < 1:
        raise ValueError("a band needs at least one image between its ends")
    a, b, mobile, image = checked_ends(positions, final, symbols, held, cell, pbc, roles)
    first = ordered_pairs(bonds)
    shared = first if bonds_final is None else first & ordered_pairs(bonds_final)
    if unwrap:
        a = unwrapped_onto(a, a, shared, mobile, image)
        b = unwrapped_onto(a, b, shared, mobile, image)
        still = [i for i in range(len(a)) if i not in set(mobile)]
        b[still] = a[still] + image(b[still] - a[still])
    between = -(-PATH_STEPS // (n_images + 1))        # looked at between images too
    times = np.linspace(0.0, 1.0, (n_images + 1) * between + 1)
    _, x = cheapest_motion(symbols, a, b, shared, mobile, image, times, roles)
    x = x[::between]
    x[0], x[-1] = a, b
    return x
