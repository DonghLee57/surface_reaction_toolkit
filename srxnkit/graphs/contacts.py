"""How near two atoms that are not bonded may come.

A contact is a scale times the sum of van der Waals radii, the metals'
included: a ligand passing a metal needs a distance to keep from it.  So the
radii are ASE's, and an element without one gets its covalent radius and
0.7 A, where :func:`srxnkit.graphs.elements.van_der_waals_radius` refuses.
"""

from __future__ import annotations

from functools import cache
from math import isfinite

from .bonds import covalent_radius
from .elements import HYDROGEN_BOND_A

__all__ = ["CONTACT_SCALE", "contact_distance", "contact_radius"]

#: nearest approach of atoms not bonded, over the sum of van der Waals radii:
#: about what crowded relaxed molecules show
CONTACT_SCALE = 0.8


@cache
def contact_radius(symbol: str) -> float:
    """The van der Waals radius of ``symbol``, or a guess at it, A."""
    from ase.data import atomic_numbers, vdw_radii
    z = atomic_numbers[symbol]
    wide = float(vdw_radii[z]) if z < len(vdw_radii) else float("nan")
    return wide if isfinite(wide) else covalent_radius(symbol) + 0.7


def contact_distance(a: str, b: str, *, hydrogen_bond: bool = False) -> float:
    """The nearest two atoms not bonded to each other are put, A."""
    if hydrogen_bond:
        return HYDROGEN_BOND_A
    return CONTACT_SCALE * (contact_radius(a) + contact_radius(b))
