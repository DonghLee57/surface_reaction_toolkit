"""How near two atoms that are not bonded may come.

A contact is a scale times the sum of van der Waals radii, the metals'
included: a ligand passing a metal needs a distance to keep from it.  So an
element without one in :data:`~srxnkit.graphs.elements.VAN_DER_WAALS_RADIUS_A`
gets its covalent radius and :data:`BEYOND_COVALENT_A`, where
:func:`~srxnkit.graphs.elements.van_der_waals_radius` refuses.
"""

from __future__ import annotations

from functools import cache

from .bonds import covalent_radius
from .elements import HYDROGEN_BOND_A, VAN_DER_WAALS_RADIUS_A

__all__ = ["CONTACT_SCALE", "contact_distance", "contact_radius"]

#: nearest approach of atoms not bonded, over the sum of van der Waals radii:
#: about what crowded relaxed molecules show
CONTACT_SCALE = 0.8

#: how much wider than its covalent radius an atom without a van der Waals
#: radius is taken to be, A
BEYOND_COVALENT_A = 0.7


@cache
def contact_radius(symbol: str) -> float:
    """The van der Waals radius of ``symbol``, or a guess at it, A."""
    if symbol in VAN_DER_WAALS_RADIUS_A:
        return VAN_DER_WAALS_RADIUS_A[symbol]
    return covalent_radius(symbol) + BEYOND_COVALENT_A


def contact_distance(a: str, b: str, *, hydrogen_bond: bool = False) -> float:
    """The nearest two atoms not bonded to each other are put, A."""
    if hydrogen_bond:
        return HYDROGEN_BOND_A
    return CONTACT_SCALE * (contact_radius(a) + contact_radius(b))
