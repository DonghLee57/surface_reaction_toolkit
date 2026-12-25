"""What the library assumes about elements, in one table each.

Three questions are asked of an element, and they have different answers on
purpose:

* **Is it a metal?**  :data:`NONMETALS` are the main-group elements that make
  ligands and closed-shell by-products; everything else -- transition metals,
  and Al, Ga, In, Sn as precursor centers -- is a metal (:func:`is_metal`).
  A metal's bond count is never checked, because a surface metal or a
  precursor center has as many bonds as its environment gives it.
* **How many single bonds does a closed-shell molecule give it?**
  :data:`STANDARD_VALENCE`, for the non-metals: what a released by-product's
  atoms must have.
* **How many bonds does a covalent surface atom want?**
  :data:`TYPICAL_VALENCE`, for main-group elements including Al, Ga, In and
  Sn: an atom of a cut covalent surface with fewer has dangling bonds.  This
  is the only table that counts group-13 and group-14 metals, because on
  GaAs or InP they are surface atoms with directed bonds, not centers.

:data:`ELECTRONEGATIVITY` (Pauling) orders the non-metals; the least
electronegative atom of a precursor is its center.  An element not in it is
a metal, at 1.5.

:data:`VAN_DER_WAALS_RADIUS_A` is the steric size of an atom: Bondi's radii,
with Mantina's for the main-group elements Bondi left out.  It has no
transition metals: a precursor's metal center sits inside its ligands, and an
element missing from the table is refused rather than given a default.
"""

from __future__ import annotations

__all__ = [
    "DOUBLE_BOND_RADIUS_A",
    "ELECTRONEGATIVITY",
    "HYDROGEN_BOND_A",
    "HYDROGEN_BOND_ELEMENTS",
    "METAL_ELECTRONEGATIVITY",
    "NONMETALS",
    "STANDARD_VALENCE",
    "TRIPLE_BOND_RADIUS_A",
    "TYPICAL_VALENCE",
    "VAN_DER_WAALS_RADIUS_A",
    "electronegativity",
    "is_metal",
    "van_der_waals_radius",
]

#: Pauling electronegativities of the non-metals and metalloids that make
#: ligands
ELECTRONEGATIVITY = {"H": 2.20, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44,
                     "F": 3.98, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16,
                     "Ge": 2.01, "As": 2.18, "Se": 2.55, "Br": 2.96, "I": 2.66}

#: what an element not in :data:`ELECTRONEGATIVITY` counts as
METAL_ELECTRONEGATIVITY = 1.5

#: bonds of a neutral closed-shell main-group atom with single bonds only --
#: what a released by-product's atoms must have; elements not listed (metals)
#: are not checked
STANDARD_VALENCE = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "O": 2, "S": 2,
                    "Se": 2, "N": 3, "P": 3, "As": 3, "B": 3, "C": 4, "Si": 4,
                    "Ge": 4}

#: covalent radii in double bonds (Pyykko and Atsumi, Chem. Eur. J. 15, 12770
#: (2009)) and in triple ones (Pyykko, Riedel and Patzschke, Chem. Eur. J. 11,
#: 3511 (2005)), of the elements above that form them
DOUBLE_BOND_RADIUS_A = {"B": 0.78, "C": 0.67, "N": 0.60, "O": 0.57, "Si": 1.07,
                        "P": 1.02, "S": 0.94, "Ge": 1.11, "As": 1.14, "Se": 1.07}
TRIPLE_BOND_RADIUS_A = {"B": 0.73, "C": 0.60, "N": 0.54, "O": 0.53, "Si": 1.02,
                        "P": 0.94, "S": 0.95, "Ge": 1.14, "As": 1.06, "Se": 1.07}

#: the elements that are not metals: the same set both tables above cover
NONMETALS = frozenset(ELECTRONEGATIVITY)

#: usual covalent valence of main-group atoms of a covalent surface, group-13
#: and group-14 metals included; anything else is an input
TYPICAL_VALENCE = {
    "H": 1, "B": 3, "C": 4, "N": 3, "O": 2, "F": 1,
    "Al": 3, "Si": 4, "P": 3, "S": 2, "Cl": 1,
    "Ga": 3, "Ge": 4, "As": 3, "Se": 2, "Br": 1,
    "In": 3, "Sn": 4, "Sb": 3, "Te": 2, "I": 1,
}

#: elements whose bonded H donates a hydrogen bond, and that accept one
HYDROGEN_BOND_ELEMENTS = ("N", "O", "F")
#: H...N/O distance of a moderate hydrogen bond, A (1.5-2.2 A; G. A. Jeffrey,
#: An Introduction to Hydrogen Bonding, 1997): where a hydrogen-bonded
#: molecule starts from the H it accepts the bond from
HYDROGEN_BOND_A = 1.9


def is_metal(symbol: str) -> bool:
    """Whether ``symbol`` is a metal: anything not in :data:`NONMETALS`."""
    return symbol not in NONMETALS


def electronegativity(symbol: str) -> float:
    """Pauling electronegativity; a metal counts as
    :data:`METAL_ELECTRONEGATIVITY`."""
    return ELECTRONEGATIVITY.get(symbol, METAL_ELECTRONEGATIVITY)


#: van der Waals radii, A: Bondi, J. Phys. Chem. 68, 441 (1964); B, Al, Ga,
#: Ge, In, Sn, Sb from Mantina et al., J. Phys. Chem. A 113, 5806 (2009)
VAN_DER_WAALS_RADIUS_A = {
    "H": 1.20, "He": 1.40, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52,
    "F": 1.47, "Ne": 1.54, "Al": 1.84, "Si": 2.10, "P": 1.80, "S": 1.80,
    "Cl": 1.75, "Ar": 1.88, "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90,
    "Br": 1.85, "Kr": 2.02, "In": 1.93, "Sn": 2.17, "Sb": 2.06, "Te": 2.06,
    "I": 1.98, "Xe": 2.16,
}


def van_der_waals_radius(symbol: str) -> float:
    """The van der Waals radius of ``symbol``, A; an element without one in
    :data:`VAN_DER_WAALS_RADIUS_A` is refused."""
    try:
        return VAN_DER_WAALS_RADIUS_A[symbol]
    except KeyError:
        raise ValueError(
            f"no van der Waals radius for {symbol!r}: pass the radii explicitly") from None
