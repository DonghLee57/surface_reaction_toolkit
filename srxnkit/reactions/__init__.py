"""States of a reaction and the elementary steps between them, as bond graphs.

    states         :class:`NetworkState`: a bond graph and what it has taken from
                   and given to the gas; molecules, formulas, what is released
    valence        closed shells, pi bonds and bond orders of a bond graph, the
                   ways a pi system holds a metal
    families       reaction families on a surface: rules that break and form
                   bonds between atoms of stated elements
    gas_families   the same in the gas
    decomposition  how the ligands of a center on a surface fall apart by heat
    bond_changes   :class:`BondChange`: steps from valence alone, no rule
    metal_surfaces steps over a metal, where the surface is one partner

One step at a time: from a state to its neighbors.  Which states follow from
which, to any depth, is :mod:`srxnkit.networks`.

The families on a surface:

    MolecularAdsorption     X(g) + A*  ->  X-A*                (adduct)
    DissociativeAdsorption  M-L(g) + A* + B*  ->  M-A*, L-B*
    LigandExchange          M-L + A-T  ->  M-A + L-T(g)        (protonolysis)
    HydrogenTransfer        D-T + X  ->  D + T-X
    HapticityChange         M(eta-n L)  ->  M(eta-m L)         (ring slip, both ways)
    HydrogenBondAdsorption  X(g) + D-H*  ->  X...H-D*          (physisorption)
    OxygenTransfer          A-B + O3(g)  ->  A-O-B + O2(g)     (ligand oxidation)
    ContactExchange         R-A...H-D*  ->  A-H(g) + R-D*

and, for the ligands of a center that is already there (:mod:`.decomposition`):

    BetaElimination              M-X-A-Z  ->  M-Z + X=A        (imine, alkene, ketone)
    AlphaAbstraction             M-A-H    ->  H-M=A; M=A + L-H; M(eta2-N-C) + L-H
    SixCenterSurfaceElimination  M-X-A-B-H  ->  M-X-H + A=B    (and a ring of four)
    IntraligandCleavage          M-X-R    ->  R-M=X; M=X + L-R (amide to imido, to oxo)
    SurfaceReductiveElimination  L-M-L'   ->  M + L-L'(g)
    SurfaceHomolysis             M-L      ->  M. + L.          (opt-in radicals)

A piece of the graph that no longer reaches the surface framework is released
to the gas, its formula added to the ledger -- that is how a by-product leaves.
A by-product must be **closed shell**: the graph has no bond orders, so
"closed shell" means every atom of the released piece has its standard valence
(:data:`STANDARD_VALENCE`; N three bonds, O two, C four).  That is what makes
an imido ligand (M=N-R, two bonds on N) leave as the amine R-NH2 after two
protons rather than as the radical R-NH after one: the first proton goes onto
the nitrogen while it is still bound (``HydrogenTransfer`` with
``unsaturated_only``), the second leaves with it.

**Contacts.**  A hydrogen bond is not a covalent bond but it holds a
physisorbed molecule on the surface: states carry ``contacts`` -- pairs
``(acceptor, H)`` -- that count for what reaches the framework (a molecule
held by one is not released) and for the canonical key, but not for valence.

**Gas phase.**  Without a surface nothing is released: a state *is* its set of
molecules (:func:`molecules_of`), and is kept only if every one is closed shell.
The gas families are

    Association             M + :D  ->  M<-D                   (Lewis adduct)
    Dissociation            M-X  ->  M + X                     (X closed shell)
    BondMetathesis          M-B + C-D  ->  M-D + C-B           (sigma-bond, 4-center)
    Addition12              M=Y + A-Z  ->  Z-Y-M-A             (1,2-addition)
    Elimination12           X-A-B-Z  ->  X-Z + A=B             (beta-H, HX, alkene loss)
    SixCenterElimination    Y-W-X-A-B-Z  ->  Y-Z + W=X + A=B   (ester pyrolysis, gamma-H)
    ReductiveElimination    B-M-C  ->  M + B-C                 (H2, alkane, amine loss)
    OxidativeAddition       M + A-B  ->  A-M-B                 (H-H, C-H activation)
    AlphaTransfer           M-A-Z  ->  Z-M=A                   (alpha-H / 1,1-shift)
    Homolysis               A-B  ->  A. + B.                   (opt-in radicals)

"Closed shell" knows pi bonds without bond orders: an atom short of its
valence must be paired with a bonded neighbor short of its own (C=C, C=N,
C=O; up to a triple bond), and an atom bonded to a metal is free -- its
missing bonds are the metal's multiple or dative bonds (M=N-R, M<-O).  Two end
atoms may share the lone pair of the atom between them (O3, nitro, nitrate).

**Without templates.**  :class:`BondChange` is a family that states no
reaction: it applies every break and formation of bonds that valence, reach
and ring size allow (:func:`enumerate_bond_edits`).  Over a metal the surface
is one bonding partner whatever the site (:func:`surface_steps`).

Pure: graphs are data; no structure, no calculator, no ASE.
"""

from __future__ import annotations

from .bond_changes import BondChange, BondEdit, enumerate_bond_edits, unpaired_electrons
from .decomposition import (
    AlphaAbstraction,
    BetaElimination,
    IntraligandCleavage,
    SixCenterSurfaceElimination,
    SurfaceHomolysis,
    SurfaceReductiveElimination,
    decomposition_families,
)
from .families import (
    ContactExchange,
    DissociativeAdsorption,
    HapticityChange,
    HydrogenBondAdsorption,
    HydrogenTransfer,
    LigandExchange,
    MolecularAdsorption,
    OxygenTransfer,
)
from .gas_families import (
    Addition12,
    AlphaTransfer,
    Association,
    BondMetathesis,
    Dissociation,
    Elimination12,
    Homolysis,
    OxidativeAddition,
    ReductiveElimination,
    SixCenterElimination,
    gas_valid,
    radical_valid,
)
from .metal_surfaces import contract_surface, place_step, surface_sites, surface_steps
from .states import (
    DEFAULT_MAX_DEGREE,
    GasSpecies,
    Molecule,
    NetworkState,
    gas_species,
    hill_formula,
    molecules_of,
    named_ledger,
    release,
    species_names,
)
from .valence import (
    bond_orders,
    closed_shell,
    dative_donor,
    multiple_bonds,
    radical_shell,
    slipped_donors,
)

__all__ = [
    "DEFAULT_MAX_DEGREE",
    "Addition12",
    "AlphaAbstraction",
    "AlphaTransfer",
    "Association",
    "BetaElimination",
    "BondChange",
    "BondEdit",
    "BondMetathesis",
    "ContactExchange",
    "Dissociation",
    "DissociativeAdsorption",
    "Elimination12",
    "GasSpecies",
    "HapticityChange",
    "Homolysis",
    "HydrogenBondAdsorption",
    "HydrogenTransfer",
    "IntraligandCleavage",
    "LigandExchange",
    "MolecularAdsorption",
    "Molecule",
    "NetworkState",
    "OxidativeAddition",
    "OxygenTransfer",
    "ReductiveElimination",
    "SixCenterElimination",
    "SixCenterSurfaceElimination",
    "SurfaceHomolysis",
    "SurfaceReductiveElimination",
    "bond_orders",
    "closed_shell",
    "contract_surface",
    "dative_donor",
    "decomposition_families",
    "enumerate_bond_edits",
    "gas_species",
    "gas_valid",
    "hill_formula",
    "molecules_of",
    "multiple_bonds",
    "named_ledger",
    "place_step",
    "radical_shell",
    "radical_valid",
    "release",
    "slipped_donors",
    "species_names",
    "surface_sites",
    "surface_steps",
    "unpaired_electrons",
]
