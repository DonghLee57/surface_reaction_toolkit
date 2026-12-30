"""Reaction-family bundles for surface half-reactions, co-adsorption, and gas phase.

Each builder returns a list of :mod:`srxnkit.reactions` families suitable for
:func:`srxnkit.networks.enumerate_network` or
:func:`srxnkit.networks.enumerate_gas_network`.  The structure-driven network
builders in :mod:`.from_structures` take them when no ``families`` are given, and
:func:`bond_change_families` for :data:`BOND_CHANGE`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..graphs.elements import STANDARD_VALENCE
from ..reactions import (
    Addition12,
    AlphaTransfer,
    Association,
    BondChange,
    BondMetathesis,
    ContactExchange,
    Dissociation,
    DissociativeAdsorption,
    Elimination12,
    HapticityChange,
    Homolysis,
    HydrogenBondAdsorption,
    HydrogenTransfer,
    LigandExchange,
    MolecularAdsorption,
    Molecule,
    OxidativeAddition,
    OxygenTransfer,
    ReductiveElimination,
    SixCenterElimination,
    slipped_donors,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ase import Atoms

__all__ = [
    "BOND_CHANGE",
    "ORGANIC_ELEMENTS",
    "bond_change_families",
    "coadsorbed_families",
    "coreactant_families",
    "default_families",
    "gas_families",
    "is_organic",
    "organic_families",
]

#: ``families=`` this in a builder: every step valence allows
#: (:class:`~srxnkit.reactions.BondChange`) in place of the templates
BOND_CHANGE = "bond_change"

#: a molecule of only these elements has no metal center to bind by: its
#: chemistry on a hydroxylated surface is a hydrogen bond, then exchange
ORGANIC_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "S", "Cl", "Br", "I"})


def bond_change_families(molecules: Iterable[Molecule] = (), *, reach: int,
                         max_doses: int | dict = 1, bimolecular: bool = False,
                         allow_radicals: bool = False,
                         divalent: Iterable[str] = (),
                         max_bonds: Mapping[str, int] | None = None) -> list:
    """The one family that stands for all templates of the same ``reach``.

    A template counts from the metal to the atom it binds; a bond change
    between the two atoms that bond, a ligand and a proton one farther each.
    A ``max_doses`` by formula gives each molecule a family of its own.
    """
    common = dict(reach=reach + 2, bimolecular=bimolecular,
                  extra_unpaired=2 if allow_radicals else 0,
                  divalent=frozenset(divalent), max_bonds=max_bonds)
    if not isinstance(max_doses, dict):
        return [BondChange(molecules=tuple(molecules), max_doses=max_doses, **common)]
    return [BondChange(molecules=(m,), max_doses=int(max_doses.get(m.formula, 1)), **common)
            for m in molecules]


def is_organic(molecule: Atoms) -> bool:
    """No metal or metalloid: every element in :data:`ORGANIC_ELEMENTS`."""
    return set(molecule.get_chemical_symbols()) <= ORGANIC_ELEMENTS


def _unsaturated_ligand_atoms(molecule: Molecule) -> tuple:
    """Elements of the atoms that bind a ligand to the center with fewer
    bonds than their standard valence (the N of M=N-R)."""
    nb = {i: 0 for i in molecule.symbols}
    for i, j in molecule.bonds:
        nb[i] += 1
        nb[j] += 1
    out = set()
    for b, _ in molecule.ligands():
        s = molecule.symbols[b]
        if s in STANDARD_VALENCE and nb[b] < STANDARD_VALENCE[s]:
            out.add(s)
    return tuple(sorted(out))


def default_families(molecule: Molecule, *, parent: str, terminal: str,
                     acceptors: tuple, reach: int = 3, max_doses: int = 1) -> list:
    """The reaction families of a protonolysis half-reaction of ``molecule``
    on ``parent``-``terminal`` groups; :class:`HapticityChange` when it has a
    ligand whose pi system can slip."""
    center = molecule.symbols[molecule.center]
    families = [
        MolecularAdsorption(molecule, parent_elements=(parent,), max_doses=max_doses),
        DissociativeAdsorption(molecule, parent_elements=(parent,), acceptors=acceptors,
                               reach=2, max_doses=max_doses),
        LigandExchange(centers=(center,), terminal=terminal, parent_elements=(parent,),
                       reach=reach),
        HydrogenTransfer(element=terminal, donors=(parent,), acceptors=(parent,),
                         reach=reach, adsorbate_only=True),
    ]
    if any(slipped_donors(molecule.center, b, molecule.symbols, molecule.neighbors)
           for b, _ in molecule.ligands()):
        families.append(HapticityChange(centers=(center,)))
    unsaturated = _unsaturated_ligand_atoms(molecule)
    if unsaturated:
        families.append(HydrogenTransfer(element=terminal, donors=(parent,),
                                         acceptors=unsaturated, reach=reach,
                                         unsaturated_only=True,
                                         name="ligand_protonation"))
    return families


def organic_families(molecule: Molecule, *, parent: str, terminal: str = "H",
                     reach: int = 3, max_doses: int = 1) -> list:
    """An organic molecule (no metal center) on ``parent``-``terminal``
    groups: hydrogen-bonded physisorption, exchange across the hydrogen bond
    (ether cleavage, condensation), proton transfer between parents."""
    return [
        HydrogenBondAdsorption(molecule, donors=(parent,), max_doses=max_doses),
        ContactExchange(donors=(parent,)),
        HydrogenTransfer(element=terminal, donors=(parent,), acceptors=(parent,),
                         reach=reach, adsorbate_only=True),
    ]


def coreactant_families(molecule: Molecule, *, center: str, terminal: str = "H",
                        reach: int = 2, max_doses: int = 1) -> list:
    """The co-reactant half: ``molecule`` (H2O, NH3, H2S) as an adduct on a
    surface ``center`` atom by its own center, exchange of a surface ligand
    with its ``terminal`` atom, transfer of that atom between donors.

    An oxidant without that atom (O3, N2O) burns the ligands instead: its
    oxygen goes into metal-ligand and C-H bonds (:class:`OxygenTransfer`), and
    the pieces leave by 1,2-elimination (H2O, CO2, formaldehyde, an imine) or
    take the hydrogen of a hydroxyl made on the way."""
    if terminal not in molecule.symbols.values():
        return [
            OxygenTransfer(molecule, max_doses=max_doses),
            Elimination12(migrating=(terminal,)),
            LigandExchange(centers=(center,), terminal=terminal, reach=reach),
            HydrogenTransfer(element=terminal, donors=("O",), acceptors=("O",),
                             reach=reach + 1),
        ]
    donor = molecule.symbols[molecule.center]
    return [
        MolecularAdsorption(molecule, parent_elements=(center,), max_doses=max_doses),
        LigandExchange(centers=(center,), terminal=terminal, parent_elements=(donor,),
                       reach=reach),
        HydrogenTransfer(element=terminal, donors=(donor,), acceptors=(donor,),
                         reach=reach + 1),
    ]


def coadsorbed_families(molecules: Iterable[Molecule], *, parent: str,
                        terminal: str = "H", acceptors: tuple = (), reach: int = 4,
                        max_doses: int | dict = 1, include_decomposition: bool = True,
                        include_coadsorbate_reactions: bool = True,
                        allow_radicals: bool = False) -> list:
    """Reaction families for one or more gas ``molecules`` (:class:`Molecule`)
    adsorbing onto ``parent``-``terminal`` surface groups, undergoing
    on-surface decomposition, and reacting with co-adsorbed neighbors
    (Langmuir-Hinshelwood).

    Each molecule brings the families of its own half-reaction
    (:func:`default_families`, or :func:`organic_families` for an organic
    one); a family two molecules share is listed once.  The metal-centered
    families added here take ``adsorbate_only=True``, so a slab metal is
    never a reaction center; no family breaks a bond between two framework
    atoms.
    """
    out, metal_centers = [], set()

    def add(fam):
        if fam not in out:
            out.append(fam)

    for mol in molecules:
        doses = (int(max_doses.get(mol.formula, 1))
                 if isinstance(max_doses, dict) else int(max_doses))
        if set(mol.symbols.values()) <= ORGANIC_ELEMENTS:
            families = organic_families(mol, parent=parent, terminal=terminal,
                                        reach=reach, max_doses=doses)
        else:
            metal_centers.add(mol.symbols[mol.center])
            families = default_families(mol, parent=parent, terminal=terminal,
                                        acceptors=acceptors or (parent,),
                                        reach=reach, max_doses=doses)
        for fam in families:
            add(fam)
    centers = tuple(sorted(metal_centers))
    if include_decomposition:
        add(Elimination12(migrating=(terminal,)))
        if centers:
            add(AlphaTransfer(centers=centers, migrating=(terminal,),
                              adsorbate_only=True))
            add(ReductiveElimination(centers=centers, adsorbate_only=True))
            add(Dissociation(centers=centers, adsorbate_only=True))
        if allow_radicals:
            add(Homolysis(centers=centers, metal_only=bool(centers),
                          adsorbate_only=bool(centers)))
    if include_coadsorbate_reactions and centers:
        add(Association(centers=centers, chelate=True,
                        chelate_range=(3, max(5, reach)), adsorbate_only=True))
        add(BondMetathesis(centers=centers, migrating=(terminal, "C"),
                           reach=reach, bimolecular=False, adsorbate_only=True))
        add(Addition12(centers=centers, migrating=(terminal,),
                       reach=reach, bimolecular=False, adsorbate_only=True))
        add(OxidativeAddition(centers=centers, reach=reach,
                              bimolecular=False, adsorbate_only=True))
    return out


def gas_families(*, reach: int = 3, migrating: tuple = ("H",),
                 metathesis_groups: tuple = ("H", "C"),
                 bimolecular: bool = True,
                 allow_radicals: bool = False, divalent: tuple = ()) -> list:
    """The gas-phase families: Lewis adduct and dissociation, sigma-bond
    metathesis (``metathesis_groups`` -- H for protonolysis, C for the alkyl
    of an ether, from its C-O bond only), 1,2-addition across M=Y,
    1,2-elimination with a heteroatom or metal leaving, reductive elimination
    (``B-M-C -> M + B-C``), oxidative addition (``M + A-B -> A-M-B``),
    alpha-H transfer (``M-A-H -> H-M=A``), the slip of a pi system on its metal
    (:class:`HapticityChange`) and the six-center elimination
    (ester pyrolysis, gamma-H transfer between imido groups); plus
    :class:`Homolysis` when
    ``allow_radicals=True``.  The metal families do nothing on a molecule
    without a metal; 1,2-elimination is the organic chemistry (HX and alkene
    loss).  An element in ``divalent`` (``("Si",)``) reacts at its lone pair as a
    metal does: 1,1-elimination (``SiH4 -> SiH2 + H2``), insertion into a bond to
    H, and the shift that makes a silene of a silylene."""
    out = [
        Association(),
        Dissociation(),
        BondMetathesis(migrating=metathesis_groups, reach=reach,
                       bimolecular=bimolecular),
        Addition12(migrating=migrating, reach=reach + 1, bimolecular=bimolecular),
        Elimination12(migrating=migrating),
        SixCenterElimination(migrating=migrating),
        ReductiveElimination(),
        OxidativeAddition(reach=reach, bimolecular=bimolecular),
        AlphaTransfer(migrating=migrating),
        HapticityChange(),
    ]
    if divalent:
        out += [ReductiveElimination(centers=tuple(divalent)),
                OxidativeAddition(centers=tuple(divalent), reach=reach,
                                  bimolecular=bimolecular),
                AlphaTransfer(centers=tuple(divalent), migrating=migrating)]
    if allow_radicals:
        out.append(Homolysis())
    return out
