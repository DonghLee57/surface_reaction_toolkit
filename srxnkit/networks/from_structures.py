"""The reaction network of a half-reaction, generated from structures.

:func:`half_reaction_network` turns a slab with reactive groups and a
precursor into the inputs of
:func:`srxnkit.networks.enumerate_network` and runs it:

* the slab's and the precursor's **bond graphs**
  (:func:`srxnkit.graphs.bonds.graph_data`);
* the **framework**: the slab without the terminal atoms of its groups (the H
  of every O-H), which move;
* the **reactive atoms**: the groups on the chosen side and the framework
  atoms bonded to their parents (the cations under a hydroxyl), but for cations
  whose sites are all taken (:func:`saturated_cations`) -- the rest of
  the slab keeps its bonds, so the bottom of the slab does not react;
* the slab's **layer operations** as atom permutations, so that
  symmetry-equivalent states collapse;
* the reaction families of a protonolysis half-reaction: the precursor's
  adduct on a parent, its dissociative adsorption across a parent and a
  cation, ligand exchange with the group's terminal atom (the by-product to
  the gas), transfer of the terminal atom between parents beside the
  adsorbate (what the bare surface does alone is no step of the precursor;
  give :class:`~srxnkit.reactions.HydrogenTransfer` in ``families`` for it), and protonation
  of an under-coordinated ligand atom (the nitrogen of an imido ligand, which
  then leaves as the amine: by-products must be closed shell);
* for an **organic molecule** (no metal or metalloid center: an ether, an
  alcohol, an amine -- a small-molecule inhibitor), the families of
  :func:`organic_families` instead: hydrogen-bonded physisorption on a
  group's H, exchange across that hydrogen bond (``Si-OH + R-O-Me ->
  Si-O-R + MeOH``), and proton transfer;
* with ``reach_A``, **proximity**: groups whose parents are within that many
  angstrom (shortest periodic image) count as one step apart for ``reach``,
  so a precursor on one hydroxyl reaches the next one in space and not only
  through the slab's bonds;
* for the steps without templates, ``touching`` ligands and groups that reach each other
  in space however far apart they are through bonds (:func:`touching_atoms`), and with
  ``displace_groups`` a group that one atom of the slab holds may leave as another takes
  its place (``Si-OH + NH3 -> Si-NH2 + H2O``).

The network carries no geometry but one: with ``fit_sites`` a state is left out
when an atom is bonded to lattice atoms that no one place reaches, such as the metal of a
precursor on three oxygens in a row; ``network.placeable`` names them.
:mod:`srxnkit.geometry.state_structures` builds a structure for each of its states.

:func:`coreactant_network` is the other half of a cycle: the ligands are on
the surface (``||-Al-CH3``), the proton donor comes from the gas (H2O).
:func:`gas_phase_network` is the gas phase, every state closed shell: one
molecule alone, or several together.  Needs ASE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..geometry.exchange import molecule_center
from ..geometry.state_structures import has_place
from ..graphs.bonds import (
    BOND_SCALE,
    connected_pieces,
    graph_data,
    layer_permutations,
    reached_atoms,
)
from ..graphs.elements import STANDARD_VALENCE, is_metal, van_der_waals_radius
from ..graphs.roles import (
    REACTIVE_ROLES,
    AtomRole,
    StructureRoles,
    read_roles,
    validate_roles,
)
from ..numerics import minimum_image, settings_from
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
    NetworkState,
    OxidativeAddition,
    OxygenTransfer,
    ReductiveElimination,
    SixCenterElimination,
    slipped_donors,
)
from ..reactions.states import TouchingAtoms
from ..surfaces.functional_groups import find_groups
from ..validation.verdicts import Severity, Verdict
from .enumeration import ReactionNetwork, enumerate_gas_network, enumerate_network
from .network_settings import (
    CoadsorptionSettings,
    CoreactantSettings,
    HalfReactionSettings,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from ase import Atoms

__all__ = [
    "BOND_CHANGE",
    "ORGANIC_ELEMENTS",
    "coadsorbed_families",
    "coadsorbed_network",
    "coreactant_families",
    "coreactant_network",
    "default_families",
    "gas_families",
    "gas_phase_network",
    "half_reaction_network",
    "is_organic",
    "organic_families",
    "proximity_pairs",
    "saturated_cations",
    "surface_ligands",
    "touching_atoms",
]

#: ``families=`` this in a builder below: every step valence allows
#: (:class:`~srxnkit.reactions.BondChange`) in place of the templates
BOND_CHANGE = "bond_change"

#: a molecule of only these elements has no metal center to bind by: its
#: chemistry on a hydroxylated surface is a hydrogen bond, then exchange
ORGANIC_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "S", "Cl", "Br", "I"})


def _bond_changes(molecules=(), *, reach: int, max_doses=1, bimolecular=False,
                  allow_radicals=False, divalent=()) -> list:
    """The one family that stands for all templates of the same ``reach``.  A
    template counts from the metal to the atom it binds; a bond change
    between the two atoms that bond, a ligand and a proton one farther each.
    A ``max_doses`` by formula gives each molecule a family of its own."""
    common = dict(reach=reach + 2, bimolecular=bimolecular,
                  extra_unpaired=2 if allow_radicals else 0,
                  divalent=frozenset(divalent))
    if not isinstance(max_doses, dict):
        return [BondChange(molecules=tuple(molecules), max_doses=max_doses, **common)]
    return [BondChange(molecules=(m,), max_doses=int(max_doses.get(m.formula, 1)), **common)
            for m in molecules]


def is_organic(molecule: Atoms) -> bool:
    """No metal or metalloid: every element in :data:`ORGANIC_ELEMENTS`."""
    return set(molecule.get_chemical_symbols()) <= ORGANIC_ELEMENTS


def proximity_pairs(atoms: Atoms, ids: Iterable[int], cutoff_A: float) -> list:
    """Pairs of ``ids`` (indices of ``atoms``) within ``cutoff_A`` of each
    other at the shortest periodic image."""
    ids = sorted(int(i) for i in ids)
    if len(ids) < 2:
        return []
    x = atoms.get_positions()[ids]
    d = minimum_image(x[None, :, :] - x[:, None, :], np.asarray(atoms.get_cell()),
                      atoms.get_pbc())
    r = np.linalg.norm(d, axis=-1)
    return [(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))
            if r[a, b] <= cutoff_A]


def _turning_branches(piece: set, holding: set, neighbors) -> dict:
    """``{atom: the atom it turns about}`` in a ``piece`` that several atoms, ``holding``,
    tie to the rest.  A branch is what comes off when one bond is cut, with none of
    ``holding`` in it; it turns about its end of that bond.  Of branches one inside the other
    the largest counts."""
    inside = {i: neighbors[i] & piece for i in piece}
    branches = []
    for a in piece:
        for b in inside[a] - holding:
            branch = reached_atoms(b, inside, blocked=(a,))
            if not branch & holding and inside[a] & branch == {b}:
                branches.append((len(branch), b, branch))
    return {i: b for _, b, branch in sorted(branches, key=lambda v: v[:2]) for i in branch}


def touching_atoms(slab: Atoms, root: NetworkState, ids: Iterable[int]) -> TouchingAtoms:
    """Which of ``ids`` -- ligands and surface groups of ``slab``, whose bonds ``root`` has --
    reach each other as each piece turns about the atom that holds it.

    A piece is what ``ids`` are joined into without the metals.  An atom ``i`` of one that a
    single atom ``p`` ties to the rest gets as far from ``p`` as it is now, so ``i`` and ``j``
    touch when their ``p`` are no farther apart than those two lengths and the two van der
    Waals radii.  Which way a ligand happens to point does not matter, and nothing is left to
    choose.  A piece tied at several atoms does not turn, but what hangs from it by one bond
    does, about the atom that this bond ends at (:func:`_turning_branches`); its other atoms
    reach from where they are.  Metals, elements without a radius, and pieces tied to nothing
    are left out."""
    ids = {int(i) for i in ids if not is_metal(root.symbols[int(i)])}
    pivot, held_by = {}, {}
    for piece in connected_pieces(sorted(ids), [b for b in root.bonds if ids.issuperset(b)]):
        piece = set(piece)
        holding = {i for i in piece if root.neighbors[i] - piece}
        if not holding:
            continue
        pivot |= (dict.fromkeys(piece, min(holding)) if len(holding) == 1 else
                  {i: i for i in piece} | _turning_branches(piece, holding, root.neighbors))
        held_by |= dict.fromkeys(piece, frozenset(b for b in root.bonds if piece & set(b)))
    radius = {}
    for s in {root.symbols[i] for i in pivot}:
        try:
            radius[s] = van_der_waals_radius(s)
        except ValueError:
            continue
    atoms = sorted(i for i in pivot if root.symbols[i] in radius)
    if len(atoms) < 2:
        return TouchingAtoms({}, {})
    x, cell, pbc = slab.get_positions(), np.asarray(slab.get_cell()), slab.get_pbc()
    at = x[[pivot[i] for i in atoms]]
    span = (np.linalg.norm(minimum_image(x[atoms] - at, cell, pbc), axis=-1)
            + [radius[root.symbols[i]] for i in atoms])
    apart = np.linalg.norm(minimum_image(at[None] - at[:, None], cell, pbc), axis=-1)
    near = apart <= span[:, None] + span[None]
    np.fill_diagonal(near, False)
    return TouchingAtoms({i: frozenset(atoms[b] for b in np.flatnonzero(near[a]))
                          for a, i in enumerate(atoms)}, held_by)


def _only_for_bond_changes(families, **given) -> None:
    """The settings in ``given`` say something to :class:`BondChange` alone."""
    named = [name for name, on in given.items() if on]
    if named and not any(isinstance(f, BondChange) for f in families):
        raise ValueError(f"{' and '.join(named)} need families={BOND_CHANGE!r}: the templates "
                         "do not look at them")


def _displaceable(root: NetworkState, framework: set, parent_atoms: set,
                  terminals: set) -> dict:
    """``{atom of the slab: parents of the groups on it}`` of the groups that this one atom
    holds: what may leave it for another partner."""
    out: dict = {}
    for a in sorted(parent_atoms & framework):
        holds = root.neighbors[a] - terminals
        if len(holds) == 1 and holds <= framework - parent_atoms:
            out.setdefault(*holds, set()).add(a)
    return out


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


def roles_and_symmetry(slab: Atoms, roles: StructureRoles | None, symmetry: bool) -> tuple:
    """``(roles, permutations)``: those given or kept with the slab, and the
    layer operations that keep them."""
    roles = read_roles(slab) if roles is None else roles
    perms = layer_permutations(slab) if symmetry else None
    if roles is not None:
        validate_roles(roles, len(slab))
        perms = perms and [p for p in perms if roles.kept_by(p)]
    return roles, perms


#: from as many ligands on, an ion has no free site unless others of its element have more
#: (seven and eight in the oxides of Zr, Hf and Ce)
FULL_COORDINATION = 6


def saturated_cations(root: NetworkState, leaving: Iterable = ()) -> set:
    """The metal atoms of ``root`` with every site taken by non-metals: at least
    :data:`FULL_COORDINATION` of them, and no fewer than any atom of the element has.  One
    beside another metal atom is part of a metal, and is not among them.

    ``leaving`` -- the atoms of ligands that a reaction may take off.  They take no site, and
    a cation that holds one is not among those returned: its site comes free."""
    leaving = set(leaving)
    count, most = {}, {}
    for i, s in root.atoms:
        near = root.neighbors[i]
        if is_metal(s) and not any(is_metal(root.symbols[j]) for j in near):
            count[i] = len(near - leaving)
            most[s] = max(most.get(s, 0), count[i])
    return {i for i, n in count.items()
            if n >= FULL_COORDINATION and n >= most[root.symbols[i]]
            and not root.neighbors[i] & leaving}


def _leaving(root: NetworkState, ligands: dict) -> set:
    """The atoms of those ``ligands`` (:func:`surface_ligands`) that one center holds.  A
    piece between two centers may as well be an oxygen of the lattice."""
    pieces = {tuple(piece) for of_one in ligands.values() for piece in of_one}
    centers = {root.symbols[m] for m in ligands}
    return {i for piece in pieces for i in piece
            if len({j for k in piece for j in root.neighbors[k]
                    if root.symbols[j] in centers} - set(piece)) == 1}


class _Placeable:
    """Whether every atom of a state that several atoms of the lattice hold has a place among
    them, where they are in the slab: ``valid`` of :func:`~.enumeration.enumerate_network`.

    Only atoms with two or more bonds in the slab count.  One held by a single bond, a
    silanol's oxygen, turns about it, and where it will be is not known."""

    def __init__(self, slab, root: NetworkState, framework, metal_bonds: bool = False):
        self.x, self.symbols = slab.get_positions(), slab.get_chemical_symbols()
        self.cell, self.pbc = np.asarray(slab.get_cell()), np.asarray(slab.get_pbc(), bool)
        self.framework, self.metal_bonds = frozenset(framework), metal_bonds
        self.rigid = {i for i in framework if len(root.neighbors[i] & self.framework) >= 2}
        self.known: dict = {}

    def __call__(self, state: NetworkState) -> bool:
        good = True
        for i, s in state.atoms:
            if i in self.framework:
                continue
            on = sorted(state.neighbors[i] & self.rigid)
            if not self.metal_bonds and is_metal(s):
                on = [j for j in on if not is_metal(self.symbols[j])]
            if len(on) > 1:
                bonded = frozenset(state.neighbors[i] & self.framework)
                good &= self._place(s, tuple(on), bonded)
        return good

    def _place(self, symbol: str, on: tuple, bonded: frozenset) -> bool:
        key = symbol, on, bonded
        if key not in self.known:
            others = [j for j in sorted(self.rigid - bonded) if self.metal_bonds
                      or not (is_metal(symbol) and is_metal(self.symbols[j]))]
            self.known[key] = has_place(
                np.vstack([self.x, self.x[on[0]]]), [*self.symbols, symbol], len(self.x),
                list(on), others, self.cell, self.pbc)
        return self.known[key]

    def verdict(self) -> Verdict:
        """``network.placeable``: which sets of lattice atoms hold none."""
        none = sorted({(s, on) for (s, on, _), fits in self.known.items() if not fits})
        named = [f"{s} on " + ", ".join(f"{self.symbols[j]}{j}" for j in on) for s, on in none]
        return Verdict(
            "network.placeable", Severity.INFO if none else Severity.PASS,
            "states with an atom bonded to lattice atoms that no one place reaches are left out",
            float(len(none)), "recorded, not judged",
            "; ".join(named[:12]) + (f"; {len(named) - 12} more" if len(named) > 12 else ""),
            blind_to="a surface that reconstructs: the lattice atoms are where the slab has them")


def _acceptors(root: NetworkState, cations: set, free: set, parent: str) -> tuple:
    """The elements a precursor's ligand may go to: those of the ``free`` ones among the
    ``cations``, none when all are full, and the ``parent`` element on a surface without
    cations."""
    return tuple(sorted({root.symbols[j] for j in free})) if cations else (parent,)


def _enumerated(slab, root, families, *, framework, fit_sites: bool,
                allow_metal_surface_bonds: bool = False, **given) -> ReactionNetwork:
    """:func:`~.enumeration.enumerate_network`, with ``fit_sites`` of the states whose atoms
    have a place."""
    valid = _Placeable(slab, root, framework, allow_metal_surface_bonds) if fit_sites else None
    network = enumerate_network(root, families, framework=framework, valid=valid,
                                allow_metal_surface_bonds=allow_metal_surface_bonds, **given)
    if valid is not None:
        network.verdicts.append(valid.verdict())
    return network


def _group_surface(slab, group: str, side: str, scale: float, roles=None,
                   reactive_roles=REACTIVE_ROLES):
    """The clean ``slab`` as a network root with ``group`` (``O-H``) groups
    on its ``side``: the root, the framework (everything but the groups'
    terminal atoms on both sides), and on ``side`` the groups' parent atoms,
    their terminal atoms and the framework atoms bonded to the parents (the
    cations of an oxide).

    With ``roles`` the groups are those whose atoms may react, and what may react
    and is no group -- a ligand on the surface, an inhibitor that was opened --
    is not framework either."""
    groups = find_groups(slab, group, side=side, operations=())
    closed = frozenset() if roles is None else roles.protected(reactive_roles)
    groups = [g for g in groups if not closed & {g.parent, g.terminal}]
    if not groups:
        raise ValueError(f"no {group} groups on the {side} of the slab")
    all_terminals = {g.terminal for g in find_groups(slab, group, side="both", operations=())}
    graph = graph_data(slab, scale=scale)
    root = NetworkState.from_graph(graph["symbols"], graph["bonds"], roles=roles)
    framework = (set(root.symbols) - all_terminals) | closed
    loose = set() if roles is None else set(root.symbols) - closed - roles.of(
        AtomRole.REACTIVE_GROUP, AtomRole.SUBSTRATE)
    framework -= loose
    parent_atoms = {g.parent for g in groups}
    cations = {j for a in parent_atoms for j in root.neighbors[a]
               if j in framework and j not in parent_atoms}
    terminals = {g.terminal for g in groups}
    return root, framework, parent_atoms, terminals, cations, loose


def half_reaction_network(slab: Atoms | None, precursor: Atoms | None, *,
                          group: str = "O-H", side: str = "top",
                          families: Iterable | str | None = None,
                          center: int | None = None, max_depth: int = 2, reach: int = 3,
                          max_doses: int = 1, symmetry: bool = True,
                          beam: int | None = None, score: Callable | None = None,
                          max_states: int = 5000, scale: float = BOND_SCALE,
                          fit_sites: bool = True, reach_A: float | None = None,
                          touching: bool = False, displace_groups: bool = False,
                          bimolecular: bool = False,
                          reactive_roles: Iterable = REACTIVE_ROLES,
                          roles: StructureRoles | None = None,
                          options: HalfReactionSettings | None = None) -> ReactionNetwork:
    """The network of ``precursor`` (an ASE ``Atoms``) reacting with the
    ``group`` groups on the ``side`` of ``slab``, to ``max_depth`` steps.

    An organic ``precursor`` (:func:`is_organic`) gets
    :func:`organic_families`; anything else :func:`default_families`.
    ``center`` is the precursor's center index
    (:func:`~srxnkit.geometry.exchange.molecule_center` otherwise).  ``roles`` --
    what the slab's atoms are there for (default: those kept with it,
    :func:`~srxnkit.graphs.roles.read_roles`): inhibitors, spectators and the
    substrate keep their bonds, a cation too unless it is a reactive group.  The other
    keywords are those of :class:`~.network_settings.HalfReactionSettings`,
    which says what each does; given as
    ``options``, they are not given here.  Returns the
    :class:`~srxnkit.networks.ReactionNetwork`; its
    ``verdicts`` start with ``law.atom_balance``.
    """
    opt = settings_from(HalfReactionSettings, options, dict(
        group=group, side=side, families=families, max_depth=max_depth, reach=reach,
        max_doses=max_doses, symmetry=symmetry, beam=beam, score=score,
        max_states=max_states, scale=scale, fit_sites=fit_sites, reach_A=reach_A,
        touching=touching, displace_groups=displace_groups,
        bimolecular=bimolecular, reactive_roles=reactive_roles))
    families = opt.families
    parent_el, terminal_el = (p.strip() for p in opt.group.split("-"))
    roles, perms = roles_and_symmetry(slab, roles, opt.symmetry)
    root, framework, parent_atoms, terminals, cations, loose = _group_surface(
        slab, opt.group, opt.side, opt.scale, roles, opt.reactive_roles)
    free = cations - saturated_cations(root, loose)
    exchanges = (_displaceable(root, framework, parent_atoms, terminals)
                 if opt.displace_groups else {})
    framework = framework.difference(*exchanges.values())
    reactive = parent_atoms | terminals | free | loose | set(exchanges)
    k = int(molecule_center(precursor, center))
    molecule = Molecule.from_graph(graph_data(precursor, scale=opt.scale), k)
    if families == BOND_CHANGE:
        families = _bond_changes([molecule], reach=opt.reach, max_doses=opt.max_doses,
                                 bimolecular=opt.bimolecular)
    elif families is None and is_organic(precursor):
        families = organic_families(molecule, parent=parent_el, terminal=terminal_el,
                                    reach=opt.reach, max_doses=opt.max_doses)
    elif families is None:
        acceptors = _acceptors(root, cations, free, parent_el)
        families = default_families(molecule, parent=parent_el, terminal=terminal_el,
                                    acceptors=acceptors, reach=opt.reach,
                                    max_doses=opt.max_doses)
    _only_for_bond_changes(families, touching=opt.touching, displace_groups=opt.displace_groups)
    near = [] if opt.reach_A is None else proximity_pairs(slab, parent_atoms, opt.reach_A)
    touch = (touching_atoms(slab, root, parent_atoms | terminals | loose)
             if opt.touching else None)
    return _enumerated(slab, root, families, framework=framework, fit_sites=opt.fit_sites,
                       permutations=perms, reactive=reactive,
                       max_depth=opt.max_depth, beam=opt.beam, score=opt.score,
                       max_states=opt.max_states, proximity=near, touching_atoms=touch,
                       exchanges=exchanges,
                       reactive_roles=opt.reactive_roles)


def surface_ligands(slab: Atoms, center: str, *, side: str = "top", max_atoms: int = 15,
                    scale: float = BOND_SCALE) -> dict:
    """``{center id: [ligand atom ids, ...]}``: the small pieces bonded to the
    ``center`` atoms on the ``side`` of the slab -- what is left on the
    surface by the first half-reaction (a methyl, an amide, a chloride).

    A piece is what a neighbor of the center reaches without passing through
    an atom of the center's element; pieces of more than ``max_atoms`` atoms
    are the slab itself and are not ligands."""
    g = graph_data(slab, scale=scale)
    st = NetworkState.from_graph(g["symbols"], g["bonds"])
    z = slab.get_positions()[:, 2]
    zc = [z[i] for i, s in st.atoms if s == center]
    if not zc:
        return {}
    mid = 0.5 * (min(zc) + max(zc))        # between the center element's faces
    centers = {i for i, s in st.atoms if s == center}
    out = {}
    for m in sorted(centers):
        if (side == "top" and z[m] <= mid) or (side == "bottom" and z[m] >= mid):
            continue
        reached = [reached_atoms(b, st.neighbors, blocked=centers)
                   for b in sorted(st.neighbors[m] - centers)]
        pieces = [sorted(piece) for piece in reached if len(piece) <= max_atoms]
        if pieces:
            out[m] = pieces
    return out


def _ligands_by_role(slab, center: str, roles, reactive_roles, scale: float) -> dict:
    """:func:`surface_ligands` of the atoms that ``roles`` call ligands (or
    inhibitors, when they may react), whatever their size."""
    g = graph_data(slab, scale=scale)
    st = NetworkState.from_graph(g["symbols"], g["bonds"])
    closed = roles.protected(reactive_roles)
    held = roles.of(AtomRole.LIGAND, AtomRole.INHIBITOR, AtomRole.SPECTATOR) - closed
    out: dict = {}
    for piece in connected_pieces(held, g["bonds"]):
        for m in {j for i in piece for j in st.neighbors[i]} - held - closed:
            if st.symbols[m] == center:
                out.setdefault(m, []).append(piece)
    return dict(sorted(out.items()))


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


def coreactant_network(slab: Atoms | None, coreactant: Atoms | None, *,
                       center: str = "Al", side: str = "top",
                       families: Iterable | str | None = None, max_depth: int = 2,
                       reach: int = 2, max_doses: int = 1, symmetry: bool = True,
                       beam: int | None = None, score: Callable | None = None,
                       max_states: int = 5000, scale: float = BOND_SCALE,
                       fit_sites: bool = True, reach_A: float | None = None,
                       touching: bool = False, bimolecular: bool = False,
                       reactive_roles: Iterable = REACTIVE_ROLES,
                       roles: StructureRoles | None = None,
                       options: CoreactantSettings | None = None) -> ReactionNetwork:
    """The network of ``coreactant`` (ASE ``Atoms``, H2O) on a slab whose
    ``center`` atoms carry ligands (:func:`surface_ligands`) and have a free
    site, or one that a ligand leaves (:func:`saturated_cations`): framework = the
    slab without the ligands, reactive = the ligand-bearing centers and their
    ligands.  ``roles`` -- what the slab's atoms are there for (default: those
    kept with it): the ligands are then the atoms called so and any other that
    may react, on whichever side and of whatever size, and their centers what
    they are bonded to, the substrate excepted.  Without roles, a ligand between two
    centers counts as part of the lattice.  The keywords are those of
    :class:`~.network_settings.CoreactantSettings`, which says what each does; given as
    ``options``, they are not given here."""
    opt = settings_from(CoreactantSettings, options, dict(
        center=center, side=side, families=families, max_depth=max_depth, reach=reach,
        max_doses=max_doses, symmetry=symmetry, beam=beam, score=score,
        max_states=max_states, scale=scale, fit_sites=fit_sites, reach_A=reach_A,
        touching=touching,
        bimolecular=bimolecular, reactive_roles=reactive_roles))
    families = opt.families
    roles, perms = roles_and_symmetry(slab, roles, opt.symmetry)
    ligands = (surface_ligands(slab, opt.center, side=opt.side, scale=opt.scale)
               if roles is None else
               _ligands_by_role(slab, opt.center, roles, opt.reactive_roles, opt.scale))
    g = graph_data(slab, scale=opt.scale)
    root = NetworkState.from_graph(g["symbols"], g["bonds"], roles=roles)
    full = saturated_cations(root, _leaving(root, ligands) if roles is None else
                             {i for pieces in ligands.values() for p in pieces for i in p})
    ligands = {m: pieces for m, pieces in ligands.items() if m not in full}
    if not ligands:
        raise ValueError(f"no ligands on the {opt.center} atoms of the {opt.side} side that "
                         "have a free site")
    mobile = {i for pieces in ligands.values() for piece in pieces for i in piece}
    framework = set(root.symbols) - mobile
    reactive = set(ligands) | mobile
    k = int(molecule_center(coreactant))
    molecule = Molecule.from_graph(graph_data(coreactant, scale=opt.scale), k)
    if families == BOND_CHANGE:
        families = _bond_changes([molecule], reach=opt.reach, max_doses=opt.max_doses,
                                 bimolecular=opt.bimolecular)
    elif families is None:
        families = coreactant_families(molecule, center=opt.center, reach=opt.reach,
                                       max_doses=opt.max_doses)
    _only_for_bond_changes(families, touching=opt.touching)
    near = [] if opt.reach_A is None else proximity_pairs(slab, ligands, opt.reach_A)
    touch = touching_atoms(slab, root, mobile) if opt.touching else None
    return _enumerated(slab, root, families, framework=framework, fit_sites=opt.fit_sites,
                       permutations=perms, reactive=reactive,
                       max_depth=opt.max_depth, beam=opt.beam, score=opt.score,
                       max_states=opt.max_states, proximity=near, touching_atoms=touch,
                       reactive_roles=opt.reactive_roles)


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


def coadsorbed_network(slab: Atoms | None, molecules: Sequence[Atoms] | None, *,
                       group: str = "O-H", side: str = "top",
                       families: Iterable | str | None = None,
                       centers: Iterable[int] | None = None, max_depth: int = 3,
                       reach: int = 4, max_doses: int | dict = 1, symmetry: bool = True,
                       beam: int | None = None, score: Callable | None = None,
                       max_states: int = 5000, scale: float = BOND_SCALE,
                       fit_sites: bool = True, reach_A: float | None = 4.0,
                       touching: bool = False, displace_groups: bool = False,
                       include_decomposition: bool = True,
                       include_coadsorbate_reactions: bool = True,
                       allow_radicals: bool = False,
                       allow_metal_surface_bonds: bool = False,
                       verify_keys: bool = False, bimolecular: bool = False,
                       reactive_roles: Iterable = REACTIVE_ROLES,
                       roles: StructureRoles | None = None,
                       options: CoadsorptionSettings | None = None) -> ReactionNetwork:
    """Reaction network of multiple gas ``molecules`` (sequence of ASE
    ``Atoms``: e.g. precursor + inhibitor or precursor + co-reactant)
    co-adsorbing on ``slab``'s ``group`` sites, decomposing on the surface,
    and reacting with neighboring adsorbates across ``reach_A`` angstrom.

    Enforces closed-shell gas release (unless ``allow_radicals=True``),
    protects slab framework-framework bonds, and traverses hydrogen-bond
    contacts plus spatial ``proximity_pairs`` so physisorbed neighbors are
    reachable for Langmuir-Hinshelwood steps.  With :data:`BOND_CHANGE`
    there are no hydrogen bonds, which change no bond.  ``centers`` are the
    molecules' center indices, ``roles`` what the slab's atoms are there for, as in
    :func:`half_reaction_network`.  The other keywords are those of
    :class:`~.network_settings.CoadsorptionSettings`, which says what each does; given as
    ``options``, they are not given here.
    """
    opt = settings_from(CoadsorptionSettings, options, dict(
        group=group, side=side, families=families, max_depth=max_depth, reach=reach,
        max_doses=max_doses, symmetry=symmetry, beam=beam, score=score,
        max_states=max_states, scale=scale, fit_sites=fit_sites, reach_A=reach_A,
        touching=touching, displace_groups=displace_groups,
        include_decomposition=include_decomposition,
        include_coadsorbate_reactions=include_coadsorbate_reactions,
        allow_radicals=allow_radicals,
        allow_metal_surface_bonds=allow_metal_surface_bonds, verify_keys=verify_keys,
        bimolecular=bimolecular, reactive_roles=reactive_roles))
    families = opt.families
    mols_in = list(molecules)
    if not mols_in:
        raise ValueError("give at least one molecule")
    parent_el, terminal_el = (p.strip() for p in opt.group.split("-"))
    roles, perms = roles_and_symmetry(slab, roles, opt.symmetry)
    root, framework, parent_atoms, terminals, cations, loose = _group_surface(
        slab, opt.group, opt.side, opt.scale, roles, opt.reactive_roles)
    free = cations - saturated_cations(root, loose)
    exchanges = (_displaceable(root, framework, parent_atoms, terminals)
                 if opt.displace_groups else {})
    framework = framework.difference(*exchanges.values())
    reactive = parent_atoms | terminals | free | loose | set(exchanges)
    mols = []
    for idx, m in enumerate(mols_in):
        c_arg = None if centers is None else centers[idx]
        k = int(molecule_center(m, c_arg))
        mols.append(Molecule.from_graph(graph_data(m, scale=opt.scale), k))
    if families == BOND_CHANGE:
        families = _bond_changes(mols, reach=opt.reach, max_doses=opt.max_doses,
                                 bimolecular=opt.bimolecular,
                                 allow_radicals=opt.allow_radicals)
    elif families is None:
        acceptors = _acceptors(root, cations, free, parent_el)
        families = coadsorbed_families(
            mols, parent=parent_el, terminal=terminal_el, acceptors=acceptors,
            reach=opt.reach, max_doses=opt.max_doses,
            include_decomposition=opt.include_decomposition,
            include_coadsorbate_reactions=opt.include_coadsorbate_reactions,
            allow_radicals=opt.allow_radicals)
    _only_for_bond_changes(families, touching=opt.touching, displace_groups=opt.displace_groups)
    near = [] if opt.reach_A is None else proximity_pairs(slab, parent_atoms, opt.reach_A)
    touch = (touching_atoms(slab, root, parent_atoms | terminals | loose)
             if opt.touching else None)
    return _enumerated(slab, root, families, framework=framework, fit_sites=opt.fit_sites,
                       permutations=perms, reactive=reactive,
                       max_depth=opt.max_depth, beam=opt.beam, score=opt.score,
                       max_states=opt.max_states, proximity=near, touching_atoms=touch,
                       exchanges=exchanges,
                       reactive_roles=opt.reactive_roles,
                       verify_keys=opt.verify_keys,
                       closed_shell_release=not opt.allow_radicals,
                       allow_metal_surface_bonds=opt.allow_metal_surface_bonds)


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


def gas_phase_network(*molecules, families: Iterable | str | None = None,
                      max_depth: int = 2, reach: int = 3, beam: int | None = None,
                      score: Callable | None = None, max_states: int = 5000,
                      scale: float = BOND_SCALE, verify_keys: bool = False,
                      allow_radicals: bool = False, self_bimolecular: bool = False,
                      bimolecular: bool | None = None,
                      divalent: tuple = ()) -> ReactionNetwork:
    """The gas-phase network of ``molecules`` (ASE ``Atoms``), alone or
    together: bond graphs from the structures, :func:`gas_families` unless
    ``families`` is given, ``max_depth`` steps.  With ``self_bimolecular=True``
    and a single reactant, two copies are placed side by side so dimerization
    and ligand scrambling are included.  With ``allow_radicals=True``,
    monoradical homolysis channels are enabled.  ``bimolecular`` -- separate
    molecules react with each other; ``None``: when there are several.
    ``divalent`` -- elements that may keep a lone pair and two bonds: with
    ``("Si",)`` silylenes are states, without which silane has no reaction.
    ``families`` may be :data:`BOND_CHANGE`.  States' products are
    :func:`~srxnkit.reactions.molecules_of`."""
    if not molecules:
        raise ValueError("give at least one molecule")
    if self_bimolecular and len(molecules) == 1:
        molecules = (molecules[0], molecules[0])
    mols = [Molecule.from_graph(graph_data(m, scale=scale), 0) for m in molecules]
    if bimolecular is None:
        bimolecular = len(mols) > 1
    if families == BOND_CHANGE:
        families = _bond_changes(reach=reach, bimolecular=bimolecular,
                                 allow_radicals=allow_radicals, divalent=divalent)
    elif families is None:
        families = gas_families(reach=reach, bimolecular=bimolecular,
                                allow_radicals=allow_radicals, divalent=divalent)
    return enumerate_gas_network(mols, families, max_depth=max_depth, beam=beam,
                                 score=score, max_states=max_states,
                                 verify_keys=verify_keys,
                                 allow_radicals=allow_radicals, divalent=divalent)
