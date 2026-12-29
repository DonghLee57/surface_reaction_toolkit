"""Reaction families on a surface: each a move from one state to the states it
reaches -- adsorption, exchange, hydrogen transfer, hydrogen-bonded adsorption."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..graphs.bonds import reached_atoms
from ..graphs.elements import HYDROGEN_BOND_ELEMENTS, STANDARD_VALENCE, is_metal
from .states import (
    Molecule,
    MoveContext,
    NetworkState,
    closed_shell,
    doses_taken,
    hill_formula,
    release,
    removable_ligands,
    with_molecule_added,
    with_new_bonds,
)
from .valence import slipped_donors

__all__ = [
    "ContactExchange",
    "DissociativeAdsorption",
    "HapticityChange",
    "HydrogenBondAdsorption",
    "HydrogenTransfer",
    "LigandExchange",
    "MolecularAdsorption",
    "OxygenTransfer",
]


@dataclass(frozen=True)
class MolecularAdsorption:
    """``X(g) + A* -> X-A*``: the molecule's center bonds to an atom of one of
    the ``parent_elements`` (the Lewis adduct of a precursor on a hydroxyl's
    oxygen).  At most ``max_doses`` molecules per cell."""

    molecule: Molecule
    parent_elements: tuple = ("O",)
    max_doses: int = 1
    name: str = "molecular_adsorption"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have the molecule bonded to a surface atom, whole."""
        if doses_taken(state, self.molecule) >= self.max_doses:
            return
        atoms, bonds, ids = with_molecule_added(state, self.molecule)
        m = ids[self.molecule.center]
        for a, s in state.atoms:
            if s not in self.parent_elements or not ctx.may_react(a):
                continue
            new = state.edit(add_atoms=atoms, form=bonds + [(m, a)],
                             gas={self.molecule.species: -1})
            if ctx.valence_ok(new, (m, a)):
                yield f"{self.molecule.formula}(g) + {s}* -> adduct", new


@dataclass(frozen=True)
class DissociativeAdsorption:
    """``M-L(g) + A* + B* -> M-A*, L-B*``: the molecule splits the bond of its
    center to one ligand (all of it, for a pi system such as a cyclopentadienyl) across a surface pair -- the center on a ``parent_elements`` atom, the
    ligand's binding atom on an ``acceptors`` atom within ``reach`` bonds of
    it."""

    molecule: Molecule
    parent_elements: tuple = ("O",)
    acceptors: tuple = ("O",)
    reach: int = 2
    max_doses: int = 1
    name: str = "dissociative_adsorption"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have the molecule split over its center and a surface atom."""
        if doses_taken(state, self.molecule) >= self.max_doses:
            return
        c = self.molecule.center
        for b, piece in ((b, piece) for start, piece in self.molecule.ligands()
                         for b in sorted(self.molecule.donors(start))):
            atoms, bonds, ids = with_molecule_added(
                state, self.molecule, broken=[(c, k) for k in self.molecule.donors(b)])
            m, lb = ids[c], ids[b]
            lig = hill_formula(self.molecule.symbols[k] for k in piece)
            for a, s in state.atoms:
                if s not in self.parent_elements or not ctx.may_react(a):
                    continue
                for x, d in sorted(ctx.distances(state, a, self.reach).items()):
                    if (d == 0 or state.symbols[x] not in self.acceptors
                            or not ctx.may_react(x)):
                        continue
                    new = state.edit(add_atoms=atoms,
                                     form=bonds + [(m, a), (lb, x)],
                                     gas={self.molecule.species: -1})
                    if ctx.valence_ok(new, (m, a, lb, x)):
                        yield (f"{self.molecule.formula}(g) -> M-{s}* + "
                               f"{lig}-{state.symbols[x]}*"), new


@dataclass(frozen=True)
class LigandExchange:
    """``M-L + A-T -> M-A + L-T(g)``: a ligand ``L`` of an adsorbed center
    (element in ``centers``) takes the ``terminal`` atom of a group ``A-T``
    whose parent (element in ``parent_elements``) is within ``reach`` bonds of the
    center; the center bonds to the parent.  With ``require_release`` only
    moves that send a by-product to the gas are kept -- the exchange of
    thermal ALD; without it, a ligand that stays bound elsewhere is allowed.
    A by-product must be closed shell, as for every release
    (``enumerate_network(closed_shell_release=...)``): an imido ligand needs
    a proton first (:class:`HydrogenTransfer` with ``unsaturated_only``)."""

    centers: tuple
    terminal: str = "H"
    parent_elements: tuple = ("O",)
    reach: int = 3
    require_release: bool = True
    name: str = "ligand_exchange"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have a ligand handed to another group and that group taken."""
        fw = ctx.framework
        for m, s in state.atoms:
            if s not in self.centers or not ctx.may_react(m):
                continue
            near = ctx.distances(state, m, self.reach)
            for b, piece in removable_ligands(state, m, fw):
                for a, d in sorted(near.items()):
                    if (d == 0 or state.symbols[a] not in self.parent_elements
                            or a in piece or not ctx.may_react(a)):
                        continue
                    for t in sorted(state.neighbors[a]):
                        if (state.symbols[t] != self.terminal or t in piece
                                or t == m or not ctx.may_react(t)):
                            continue
                        form = [(b, t)] + ([] if a in state.neighbors[m] else [(m, a)])
                        new = with_new_bonds(
                            state, m, [b], break_=[(a, t)], form=form,
                            untouch=[(t, c) for c in state.contact_neighbors[t]])
                        if not ctx.valence_ok(new, (m, a, b, t)):
                            continue
                        if (self.require_release
                                and release(new, fw).ledger == state.ledger):
                            continue
                        lig = hill_formula(state.symbols[k] for k in piece)
                        yield (f"{s}-{lig} + {state.symbols[a]}-{self.terminal} -> "
                               f"{s}-{state.symbols[a]} + {lig}{self.terminal}"), new


@dataclass(frozen=True)
class OxygenTransfer:
    """``A-B + O3(g) -> A-O-B + O2(g)``: an oxidant leaves one oxygen in a
    bond of an adsorbate and goes on without it.  ``molecule`` -- any with an
    end oxygen that is closed shell without it: O3, N2O.  ``bonds`` -- the
    pairs of elements it goes between, ``"M"`` for any metal.

    One move for what takes a few steps with the oxidant on the surface
    (``M-CH3 + O3 -> M-O-O-O-CH3 -> M-O-CH3 + O2``); these are found by
    :class:`~.bond_changes.BondChange`.  Bonds inside the framework and those
    of a pi system to its metal are left alone."""

    molecule: Molecule
    bonds: tuple = (("M", "C"), ("M", "N"), ("M", "H"), ("C", "H"))
    max_doses: int = 1
    name: str = "oxygen_transfer"

    def __post_init__(self):
        if not self.gives():
            raise ValueError(f"{self.molecule.formula} has no end oxygen that it can "
                             "give and stay closed shell")

    def gives(self) -> list:
        """The end oxygens without which the molecule is closed shell."""
        symbols, bonds = self.molecule.symbols, self.molecule.bonds
        out = []
        for o in sorted(symbols):
            if symbols[o] != "O" or len(self.molecule.neighbors[o]) != 1:
                continue
            rest = {i: s for i, s in symbols.items() if i != o}
            if closed_shell(NetworkState.from_graph(rest, [b for b in bonds if o not in b]),
                            rest):
                out.append(o)
        return out

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have an oxygen handed on."""
        if doses_taken(state, self.molecule) >= self.max_doses:
            return
        wanted = {frozenset(pair) for pair in self.bonds}
        sym, first = state.symbols, self.gives()[0]       # equal ends are one way
        (held,) = self.molecule.neighbors[first]
        atoms, bonds, ids = with_molecule_added(state, self.molecule, broken=[(first, held)])
        o = ids[first]

        def kind(i):
            return "M" if is_metal(sym[i]) else sym[i]

        for i, j in sorted(state.bonds):
            if (frozenset((kind(i), kind(j))) not in wanted or not ctx.may_break(i, j)
                    or not (ctx.may_react(i) and ctx.may_react(j))):
                continue
            if any(is_metal(sym[m]) and len(state.donors(m, x)) > 1
                   for m, x in ((i, j), (j, i))):
                continue
            new = state.edit(add_atoms=atoms, break_=[(i, j)],
                             form=bonds + [(i, o), (j, o)],
                             gas={self.molecule.species: -1})
            if ctx.valence_ok(new, (i, j, o)):
                a, b = sorted((i, j), key=lambda k: (not is_metal(sym[k]), sym[k]))
                yield (f"{sym[a]}-{sym[b]} + {self.molecule.formula}(g) -> "
                       f"{sym[a]}-O-{sym[b]}"), new


@dataclass(frozen=True)
class HapticityChange:
    """``M(eta-n L) -> M(eta-m L)`` and back: a pi system slips on the
    metal (element in ``centers``; any metal of the adsorbate when empty) by
    electron pairs (:func:`~.states.slipped_donors`): a cyclopentadienyl
    between eta-5, eta-3 and eta-1, an allyl between eta-3 and eta-1.  Eta-5
    to eta-1 is a move of its own, since eta-3 is often no minimum.  An
    arene or alkene lets go of its last pair by :class:`~.gas_families.Dissociation`."""

    centers: tuple = ()
    elements: tuple = ("C",)
    name: str = "hapticity_change"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have a ring ligand holding on by more or fewer atoms."""
        for m, s in state.atoms:
            if (not is_metal(s) or (self.centers and s not in self.centers)
                    or m in ctx.framework or not ctx.may_react(m)):
                continue
            for held in sorted({state.donors(m, x) for x in state.neighbors[m]
                                if state.symbols[x] in self.elements}, key=sorted):
                for group in slipped_donors(m, min(held), state.symbols,
                                            state.neighbors, elements=self.elements):
                    if not all(ctx.may_react(i) for i in group ^ held):
                        continue
                    new = state.edit(break_=[(m, i) for i in held - group],
                                     form=[(m, i) for i in group - held])
                    if ctx.valence_ok(new, group | {m}):
                        yield f"{s}: eta-{len(held)} -> eta-{len(group)}", new


@dataclass(frozen=True)
class HydrogenTransfer:
    """``D-T + X -> D + T-X``: the ``element`` atom (a proton, by default)
    moves from a donor (element in ``donors``) to an acceptor (element in
    ``acceptors``) within ``reach`` bonds of the donor.  An acceptor whose
    bonds to non-metals already fill its valence takes none: a water on a
    metal does not become H3O.  Nor does an adsorbate lose one that leaves it
    with an unpaired electron: C-O-H keeps its proton unless the O is on a
    metal or gets a double bond."""

    element: str = "H"
    donors: tuple = ("O",)
    acceptors: tuple = ("O",)
    reach: int = 3
    #: only onto acceptors with fewer bonds than their standard valence (the
    #: nitrogen of an imido ligand, M=N-R) -- protonation, not over-protonation
    unsaturated_only: bool = False
    #: only where the donor, the acceptor or the hydrogen came from the gas, or the donor or
    #: acceptor is bonded, by a hydrogen bond too, to an atom that did: not between two groups of the bare surface
    adsorbate_only: bool = False
    name: str = "hydrogen_transfer"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have a hydrogen handed from donor to acceptor."""
        for t, s in state.atoms:
            if s != self.element or not ctx.may_react(t):
                continue
            for dn in sorted(state.neighbors[t]):
                if state.symbols[dn] not in self.donors or not ctx.may_react(dn):
                    continue
                for x, d in sorted(ctx.distances(state, dn, self.reach).items()):
                    if (d == 0 or x == t or state.symbols[x] not in self.acceptors
                            or x in state.neighbors[t] or not ctx.may_react(x)):
                        continue
                    valence = STANDARD_VALENCE.get(state.symbols[x], 0)
                    held = state.neighbors[x]
                    if self.unsaturated_only and len(held) >= valence:
                        continue
                    if self.adsorbate_only and ctx.root_ids.issuperset(
                            {t, dn, x} | state.neighbors[dn] | held
                            | {c for i in (t, dn, x) for c in state.contact_neighbors[i]}):
                        continue
                    if valence and valence <= sum(
                            state.symbols[k] in STANDARD_VALENCE for k in held - {t}):
                        continue
                    new = state.edit(break_=[(dn, t)], form=[(x, t)],
                                     untouch=[(t, c) for c in state.contact_neighbors[t]])
                    if ctx.valence_ok(new, (x, t)) and self._stays_closed(state, new, dn, ctx):
                        yield (f"{s} {state.symbols[dn]} -> "
                               f"{state.symbols[x]}"), new


    @staticmethod
    def _stays_closed(state, new, donor, ctx) -> bool:
        """Whether the molecule or ligand of ``donor`` is closed shell in
        ``new`` if it was; one with framework atoms is part of the surface."""
        def ligand(of):
            metals = {i for i, s in of.atoms if is_metal(s)}
            return reached_atoms(donor, of.neighbors, blocked=metals)

        after = set(ligand(new))
        return bool(after & ctx.framework) or closed_shell(new, after) or not closed_shell(
            state, ligand(state))


def _bonded_h_of(state: NetworkState, i: int) -> bool:
    return (state.symbols[i] == "H" and len(state.neighbors[i]) == 1
            and state.symbols[next(iter(state.neighbors[i]))] in HYDROGEN_BOND_ELEMENTS)


@dataclass(frozen=True)
class HydrogenBondAdsorption:
    """``X(g) + D-H*  ->  X...H-D*``: physisorption by a hydrogen bond --
    an acceptor atom of the molecule (element in ``acceptors``: the oxygen of
    an ether or alcohol, the nitrogen of an amine) on the H of a surface group
    whose parent is in ``donors``; and, with ``donate``, an H of the molecule
    bonded to N/O/F on a surface atom of ``donors`` (an alcohol's O-H on a
    surface oxygen).  The bond graph does not change; a contact is added.
    One contact per surface H and per molecule."""

    molecule: Molecule
    donors: tuple = ("O",)
    acceptors: tuple = HYDROGEN_BOND_ELEMENTS
    donate: bool = True
    max_doses: int = 1
    name: str = "hydrogen_bond_adsorption"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have the molecule held by a hydrogen bond."""
        if doses_taken(state, self.molecule) >= self.max_doses:
            return
        atoms, bonds, ids = with_molecule_added(state, self.molecule)
        mol = _molecule_view(self.molecule)
        acc = [ids[k] for k, s in self.molecule.symbols.items()
               if s in self.acceptors and len(mol.neighbors[k]) < 4]
        hyd = [ids[k] for k in self.molecule.symbols if _bonded_h_of(mol, k)]
        cn = state.contact_neighbors
        for h, s in state.atoms:
            if (s != "H" or cn[h] or not ctx.may_react(h)
                    or not state.neighbors[h]
                    or not all(state.symbols[d] in self.donors
                               for d in state.neighbors[h])):
                continue
            for a in acc:
                yield (f"{self.molecule.formula}(g) + H* -> "
                       f"{atoms[a]}...H (physisorbed)"), \
                    state.edit(add_atoms=atoms, form=bonds, touch=[(a, h)],
                               gas={self.molecule.species: -1})
        if not self.donate:
            return
        for o, s in state.atoms:
            if s not in self.donors or cn[o] or not ctx.may_react(o):
                continue
            if any(state.symbols[n] == "H" for n in state.neighbors[o]):
                continue          # a hydroxyl's O: its own H points away
            for h in hyd:
                yield (f"{self.molecule.formula}(g) + {s}* -> "
                       f"H...{s} (physisorbed)"), \
                    state.edit(add_atoms=atoms, form=bonds, touch=[(h, o)],
                               gas={self.molecule.species: -1})


def _molecule_view(molecule: Molecule) -> NetworkState:
    return NetworkState.from_graph(molecule.symbols, molecule.bonds)


@dataclass(frozen=True)
class ContactExchange:
    """``R-A...H-D*  ->  R-D* + A-H``: across a hydrogen bond, the proton
    goes to the acceptor ``A`` and the acceptor's bond to an atom ``R``
    (element in ``groups``) is handed to the donor's parent ``D`` (element in
    ``donors``): the ether cleavage ``Si-OH + R-O-Me -> Si-O-R + HOMe``, the
    alcohol condensation ``Si-OH + R-OH -> Si-O-R + H2O``, the
    transamination of an amine.  What leaves must be closed shell."""

    donors: tuple = ("O",)
    groups: tuple = ("C", "Si")
    name: str = "contact_exchange"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every way to have the exchange of a molecule held by a contact."""
        fw = ctx.framework
        sym, nb = state.symbols, state.neighbors
        for a, h in sorted(state.contacts):
            if sym[a] == "H":
                a, h = h, a
            if sym[h] != "H" or len(nb[h]) != 1:
                continue
            (d,) = nb[h]
            if sym[d] not in self.donors or not ctx.may_react(d) or not ctx.may_react(h):
                continue
            for r in sorted(nb[a]):
                if sym[r] not in self.groups or not ctx.may_react(r):
                    continue
                new = state.edit(break_=[(d, h), (a, r)], form=[(a, h), (r, d)],
                                 untouch=[(a, h)])
                if not ctx.valence_ok(new, (a, h, r, d)):
                    continue
                if release(new, fw).ledger == state.ledger:
                    continue
                left = hill_formula(sym[k] for k in covalent_piece(new, a))
                yield (f"{sym[r]}-{sym[a]}...H-{sym[d]} -> {sym[r]}-{sym[d]}* "
                       f"+ {left}"), new


def covalent_piece(state: NetworkState, i: int) -> set:
    """The atoms joined to ``i`` by bonds, itself included."""
    for piece in state.components():
        if i in piece:
            return piece
    return {i}
