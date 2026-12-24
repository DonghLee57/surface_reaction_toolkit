"""Gas-phase reaction families and the network of molecules they generate."""

from __future__ import annotations

from dataclasses import dataclass

from ..graphs.elements import STANDARD_VALENCE, is_metal
from .families import covalent_piece
from .graph import ReactionNetwork, enumerate_network
from .states import (
    MoveContext,
    NetworkState,
    closed_shell,
    hill_formula,
    radical_shell,
    with_new_bonds,
)

__all__ = [
    "Addition12",
    "AlphaTransfer",
    "Association",
    "BondMetathesis",
    "Dissociation",
    "Elimination12",
    "Homolysis",
    "OxidativeAddition",
    "ReductiveElimination",
    "SixCenterElimination",
    "enumerate_gas_network",
    "gas_valid",
    "radical_valid",
]


# ---------------------------------------------------------------------------
# gas-phase families


def _metal_ok(symbol: str, centers: tuple) -> bool:
    return (symbol in centers) if centers else is_metal(symbol)


def _component_of(state: NetworkState) -> dict:
    out = {}
    for n, piece in enumerate(state.components()):
        for i in piece:
            out[i] = n
    return out


def _center_ok(atom_id: int, symbol: str, centers: tuple,
               adsorbate_only: bool, ctx: MoveContext) -> bool:
    if not _metal_ok(symbol, centers) or not ctx.may_react(atom_id):
        return False
    return not (adsorbate_only and atom_id in ctx.framework)


def _untouch_of(state: NetworkState, *atom_ids: int) -> list:
    cn = state.contact_neighbors
    return [(i, c) for i in atom_ids for c in cn[i]]


@dataclass(frozen=True)
class Association:
    """``M + :D -> M<-D``: a metal atom (element in ``centers``; any metal when
    empty) takes a saturated donor atom (element in ``donors``, at its full
    valence: an ether or amine) -- either from another molecule (Lewis adduct)
    or, with ``chelate``, from the same component at graph distance within
    ``chelate_range`` (4- to 6-membered chelate ring, e.g. kappa2-DME or
    kappa2-TMEDA, or a co-adsorbed donor within reach on a surface).  Set
    ``adsorbate_only=True`` on a surface so slab metals in ``framework`` are
    not treated as adsorbate centers."""

    centers: tuple = ()
    donors: tuple = ("O", "N")
    chelate: bool = True
    chelate_range: tuple = (3, 5)
    adsorbate_only: bool = False
    name: str = "association"

    def moves(self, state: NetworkState, ctx: MoveContext):
        comp, sym, nb = _component_of(state), state.symbols, state.neighbors
        lo, hi = self.chelate_range
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            dist = ctx.distances(state, m, hi) if self.chelate else {}
            for d, sd in state.atoms:
                if (sd not in self.donors or not ctx.may_react(d)
                        or (self.adsorbate_only and d in ctx.framework)
                        or len(nb[d]) != STANDARD_VALENCE.get(sd, -1)
                        or any(is_metal(sym[j]) for j in nb[d])):
                    continue
                if comp[d] == comp[m]:
                    if not self.chelate or not (lo <= dist.get(d, 0) <= hi):
                        continue
                    new = state.edit(form=[(m, d)])
                    if ctx.valence_ok(new, (m, d)):
                        yield f"{s} + {sd} -> {s}<-{sd} (chelate)", new
                else:
                    new = state.edit(form=[(m, d)])
                    if ctx.valence_ok(new, (m, d)):
                        yield f"{s} + {sd} -> {s}<-{sd}", new


@dataclass(frozen=True)
class Dissociation:
    """``M-X -> M + X``: a bond of a metal atom breaks, releasing a
    closed-shell molecule (an adduct falls apart, a coordinated amine or imine
    leaves) or, with ``dechelate``, opening one dative arm of a chelated
    neutral donor (``kappa2 -> kappa1``: ``X`` exceeds its standard valence,
    so breaking ``M-X`` restores it to closed-shell valence).  A pi system
    (an alkene, a diene, an arene) leaves with all its bonds.  A radical (an
    amide or imido group torn off) is never made."""

    centers: tuple = ()
    dechelate: bool = True
    adsorbate_only: bool = False
    name: str = "dissociation"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            for x in sorted(nb[m]):
                sx = sym[x]
                if is_metal(sx) or not ctx.may_react(x) or not ctx.may_break(m, x):
                    continue
                held = state.donors(m, x)
                if x != min(held):
                    continue
                new = state.edit(break_=[(m, k) for k in held])
                piece = covalent_piece(new, x)
                if m in piece:
                    if (self.dechelate and sx in STANDARD_VALENCE
                            and (len(held) > 1 or len(nb[x]) > STANDARD_VALENCE[sx])
                            and closed_shell(new, piece)):
                        yield f"{s}<-{sx} -> {s} + {sx} (dechelate)", new
                    continue
                if not closed_shell(new, piece):
                    continue
                yield (f"{s}-{sx} -> {s} + "
                       f"{hill_formula(sym[k] for k in piece)}"), new


@dataclass(frozen=True)
class BondMetathesis:
    """``M-B + C-D -> M-D + C-B``: sigma-bond metathesis through a four-center
    transition state.  ``M`` a metal (``centers``), ``C`` an atom of
    ``migrating`` (H: protonolysis of an amide by an X-H bond,
    cyclometalation), and a carbon only from a bond to an ``alkyl_from``
    atom (the alkyl of an ether: ``M-NMe2 + R-O-Me -> M-OR + Me-NMe2``).
    When ``D`` is already bonded to ``M`` -- the donor of an adduct
    (``Cl4Ti<-OH2 -> Cl3Ti-OH + HCl``), an amine next to an amide (alpha-H
    abstraction to an imido) -- the M-D bond stays and only C-B forms.
    ``C-D`` in the same
    molecule within ``reach`` steps of ``M`` (cyclometalation, ligand-ligand
    H transfer, or Langmuir-Hinshelwood on a surface), or, with
    ``bimolecular``, in another molecule.  Bond counts are unchanged, so
    closed shells stay closed.  A pi system takes the new atom at any of its
    atoms and leaves the metal when that closes its shell (a
    cyclopentadienyl as cyclopentadiene); its own C-H bonds are not taken."""

    centers: tuple = ()
    migrating: tuple = ("H",)
    reach: int = 3
    bimolecular: bool = True
    alkyl_from: tuple = ("O",)
    adsorbate_only: bool = False
    name: str = "bond_metathesis"

    def moves(self, state: NetworkState, ctx: MoveContext):
        comp, sym, nb = _component_of(state), state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            near = ctx.distances(state, m, self.reach)
            for c, sc in state.atoms:
                if sc not in self.migrating or c == m or not ctx.may_react(c):
                    continue
                same = comp[c] == comp[m]
                if (same and c not in near) or (not same and not self.bimolecular):
                    continue
                for d in sorted(nb[c]):
                    if (d == m or not ctx.may_react(d) or is_metal(sym[d])
                            or not ctx.may_break(c, d)):
                        continue
                    if sc != "H" and sym[d] not in self.alkyl_from:
                        continue
                    bonded = d in nb[m]          # D already on M: adduct or amide
                    if bonded and len(state.donors(m, d)) > 1:
                        continue                 # its electrons are in the pi system
                    for b in sorted(nb[m]):
                        if (b in (c, d) or b in nb[c] or not ctx.may_react(b)
                                or not ctx.may_break(m, b)):
                            continue
                        new = with_new_bonds(
                            state, m, [b], break_=[(c, d)],
                            form=[(c, b)] + ([] if bonded else [(m, d)]),
                            untouch=_untouch_of(state, c))
                        if ctx.valence_ok(new, (m, b, c, d)):
                            yield (f"{s}-{sym[b]} + {sc}-{sym[d]} -> "
                                   f"{s}-{sym[d]} + {sc}-{sym[b]}"), new


@dataclass(frozen=True)
class Addition12:
    """``M=Y + A-Z -> Z-Y-M-A``: an ``A-Z`` bond (``Z`` in ``migrating``)
    adds across a metal-ligand multiple bond whose ligand atom ``Y`` is short
    of its valence (the M=N of an imido): ``Z`` to ``Y``, ``A`` to ``M``.
    Intramolecular within ``reach`` (gamma-C-H activation of a tert-butyl
    imido, or ligand-to-ligand proton tautomerization) or, with
    ``bimolecular``, from another molecule."""

    centers: tuple = ()
    migrating: tuple = ("H",)
    reach: int = 4
    bimolecular: bool = True
    adsorbate_only: bool = False
    name: str = "addition_12"

    def moves(self, state: NetworkState, ctx: MoveContext):
        comp, sym, nb = _component_of(state), state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            near = ctx.distances(state, m, self.reach)
            for y in sorted(nb[m]):
                if (sym[y] not in STANDARD_VALENCE or not ctx.may_react(y)
                        or len(nb[y]) >= STANDARD_VALENCE[sym[y]]):
                    continue
                for z, sz in state.atoms:
                    if sz not in self.migrating or z in (m, y) or not ctx.may_react(z):
                        continue
                    same = comp[z] == comp[m]
                    if (same and z not in near) or (not same and not self.bimolecular):
                        continue
                    for a in sorted(nb[z]):
                        if (a in (m, y) or is_metal(sym[a]) or not ctx.may_react(a)
                                or not ctx.may_break(a, z)):
                            continue
                        if a in nb[m]:
                            # proton tautomerization between two metal-bound
                            # ligands: M(=Y)(A-Z) -> M(Y-Z)(=A), capped at M≡A
                            sa = sym[a]
                            if (sa not in STANDARD_VALENCE or len(state.donors(m, a)) > 1
                                    or STANDARD_VALENCE[sa] - (len(nb[a]) - 1) > 2):
                                continue
                            new = state.edit(break_=[(a, z)], form=[(y, z)],
                                             untouch=_untouch_of(state, z))
                            if ctx.valence_ok(new, (m, y, a, z)):
                                yield (f"{s}={sym[y]} + {sa}-{sz} -> "
                                       f"{sz}-{sym[y]}-{s}={sa}"), new
                            continue
                        new = state.edit(break_=[(a, z)], form=[(y, z), (m, a)],
                                         untouch=_untouch_of(state, z))
                        if ctx.valence_ok(new, (m, y, a, z)):
                            yield (f"{s}={sym[y]} + {sym[a]}-{sz} -> "
                                   f"{sz}-{sym[y]}-{s}-{sym[a]}"), new


@dataclass(frozen=True)
class Elimination12:
    """``X-A-B-Z -> X-Z + A=B``: a 1,2-elimination -- beta-hydride
    elimination with the unsaturated piece leaving (``Mo-N(Me)-CH3 -> Mo-H +
    CH2=NMe``), alkene loss from a tert-butyl (``N-C(CH3)3 -> N-H +
    isobutylene``), HX loss from an ether or alcohol (``Me-O-C5H9 -> MeOH +
    cyclopentene``).  ``A``, ``B`` non-metal, ``Z`` in ``migrating``; ``X``
    the leaving atom: a metal (beta-H elimination) or an element of
    ``leaving`` -- heteroatoms by default; ``("C", "H")`` added opens C-C
    cleavage and 1,2-H2 loss, far slower and usually not wanted."""

    migrating: tuple = ("H",)
    leaving: tuple = ("N", "O", "S", "F", "Cl", "Br", "I")
    name: str = "elimination_12"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for a, sa in state.atoms:
            if is_metal(sa) or not ctx.may_react(a):
                continue
            for x in sorted(nb[a]):
                if (not ctx.may_react(x) or not ctx.may_break(x, a)
                        or not (is_metal(sym[x]) or sym[x] in self.leaving)):
                    continue
                for b in sorted(nb[a]):
                    if (b == x or is_metal(sym[b]) or not ctx.may_react(b)
                            or (b in nb[x] and b in state.donors(x, a))):
                        continue
                    for z in sorted(nb[b]):
                        if (sym[z] not in self.migrating or z in (a, x) or z in nb[x]
                                or not ctx.may_react(z) or not ctx.may_break(b, z)):
                            continue
                        new = with_new_bonds(state, x, [a], break_=[(b, z)],
                                              form=[(x, z)],
                                              untouch=_untouch_of(state, z))
                        if ctx.valence_ok(new, (x, a, b, z)):
                            yield (f"{sym[x]}-{sa}-{sym[b]}-{sym[z]} -> "
                                   f"{sym[x]}-{sym[z]} + {sa}={sym[b]}"), new


@dataclass(frozen=True)
class SixCenterElimination:
    """``Y-W-X-A-B-Z -> Y-Z + W=X + A=B``, in graph terms ``X-A`` and ``B-Z``
    broken and ``Y-Z`` formed: a 1,2-elimination whose ``Z`` goes not to the
    leaving atom ``X`` but to ``Y``, a neighbor of ``X``'s neighbor ``W``,
    through a six-membered ring of atoms. The pyrolysis of an ester
    (``CH3C(=O)-O-CH2CH3 -> CH3COOH + C2H4``: ``Y`` the carbonyl O, ``W`` its
    C, ``X`` the alkoxy O) and the gamma-H transfer between the imido groups
    of a bis(imido) metal (``tBuN=Mo=NtBu -> tBuN(H)-Mo#N + isobutylene``:
    ``W`` the metal) are this move; :class:`Elimination12` sends ``Z`` to
    ``X`` itself and reaches the same products only in two steps, if at all.
    ``A``, ``B`` non-metal, ``Z`` in ``migrating``, ``X`` a metal or in
    ``leaving``, ``Y`` in ``acceptors``, ``W`` any atom."""

    migrating: tuple = ("H",)
    leaving: tuple = ("N", "O", "S", "F", "Cl", "Br", "I")
    acceptors: tuple = ("N", "O", "S")
    name: str = "six_center_elimination"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for a, sa in state.atoms:
            if is_metal(sa) or not ctx.may_react(a):
                continue
            for x in sorted(nb[a]):
                if (not ctx.may_react(x) or not ctx.may_break(x, a)
                        or not (is_metal(sym[x]) or sym[x] in self.leaving)):
                    continue
                for b in sorted(nb[a]):
                    if (b == x or is_metal(sym[b]) or not ctx.may_react(b)
                            or (b in nb[x] and b in state.donors(x, a))):
                        continue
                    for z in sorted(nb[b]):
                        if (sym[z] not in self.migrating or z in (a, x)
                                or not ctx.may_react(z) or not ctx.may_break(b, z)):
                            continue
                        for w in sorted(nb[x]):
                            if w in (a, b, z):
                                continue
                            for y in sorted(nb[w]):
                                if (y in (x, a, b, z) or sym[y] not in self.acceptors
                                        or z in nb[y] or not ctx.may_react(y)):
                                    continue
                                new = with_new_bonds(state, x, [a], break_=[(b, z)],
                                                      form=[(y, z)],
                                                      untouch=_untouch_of(state, z))
                                if ctx.valence_ok(new, (x, a, b, z, y, w)):
                                    yield (f"{sym[y]}-{sym[w]}-{sym[x]}-{sa}-{sym[b]}-"
                                           f"{sym[z]} -> {sym[y]}-{sym[z]} + "
                                           f"{sym[w]}={sym[x]} + {sa}={sym[b]}"), new


@dataclass(frozen=True)
class ReductiveElimination:
    """``B-M-C -> M + B-C``: two non-metal ligand atoms bonded to the same
    metal ``M`` couple into a new bond and leave the metal
    (``H-M-CH3 -> M + CH4``, ``H-M-H -> M + H2``, ``Me-M-Me -> M + C2H6``,
    ``H-M-NMe2 -> M + HNMe2``).  ``elements`` restricts which ligand binding
    elements may couple (empty: any non-metal).  Strained three-membered ring
    closures (``B`` and ``C`` sharing a non-metal neighbor) are skipped unless
    ``allow_three_membered=True``."""

    centers: tuple = ()
    elements: tuple = ()
    allow_three_membered: bool = False
    adsorbate_only: bool = False
    name: str = "reductive_elimination"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            ligs = [
                i for i in sorted(nb[m])
                if not is_metal(sym[i]) and ctx.may_react(i)
                and ctx.may_break(m, i)
                and (not self.elements or sym[i] in self.elements)
            ]
            for idx, b in enumerate(ligs):
                for c in ligs[idx + 1:]:
                    if c in nb[b] or c in state.donors(m, b):
                        continue
                    if (not self.allow_three_membered
                            and ((nb[b] & nb[c]) - {m})):
                        continue
                    new = with_new_bonds(state, m, [b, c], form=[(b, c)])
                    if ctx.valence_ok(new, (m, b, c)):
                        yield (f"{sym[b]}-{s}-{sym[c]} -> {s} + "
                               f"{sym[b]}-{sym[c]}"), new


@dataclass(frozen=True)
class OxidativeAddition:
    """``M + A-B -> A-M-B``: a metal ``M`` inserts into a covalent bond
    ``A-B`` -- the microscopic reverse of :class:`ReductiveElimination` --
    from another molecule (with ``bimolecular``: ``M + H2 -> H-M-H``,
    ``M + HCl -> H-M-Cl``) or intramolecularly within ``reach`` bonds of
    ``M`` (cyclometalation / C-H activation across a ligand).  At least one
    of ``A``, ``B`` must be in ``activating`` (``("H", "Cl", "Br", "I")`` by
    default, so inert C-C single bonds are not split indiscriminately)."""

    centers: tuple = ()
    activating: tuple = ("H", "Cl", "Br", "I")
    reach: int = 3
    bimolecular: bool = True
    adsorbate_only: bool = False
    name: str = "oxidative_addition"

    def moves(self, state: NetworkState, ctx: MoveContext):
        comp, sym, nb = _component_of(state), state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            near = ctx.distances(state, m, self.reach)
            for a, b in sorted(state.bonds):
                if (m in (a, b) or is_metal(sym[a]) or is_metal(sym[b])
                        or a in nb[m] or b in nb[m]
                        or not ctx.may_break(a, b)
                        or not (ctx.may_react(a) and ctx.may_react(b))):
                    continue
                if (self.activating and sym[a] not in self.activating
                        and sym[b] not in self.activating):
                    continue
                same = comp[a] == comp[m]
                if same and (a not in near and b not in near):
                    continue
                if not same and not self.bimolecular:
                    continue
                new = state.edit(break_=[(a, b)], form=[(m, a), (m, b)],
                                 untouch=_untouch_of(state, a, b))
                if ctx.valence_ok(new, (m, a, b)):
                    yield f"{s} + {sym[a]}-{sym[b]} -> {sym[a]}-{s}-{sym[b]}", new


@dataclass(frozen=True)
class AlphaTransfer:
    """``M-A-Z -> Z-M=A``: alpha-elimination / 1,1-shift of ``Z``
    (``migrating``, H by default) from a ligand atom ``A`` directly bonded to
    a metal ``M`` onto the metal, raising the M-A bond order
    (``M-CH3 -> H-M=CH2``, ``M-NH-R -> H-M=N-R``, ``M-OH -> H-M=O``).
    Refuses to strip ``A`` beyond a triple bond to the metal."""

    centers: tuple = ()
    migrating: tuple = ("H",)
    adsorbate_only: bool = False
    name: str = "alpha_transfer"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for m, s in state.atoms:
            if not _center_ok(m, s, self.centers, self.adsorbate_only, ctx):
                continue
            for a in sorted(nb[m]):
                sa = sym[a]
                if is_metal(sa) or sa not in STANDARD_VALENCE or not ctx.may_react(a):
                    continue
                if STANDARD_VALENCE[sa] - (len(nb[a]) - 1) > 2 or len(state.donors(m, a)) > 1:
                    continue
                for z in sorted(nb[a]):
                    if (sym[z] not in self.migrating or z == m or z in nb[m]
                            or not ctx.may_react(z) or not ctx.may_break(a, z)):
                        continue
                    new = state.edit(break_=[(a, z)], form=[(m, z)],
                                     untouch=_untouch_of(state, z))
                    if ctx.valence_ok(new, (m, a, z)):
                        yield f"{s}-{sa}-{sym[z]} -> {sym[z]}-{s}={sa}", new


@dataclass(frozen=True)
class Homolysis:
    """``A-B -> A. + B.``: homolytic cleavage of a single bond into two
    fragments (a metal-ligand cleavage ``M-R -> M. + R.`` by default, or any
    non-ring single bond with ``metal_only=False``).  Requires
    ``allow_radicals=True`` in :func:`enumerate_gas_network`; the default
    closed-shell filter drops radical fragments."""

    centers: tuple = ()
    metal_only: bool = True
    adsorbate_only: bool = False
    name: str = "homolysis"

    def moves(self, state: NetworkState, ctx: MoveContext):
        sym, nb = state.symbols, state.neighbors
        for a, b in sorted(state.bonds):
            if not (ctx.may_react(a) and ctx.may_react(b) and ctx.may_break(a, b)):
                continue
            ma, mb = is_metal(sym[a]), is_metal(sym[b])
            cut = [(a, b)]
            if self.metal_only:
                if ma == mb:
                    continue
                m, x = (a, b) if ma else (b, a)
                if not _center_ok(m, sym[m], self.centers, self.adsorbate_only, ctx):
                    continue
                sx = sym[x]
                held = state.donors(m, x)
                if x != min(held) or (len(held) == 1 and sx in STANDARD_VALENCE
                                      and len(nb[x]) != STANDARD_VALENCE[sx]):
                    continue
                cut = [(m, k) for k in held]
            elif self.centers and sym[a] not in self.centers \
                    and sym[b] not in self.centers:
                continue
            new = state.edit(break_=cut)
            if b in covalent_piece(new, a):
                continue          # ring opening would leave a diradical
            yield (f"{sym[a]}-{sym[b]} -> "
                   f"{hill_formula(sym[k] for k in covalent_piece(new, a))}. + "
                   f"{hill_formula(sym[k] for k in covalent_piece(new, b))}."), new


def gas_valid(state: NetworkState) -> bool:
    """Every molecule of the state is closed shell (:func:`closed_shell`)."""
    return all(closed_shell(state, piece) for piece in state.components())


def radical_valid(state: NetworkState, *, max_radicals_per_piece: int = 1) -> bool:
    """Every molecule of the state is closed shell or a monoradical
    (:func:`radical_shell`), rejecting carbenes, nitrenes and over-valent
    atoms."""
    return all(radical_shell(state, piece, max_radicals=max_radicals_per_piece)
               for piece in state.components())


def enumerate_gas_network(molecules, templates, *, max_depth: int = 2,
                          beam: int | None = None, score=None,
                          max_states: int = 5000, max_degree: dict | None = None,
                          verify_keys: bool = False,
                          allow_radicals: bool = False) -> ReactionNetwork:
    """The gas-phase network of ``molecules`` (:class:`Molecule` objects or
    states) reacting with each other and alone: root = all of them side by
    side; no framework, nothing released, every state closed shell
    (:func:`gas_valid`), or monoradical-tolerant (:func:`radical_valid`) when
    ``allow_radicals=True``.  Each state's products are :func:`molecules_of`."""
    symbols, bonds, base = {}, [], 0
    for mol in molecules:
        syms = mol.symbols
        ids = {k: base + n for n, k in enumerate(sorted(syms))}
        symbols.update({ids[k]: v for k, v in syms.items()})
        bonds += [(ids[i], ids[j]) for i, j in mol.bonds]
        base += len(ids)
    root = NetworkState.from_graph(symbols, bonds)
    validator = radical_valid if allow_radicals else gas_valid
    if not validator(root):
        msg = ("a reactant is not valid (closed shell or monoradical)"
               if allow_radicals else "a reactant is not closed shell")
        raise ValueError(f"{msg}: check its bond graph")
    return enumerate_network(root, templates, framework=frozenset(),
                             max_depth=max_depth, beam=beam, score=score,
                             max_states=max_states, max_degree=max_degree,
                             verify_keys=verify_keys, release=False, valid=validator)
