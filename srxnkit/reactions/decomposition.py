"""How the ligands of a center bound to a surface fall apart by heat, no second molecule needed.

    BetaElimination              M-X-A-Z        ->  M-Z + X=A           imine, alkene, ketone
    AlphaAbstraction             M-A-H          ->  H-M=A               shift
                                 M(A-H)(L)      ->  M=A + L-H           abstraction by a ligand
                                 M(N-C-H)(L)    ->  M(eta2-N-C) + L-H   metallaziridine
    SixCenterSurfaceElimination  M-X-A-B-H      ->  M-X-H + A=B         H to a donor atom
                                 M(X-A-B-H)(L)  ->  M(X-A-B) + L-H      ring of four
    IntraligandCleavage          M-X-R          ->  R-M=X               and R leaving, see there
    SurfaceReductiveElimination  L-M-L'         ->  M + L-L'
    SurfaceHomolysis             M-L, R-R'      ->  two radicals        only when asked for

``M`` is a center (an element of ``centers``; any metal when empty) that is not part of the
framework, ``X`` or ``A`` the ligand atom that holds it.  No family touches a bond of a
framework atom: the oxygen by which the surface holds the center is no ligand.

A bond graph says which bonds change, not how: a rule stands for every path between the same
two graphs.  Except for the radicals, every ligand and molecule a step leaves is closed shell
(:func:`~srxnkit.reactions.closed_shell`); an atom on a metal may be short of bonds, which are
then its multiple bonds to the metal.  The hydrogen that leaves with ``L`` may come from any
place the rule reaches, so ``L`` is an alkyl, an amide, an alkoxide, a halide or a hydride.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import ClassVar

from ..graphs.bonds import reached_atoms
from ..graphs.elements import STANDARD_VALENCE, is_metal
from .families import covalent_piece
from .gas_families import ReductiveElimination
from .states import MoveContext, NetworkState, hill_formula, with_new_bonds
from .valence import closed_shell, radical_shell

__all__ = [
    "AlphaAbstraction",
    "BetaElimination",
    "IntraligandCleavage",
    "SixCenterSurfaceElimination",
    "SurfaceHomolysis",
    "SurfaceReductiveElimination",
    "decomposition_families",
]

#: atoms that bind by an electron pair and do not couple with each other on a center
HETEROATOMS = frozenset({"N", "O", "S", "F", "Cl", "Br", "I"})


def _centers(state: NetworkState, ctx: MoveContext, centers: tuple) -> Iterator:
    for m, s in state.atoms:
        if ((s in centers if centers else is_metal(s)) and m not in ctx.framework
                and ctx.may_react(m)):
            yield m, s


def _free(state: NetworkState, ctx: MoveContext, i: int) -> bool:
    """A non-metal off the framework that may react."""
    return i not in ctx.framework and ctx.may_react(i) and not is_metal(state.symbols[i])


def _held(state: NetworkState, ctx: MoveContext, m: int) -> list:
    """The ligand atoms bonded to ``m``."""
    return [i for i in sorted(state.neighbors[m]) if _free(state, ctx, i)]


def _by_one_atom(state: NetworkState, ctx: MoveContext, m: int) -> list:
    """Those of :func:`_held` that are no part of a pi system on ``m``."""
    return [i for i in _held(state, ctx, m) if len(state.donors(m, i)) == 1]


def _beyond(state: NetworkState, ctx: MoveContext, m: int, a: int, *skip) -> list:
    """The neighbors of ``a`` away from the center ``m``."""
    return [i for i in sorted(state.neighbors[a]) if i != m and i not in skip
            and _free(state, ctx, i) and i not in state.neighbors[m]]


def _carried(state: NetworkState, ctx: MoveContext, m: int, b: int, elements: tuple,
             *skip) -> list:
    """The atoms of ``elements`` on ``b`` that can go elsewhere."""
    return [z for z in _beyond(state, ctx, m, b, *skip) if state.symbols[z] in elements]


def _off(state: NetworkState, *atoms: int) -> list:
    """The contacts of ``atoms``, which a move breaks."""
    return [(i, c) for i in atoms for c in state.contact_neighbors[i]]


def _sound(ctx: MoveContext, new: NetworkState, *atoms: int) -> bool:
    """Whether what ``atoms`` are now part of is closed shell, each ligand by itself."""
    if not ctx.valence_ok(new, atoms):
        return False
    walls = ctx.framework | {i for i, s in new.atoms if is_metal(s)}
    left = [i for i in atoms if i not in walls]
    while left:
        piece = reached_atoms(left[0], new.neighbors, blocked=walls)
        if not closed_shell(new, piece):
            return False
        left = [i for i in left if i not in piece]
    return True


def _bonds_to_center(state: NetworkState, a: int, lost: int = 1) -> int:
    """How many bonds ``a`` has left for its center once it lost ``lost`` neighbors."""
    return STANDARD_VALENCE.get(state.symbols[a], 0) - (len(state.neighbors[a]) - 1 - lost)


def _with_partner(state: NetworkState, ctx: MoveContext, m: int, keep: int, moved: int,
                  cut: tuple, form: tuple = ()) -> Iterator:
    """``(partner, state)`` for each other ligand atom of ``m`` that takes ``moved`` and
    leaves; ``cut`` is the bond ``moved`` had, ``form`` what else is made."""
    for p in _held(state, ctx, m):
        if p in (keep, moved, *cut) or p in state.donors(m, keep):
            continue
        new = with_new_bonds(state, m, [p], break_=[cut], form=[(p, moved), *form],
                             untouch=_off(state, moved))
        if _sound(ctx, new, m, keep, p, moved, *cut):
            yield p, new


@dataclass(frozen=True)
class BetaElimination:
    """``M-X-A-Z -> M-Z + X=A``: ``Z`` goes to the center from the second atom of a ligand,
    whose first two atoms leave with a double bond between them: an alkyl as the alkene, an
    amide as the imine, an alkoxide as the aldehyde or ketone.

    ``migrating`` -- the elements ``Z`` may be: ``("H",)`` beta-hydrogen elimination,
    ``("C",)`` the shift of an alkyl.  With ``adduct`` also the state before the molecule
    leaves: an alkene held by both carbons, an imine or a ketone by its nitrogen or oxygen.
    A methyl has no second atom and does not react.
    """

    centers: tuple = ()
    migrating: tuple = ("H",)
    adduct: bool = True
    name: str = "beta_h_elimination"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every elimination to a center."""
        sym = state.symbols
        for m, s in _centers(state, ctx, self.centers):
            for x in _by_one_atom(state, ctx, m):
                for a in _beyond(state, ctx, m, x):
                    for z in _carried(state, ctx, m, a, self.migrating, x):
                        text = f"{s}-{sym[x]}-{sym[a]}-{sym[z]} -> {s}-{sym[z]} + {sym[x]}={sym[a]}"
                        common = dict(break_=[(a, z)], untouch=_off(state, z))
                        ends = [(text, dict(common, break_=[(m, x), (a, z)], form=[(m, z)]))]
                        if self.adduct:
                            both = [(m, a)] if sym[x] == "C" else []
                            ends.append((f"{text}, held", dict(common, form=[(m, z), *both])))
                        for label, edit in ends:
                            new = state.edit(**edit)
                            if _sound(ctx, new, m, x, a, z):
                                yield label, new


@dataclass(frozen=True)
class AlphaAbstraction:
    """A hydrogen taken from next to the center, whose ligand then holds it by one bond more.

    ``shift`` -- ``M-A-H -> H-M=A``: onto the center itself.  ``abstraction`` --
    ``M(A-H)(L) -> M=A + L-H``: by another ligand, which leaves.  ``form_metallacycle`` --
    ``M(X-C-H)(L) -> M(eta2-X-C) + L-H``: from the atom behind ``X``, one of
    ``ring_elements``, which then binds as well: with nitrogen a metallaziridine, by which
    dialkylamides lose an amine.  (With carbon it would be the alkene that
    :class:`BetaElimination` leaves on the center.)
    """

    centers: tuple = ()
    migrating: tuple = ("H",)
    form_metallacycle: bool = True
    shift: bool = True
    abstraction: bool = True
    ring_elements: tuple = ("N",)
    name: str = "alpha_abstraction"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every shift, abstraction and ring."""
        for m, s in _centers(state, ctx, self.centers):
            for a in _by_one_atom(state, ctx, m):
                if self.shift or self.abstraction:
                    yield from self._from_first(state, ctx, m, s, a)
                if self.form_metallacycle and state.symbols[a] in self.ring_elements:
                    yield from self._rings(state, ctx, m, s, a)

    def _from_first(self, state, ctx, m, s, a) -> Iterator:
        sym = state.symbols
        if _bonds_to_center(state, a) > 3:
            return
        for z in _carried(state, ctx, m, a, self.migrating):
            if self.shift:
                new = state.edit(break_=[(a, z)], form=[(m, z)], untouch=_off(state, z))
                if _sound(ctx, new, m, a, z):
                    yield f"{s}-{sym[a]}-{sym[z]} -> {sym[z]}-{s}={sym[a]}", new
            if self.abstraction:
                for p, new in _with_partner(state, ctx, m, a, z, (a, z)):
                    yield (f"{s}({sym[a]}-{sym[z]})({sym[p]}) -> {s}={sym[a]} + "
                           f"{sym[p]}-{sym[z]}"), new

    def _rings(self, state, ctx, m, s, a) -> Iterator:
        sym = state.symbols
        for b in _beyond(state, ctx, m, a):
            for z in _carried(state, ctx, m, b, self.migrating, a):
                for p, new in _with_partner(state, ctx, m, a, z, (b, z), ((m, b),)):
                    yield (f"{s}({sym[a]}-{sym[b]}-{sym[z]})({sym[p]}) -> "
                           f"{s}(eta2-{sym[a]}-{sym[b]}) + {sym[p]}-{sym[z]}"), new


@dataclass(frozen=True)
class SixCenterSurfaceElimination:
    """A hydrogen taken from the third atom of a ligand, ``M-X-A-B-H``.

    By a donor atom ``Y`` of ``acceptors``: ``A=B`` leaves, an alkene from an alkoxide, an
    amide, a carboxylate or an amidinate.  ``Y`` is ``X`` itself (``M-O-R -> M-O-H +
    alkene``) or two bonds from it, which closes a ring of six: the other oxygen of a
    carboxylate, or a neighboring ligand of the same center, which stays on as the alcohol or
    amine.  With ``cyclometalate`` also by a ligand that leaves, ``B`` binding in its place:
    ``M(X-A-B-H)(L) -> M(X-A-B) + L-H``, a ring of four with the center in it.
    """

    centers: tuple = ()
    migrating: tuple = ("H",)
    acceptors: tuple = ("N", "O", "S")
    cyclometalate: bool = True
    name: str = "six_center_elimination"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every elimination and ring."""
        sym = state.symbols
        for m, s in _centers(state, ctx, self.centers):
            for x in _by_one_atom(state, ctx, m):
                for a in _beyond(state, ctx, m, x):
                    for b in _beyond(state, ctx, m, a, x):
                        for z in _carried(state, ctx, m, b, self.migrating, a, x):
                            chain_ = f"{sym[x]}-{sym[a]}-{sym[b]}-{sym[z]}"
                            for y in self._takers(state, ctx, x, (a, b, z)):
                                new = state.edit(break_=[(x, a), (b, z)], form=[(y, z)],
                                                 untouch=_off(state, z))
                                if _sound(ctx, new, m, x, a, b, y, z):
                                    where = "" if y == x else " of a neighbor"
                                    yield (f"{s}-{chain_} -> {sym[y]}-{sym[z]}{where} + "
                                           f"{sym[a]}={sym[b]}"), new
                            if self.cyclometalate:
                                for p, new in _with_partner(state, ctx, m, x, z, (b, z),
                                                            ((m, b),)):
                                    yield (f"{s}({chain_})({sym[p]}) -> {s}({sym[x]}-{sym[a]}-"
                                           f"{sym[b]}) + {sym[p]}-{sym[z]}"), new

    def _takers(self, state, ctx, x, skip) -> list:
        if state.symbols[x] not in self.acceptors:
            return []
        across = {y for w in state.neighbors[x] - set(skip) for y in state.neighbors[w]}
        return [y for y in sorted(across | {x}) if y not in skip and _free(state, ctx, y)
                and state.symbols[y] in self.acceptors]


@dataclass(frozen=True)
class IntraligandCleavage:
    """The bond behind the binding atom breaks, ``M-X-R`` with ``X`` in ``binding`` and ``R``
    in ``groups`` (C-N, C-O, Si-N), and ``X`` keeps the center: an amide becomes an imido, an
    alkoxide an oxo.

    ``shift`` -- ``R`` goes to the center, ``R-M=X``.  ``couple`` -- to another ligand,
    ``M=X + L-R``: with a hydride the alkane leaves.  ``eliminate`` -- ``R`` leaves its
    hydrogen on the center and goes as the alkene, ``H-M=X + A=B``.
    """

    centers: tuple = ()
    binding: tuple = ("N", "O", "S")
    groups: tuple = ("C", "Si")
    shift: bool = True
    couple: bool = True
    eliminate: bool = True
    name: str = "intraligand_cleavage"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every cleavage."""
        sym = state.symbols
        for m, s in _centers(state, ctx, self.centers):
            for x in _by_one_atom(state, ctx, m):
                if sym[x] not in self.binding or _bonds_to_center(state, x) > 3:
                    continue
                for r in _carried(state, ctx, m, x, self.groups):
                    if x in reached_atoms(r, state.edit(break_=[(x, r)]).neighbors, blocked={m}):
                        continue                              # a ring opens, nothing leaves
                    text = f"{s}-{sym[x]}-{sym[r]} ->"
                    if self.shift:
                        new = state.edit(break_=[(x, r)], form=[(m, r)])
                        if _sound(ctx, new, m, x, r):
                            yield f"{text} {sym[r]}-{s}={sym[x]}", new
                    if self.couple:
                        for p, new in _with_partner(state, ctx, m, x, r, (x, r)):
                            yield f"{text} {s}={sym[x]} + {sym[p]}-{sym[r]}", new
                    if self.eliminate and sym[r] == "C":
                        yield from self._alkenes(state, ctx, m, x, r, text)

    def _alkenes(self, state, ctx, m, x, r, text) -> Iterator:
        sym = state.symbols
        for b in _beyond(state, ctx, m, r, x):
            for z in _carried(state, ctx, m, b, ("H",), r):
                new = state.edit(break_=[(x, r), (b, z)], form=[(m, z)], untouch=_off(state, z))
                if _sound(ctx, new, m, x, r, b, z):
                    yield f"{text} H-{sym[m]}={sym[x]} + {sym[r]}={sym[b]}", new


@dataclass(frozen=True)
class SurfaceReductiveElimination:
    """``L-M-L' -> M + L-L'``: two ligands of a center leave as one molecule, H2, an alkane or
    an amine.  Two heteroatoms, as of two amides, do not couple unless ``heteroatoms``."""

    centers: tuple = ()
    heteroatoms: bool = False
    name: str = "reductive_elimination"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every pair that leaves."""
        sym = state.symbols
        plain = ReductiveElimination(centers=self.centers, adsorbate_only=True)
        for label, new in plain.moves(state, ctx):
            touched = set(chain(*(state.bonds ^ new.bonds)))
            made = [b for b in new.bonds - state.bonds]
            if touched & ctx.framework or not _sound(ctx, new, *sorted(touched)):
                continue
            if self.heteroatoms or not any(HETEROATOMS >= {sym[i], sym[j]} for i, j in made):
                yield label, new


@dataclass(frozen=True)
class SurfaceHomolysis:
    """``M-L -> M. + L.`` and, with ``include_intraligand``, ``R-R' -> R. + R'.`` within a
    ligand: a single bond breaks and each side keeps an electron.  Bonds to hydrogen within a
    ligand, the strongest, only with ``hydrogen``.

    ``open_shell`` marks the edges of a network that come from here
    (:class:`~srxnkit.networks.NetworkEdge`): an energy of theirs needs a calculator with
    spin.  The network has to let radicals go, ``closed_shell_release=False``.
    """

    open_shell: ClassVar[bool] = True

    centers: tuple = ()
    include_intraligand: bool = True
    hydrogen: bool = False
    name: str = "homolysis"

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every bond that breaks into radicals."""
        sym, walls = state.symbols, ctx.framework | {i for i, s in state.atoms if is_metal(s)}
        done = set()
        for m, _ in _centers(state, ctx, self.centers):
            for a in _held(state, ctx, m):
                held = state.donors(m, a)
                if a == min(held) and (len(held) > 1 or _bonds_to_center(state, a, 0) == 1):
                    yield from self._broken(state, ctx, [(m, i) for i in sorted(held)])
                if not self.include_intraligand:
                    continue
                ligand = reached_atoms(a, state.neighbors, blocked=walls | {m})
                for i, j in sorted(b for b in state.bonds if ligand.issuperset(b)):
                    if (i, j) in done or (not self.hydrogen and "H" in (sym[i], sym[j])):
                        continue
                    done.add((i, j))
                    if ctx.may_react(i) and ctx.may_react(j):
                        yield from self._broken(state, ctx, [(i, j)])

    @staticmethod
    def _broken(state, ctx, cut) -> Iterator:
        i, j = cut[0]
        new = state.edit(break_=cut)
        one, other = covalent_piece(new, i), covalent_piece(new, j)
        if j in one:
            return                                            # a ring opens
        for piece in (one, other):
            if not piece & ctx.framework and not radical_shell(new, piece):
                return
        sym = state.symbols
        names = [sym[k] if piece & ctx.framework else hill_formula(sym[a] for a in piece)
                 for k, piece in ((i, one), (j, other))]
        yield f"{sym[i]}-{sym[j]} -> {names[0]}. + {names[1]}.", new


def decomposition_families(centers: tuple = (), *, include_radicals: bool = False) -> list:
    """One family for each mechanism, its ``name`` the mechanism's: ``beta_h_elimination``,
    ``beta_alkyl_elimination``, ``alpha_abstraction``, ``metallaziridine``,
    ``six_center_elimination``, ``intraligand_cleavage``, ``reductive_elimination`` and, with
    ``include_radicals``, ``homolysis``."""
    centers = tuple(centers)
    out = [
        BetaElimination(centers),
        BetaElimination(centers, migrating=("C",), name="beta_alkyl_elimination"),
        AlphaAbstraction(centers, form_metallacycle=False),
        AlphaAbstraction(centers, shift=False, abstraction=False, name="metallaziridine"),
        SixCenterSurfaceElimination(centers),
        IntraligandCleavage(centers),
        SurfaceReductiveElimination(centers),
    ]
    return [*out, SurfaceHomolysis(centers)] if include_radicals else out
