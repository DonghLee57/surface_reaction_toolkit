"""What each atom of a structure is there for: substrate, precursor, ligand,
inhibitor.

A bond graph says who is bonded to whom, not which piece is meant to react.  A
carbon chain on silicon is a ligand left by a precursor or the inhibitor that
keeps the precursor off, and the two have one graph.  :class:`StructureRoles`
says it: a role for each atom (:class:`AtomRole`), named groups of atoms that go
together (each ligand, each inhibitor molecule), and the atoms that do not move.

    validate_roles               is a record of this structure, and does it fit
                                 the bonds
    attach_roles, read_roles     kept with an ASE ``Atoms``, through a file
    infer_roles                  a guess from bonds and periodicity, for a
                                 structure that came without
    molecule_roles               the same for a molecule from the gas

Atoms of a role in :data:`PROTECTED_ROLES` keep their bonds and gain none, but
are in the way of everything that moves.  Roles are optional everywhere: a
function that is given none works as if there were none.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

from ..validation.verdicts import Severity, Verdict
from .bonds import (
    BOND_SCALE,
    bond_pairs,
    bonded_neighbors,
    bridge_bonds,
    connected_pieces,
)
from .elements import is_metal
from .relabeling import whole_piece

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

__all__ = [
    "PROTECTED_ROLES",
    "REACTIVE_ROLES",
    "ROLES_KEY",
    "AtomRole",
    "StructureRoles",
    "attach_roles",
    "infer_roles",
    "molecule_roles",
    "read_roles",
    "validate_roles",
]

#: where an ASE ``Atoms`` keeps its roles, in ``info``
ROLES_KEY = "srxnkit_roles"


#: marks a group's name keeps in a file as they are
_PLAIN = " ,;:()[]+-*/#"


class AtomRole(str, Enum):
    """What an atom is there for."""

    SUBSTRATE = "substrate"              # the solid
    REACTIVE_GROUP = "reactive_group"    # a group of the surface that reacts
    PRECURSOR = "precursor"              # the center of a precursor
    LIGAND = "ligand"                    # what a precursor's center holds
    INHIBITOR = "inhibitor"              # a molecule that blocks the surface
    COREACTANT = "coreactant"            # water, ozone, ammonia
    SPECTATOR = "spectator"              # anything else that only takes room

    def __str__(self) -> str:
        return self.value


#: the roles whose atoms take part in reactions
REACTIVE_ROLES = (AtomRole.REACTIVE_GROUP, AtomRole.PRECURSOR, AtomRole.LIGAND,
                  AtomRole.COREACTANT)
#: the roles whose atoms keep their bonds unless they are asked for
PROTECTED_ROLES = tuple(r for r in AtomRole if r not in REACTIVE_ROLES)


@dataclass(frozen=True)
class StructureRoles:
    """The roles of the atoms of one structure.

    ``atoms`` -- ``((atom, role), ...)`` sorted by atom, each atom once.
    ``groups`` -- ``((name, atoms), ...)``: atoms that belong together, all of
    one role; no atom is in two.  ``frozen`` -- atoms that do not move.
    An atom without a role has none said about it, and may react: a network
    numbers the atoms that come from the gas beyond those of the slab.  Made by
    :meth:`from_atoms`.
    """

    atoms: tuple
    groups: tuple = ()
    frozen: frozenset = field(default=frozenset())

    @classmethod
    def from_atoms(cls, by_role: Mapping, *, groups: Mapping | None = None,
                   frozen: Iterable = ()) -> StructureRoles:
        """From ``{role: atoms}``, a role as :class:`AtomRole` or its name, and
        ``{group: atoms}``.  An atom of two roles or two groups, and a group of
        several roles, are refused."""
        table: dict = {}
        for role, some in by_role.items():
            try:
                role = AtomRole(role)
            except ValueError:
                raise ValueError(f"no role {role!r}: one of "
                                 f"{', '.join(map(str, AtomRole))}") from None
            for i in some:
                i = _index(i)
                if table.setdefault(i, role) is not role:
                    raise ValueError(f"atom {i} is given as {table[i]} and as {role}")
        named, owner = [], {}
        for name, some in (groups or {}).items():
            some = tuple(sorted({_index(i) for i in some}))
            if not some:
                raise ValueError(f"group {name!r} has no atom")
            bare = [i for i in some if i not in table]
            if bare:
                raise ValueError(f"atoms {bare[:6]} of group {name!r} have no role")
            kinds = sorted({str(table[i]) for i in some})
            if len(kinds) > 1:
                raise ValueError(f"group {name!r} mixes the roles {', '.join(kinds)}")
            for i in some:
                if owner.setdefault(i, name) != name:
                    raise ValueError(f"atom {i} is in groups {owner[i]!r} and {name!r}")
            named.append((str(name), some))
        if len({n for n, _ in named}) < len(named):
            raise ValueError("two groups have one name")
        return cls(tuple(sorted(table.items())), tuple(sorted(named)),
                   frozenset(_index(i) for i in frozen))

    @cached_property
    def by_atom(self) -> dict:
        """``{atom: role}``."""
        return dict(self.atoms)

    @cached_property
    def group_of(self) -> dict:
        """``{atom: name of its group}``, of the atoms in one."""
        return {i: name for name, some in self.groups for i in some}

    def of(self, *roles) -> frozenset:
        """The atoms of any of ``roles``."""
        wanted = {AtomRole(r) for r in roles}
        return frozenset(i for i, r in self.atoms if r in wanted)

    def groups_of(self, role: AtomRole | str) -> dict:
        """``{name: atoms}`` of the groups of one role."""
        role = AtomRole(role)
        return {name: some for name, some in self.groups if self.by_atom[some[0]] is role}

    def protected(self, reactive: Iterable = REACTIVE_ROLES) -> frozenset:
        """The atoms that keep their bonds: those of a role not in ``reactive``."""
        may = {AtomRole(r) for r in reactive}
        return frozenset(i for i, r in self.atoms if r not in may)

    @cached_property
    def obstacles(self) -> frozenset:
        """The atoms that a moving ligand has to go around: the frozen ones and
        those of :data:`PROTECTED_ROLES`."""
        return self.protected() | self.frozen

    def renumbered(self, new: Mapping) -> StructureRoles:
        """The roles with atom ``i`` called ``new[i]``; atoms not in ``new`` are
        left out."""
        by_role: dict = {}
        for i, r in self.atoms:
            if i in new:
                by_role.setdefault(r, []).append(new[i])
        groups = {n: [new[i] for i in some if i in new] for n, some in self.groups}
        return StructureRoles.from_atoms(
            by_role, groups={n: g for n, g in groups.items() if g},
            frozen=[new[i] for i in self.frozen if i in new])

    def joined(self, other: StructureRoles) -> StructureRoles:
        """Both records together, for atoms numbered apart; a group of
        ``other`` whose name is taken gets a number."""
        groups, taken = dict(self.groups), {n for n, _ in self.groups}
        for name, some in other.groups:
            called, n = name, 2
            while called in taken:
                called, n = f"{name}-{n}", n + 1
            taken.add(called)
            groups[called] = some
        by_role: dict = {}
        for i, r in (*self.atoms, *other.atoms):
            by_role.setdefault(r, []).append(i)
        return StructureRoles.from_atoms(by_role, groups=groups,
                                         frozen=self.frozen | other.frozen)

    def kept_by(self, permutation: Sequence[int]) -> bool:
        """Whether a symmetry operation, as an atom permutation, takes every
        atom onto one of its own role."""
        n = len(permutation)
        return all(self.by_atom.get(int(permutation[i])) is r
                   for i, r in self.atoms if i < n)

    def to_dict(self) -> dict:
        """Plain data for JSON."""
        out: dict = {"roles": {}, "groups": {n: list(g) for n, g in self.groups},
                     "frozen": sorted(self.frozen)}
        for i, r in self.atoms:
            out["roles"].setdefault(str(r), []).append(i)
        return out

    @classmethod
    def from_dict(cls, data: Mapping) -> StructureRoles:
        """The inverse of :meth:`to_dict`."""
        if "roles" not in data:
            raise ValueError("roles are kept as {'roles': {role: atoms}, 'groups': ..., "
                             "'frozen': ...}")
        return cls.from_atoms(data["roles"], groups=data.get("groups"),
                              frozen=data.get("frozen", ()))


def _index(i) -> int:
    if isinstance(i, bool) or int(i) != i or i < 0:
        raise ValueError(f"an atom is a whole number from zero, not {i!r}")
    return int(i)


def validate_roles(roles: StructureRoles, n_atoms: int,
                   bonds: Iterable[tuple] | None = None) -> Verdict:
    """``roles.consistent``: whether ``roles`` fit a structure of ``n_atoms``.

    A record that is of no such structure is refused: an atom beyond the last,
    or one without a role.  With ``bonds`` the verdict says what the bonds do
    not bear out: ``FAIL`` for a group in several pieces, ``WARN`` for an
    inhibitor bonded to a precursor or its ligands, which reacted.
    """
    if not isinstance(roles, StructureRoles):
        raise TypeError(f"roles are a StructureRoles, not {type(roles).__name__}")
    beyond = sorted(i for i in {*roles.by_atom, *roles.frozen} if i >= n_atoms)
    if beyond:
        raise ValueError(f"roles are given to atoms {beyond[:6]}, and there are {n_atoms}")
    bare = [i for i in range(n_atoms) if i not in roles.by_atom]
    if bare:
        raise ValueError(f"atoms {bare[:6]} have no role: call them spectators if they "
                         "take no part")
    expected = "every group in one piece, no inhibitor bonded to a precursor"
    if bonds is None:
        return Verdict("roles.consistent", Severity.PASS, "every atom has one role", 0.0,
                       expected, blind_to="the bonds, which were not given")
    bonds = [(int(i), int(j)) for i, j in bonds]
    broken = [name for name, some in roles.groups if len(connected_pieces(some, bonds)) > 1]
    reacted = {AtomRole.PRECURSOR, AtomRole.LIGAND, AtomRole.COREACTANT}
    joined = [(i, j) for i, j in bonds
              if {roles.by_atom[i], roles.by_atom[j]} & reacted
              and AtomRole.INHIBITOR in (roles.by_atom[i], roles.by_atom[j])]
    detail = "; ".join(d for d in (
        f"in several pieces: {', '.join(broken)}" if broken else "",
        f"inhibitor bonded to what should not reach it: {joined}" if joined else "") if d)
    return Verdict(
        "roles.consistent",
        Severity.FAIL if broken else Severity.WARN if joined else Severity.PASS,
        "the roles do not fit the bonds" if detail else "the roles fit the bonds",
        float(len(broken) + len(joined)), expected, detail,
        blind_to="whether an atom is called what it is")


def _order(atoms) -> str:
    """The elements of ``atoms`` in their order, ``Al4O4H4``."""
    return atoms.get_chemical_formula("reduce")


def attach_roles(atoms: Atoms, roles: StructureRoles | None) -> Atoms:
    """``atoms``, an ASE ``Atoms``, with ``roles`` in its ``info``, where a copy
    and an extxyz file keep them; ``None`` takes them out."""
    if roles is None:
        atoms.info.pop(ROLES_KEY, None)
        return atoms
    validate_roles(roles, len(atoms))
    kept = roles.to_dict()
    # extxyz loses a quotation mark and any letter that is not ASCII
    kept["groups"] = {quote(n, safe=_PLAIN): g for n, g in kept["groups"].items()}
    atoms.info[ROLES_KEY] = {**kept, "atoms": _order(atoms)}
    return atoms


def read_roles(atoms: Atoms) -> StructureRoles | None:
    """The roles kept with ``atoms``, or ``None``.  Atoms added, removed or put
    in another order since are noticed by their elements, and refused: the roles
    would be those of other atoms."""
    data = atoms.info.get(ROLES_KEY)
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise TypeError(f"atoms.info[{ROLES_KEY!r}] is no record of roles")
    if data.get("atoms") != _order(atoms):
        raise ValueError(f"the roles kept are of {data.get('atoms')}, the structure is "
                         f"{_order(atoms)}: attach them again")
    groups = {unquote(n): g for n, g in data.get("groups", {}).items()}
    roles = StructureRoles.from_dict({**data, "groups": groups})
    validate_roles(roles, len(atoms))
    return roles


def molecule_roles(symbols: Mapping, bonds: Iterable[tuple],
                   center: int | None = None) -> StructureRoles:
    """The roles of a molecule from the gas, ``{atom: symbol}``: its metals, or
    ``center``, are the precursor and what they hold its ligands, each a group;
    without either it is a co-reactant."""
    metals = {i for i, s in symbols.items() if is_metal(s)} or (
        set() if center is None else {center})
    if not metals:
        return StructureRoles.from_atoms({AtomRole.COREACTANT: symbols})
    rest = connected_pieces([i for i in symbols if i not in metals], bonds)
    return StructureRoles.from_atoms(
        {AtomRole.PRECURSOR: metals, AtomRole.LIGAND: [i for p in rest for i in p]},
        groups={f"ligand{k + 1}": p for k, p in enumerate(rest)})


def _solid(x, symbols, bonds, cell, pbc) -> set:
    """The atoms of the periodic network: the metals bonded through the cell, or
    the pieces that are, without what hangs from them by one bond."""
    def repeats(piece):
        inside = set(piece)
        some = [b for b in bonds if inside.issuperset(b)]
        return whole_piece(x, piece, some, cell, pbc) is None

    if not any(pbc):
        return set()
    metal = [i for i, s in enumerate(symbols) if is_metal(s)]
    found = {i for p in connected_pieces(metal, bonds) if repeats(p) for i in p}
    if found:
        return found
    for piece in connected_pieces(range(len(symbols)), bonds):
        if not repeats(piece):
            continue
        inside = set(piece)
        within = [b for b in bonds if inside.issuperset(b)]
        cut = bridge_bonds(piece, within)
        rings = [b for b in within if b not in cut]
        core = {i for p in connected_pieces(piece, rings) if len(p) > 1 and repeats(p)
                for i in p} or inside
        for hanging in connected_pieces(inside - core, within):
            some = set(hanging)
            if sum((i in core) != (j in core) and bool(some & {i, j}) for i, j in cut) > 1:
                core |= some                       # between two parts of the solid
        found |= core
    return found


def infer_roles(atoms: Atoms, *, substrate: Iterable | None = None,
                scale: float = BOND_SCALE) -> StructureRoles:
    """A guess at the roles of an ASE ``Atoms``, from bonds and periodicity.

    ``substrate`` are the atoms of the solid, when they are known; otherwise it
    is the network that runs through the periodic cell.  Of the rest, a piece
    with a metal is a precursor and its ligands; one bonded to the substrate is a
    ligand if it has carbon, and otherwise a reactive group, with the substrate
    atom that carries it when it is a hydrogen alone (the oxygen of a hydroxyl);
    a molecule bonded to nothing is a co-reactant.

    An inhibitor is never guessed: it differs from a ligand in what it is for.
    Nor is a precursor bound to the solid in rings told from the solid without
    ``substrate``.  Atoms under ``FixAtoms`` are frozen.
    """
    from ase.constraints import FixAtoms
    symbols = atoms.get_chemical_symbols()
    x, cell, pbc = atoms.get_positions(), atoms.get_cell()[:], atoms.get_pbc()
    bonds = bond_pairs(x, symbols, cell, pbc, scale=scale)
    solid = (_solid(x, symbols, bonds, cell, pbc) if substrate is None
             else {_index(i) for i in substrate})
    near = bonded_neighbors(range(len(symbols)), bonds)
    out = StructureRoles.from_atoms({})
    reactive: list = []
    for piece in connected_pieces([i for i in range(len(symbols)) if i not in solid], bonds):
        carriers = {j for i in piece for j in near[i] if j in solid}
        names = {i: symbols[i] for i in piece}
        inside = [b for b in bonds if b[0] in names and b[1] in names]
        if any(map(is_metal, names.values())) or not carriers:
            out = out.joined(molecule_roles(names, inside))
        elif "C" in names.values():
            out = out.joined(StructureRoles.from_atoms(
                {AtomRole.LIGAND: piece}, groups={"ligand1": piece}))
        elif set(names.values()) == {"H"} and not any(is_metal(symbols[j]) for j in carriers):
            reactive.append({*piece, *carriers})
        else:
            reactive.append(set(piece))
    groups: list = []
    for some in reactive:                           # two H on one O are one group
        shared = [g for g in groups if g & some]
        groups = [g for g in groups if not g & some] + [some.union(*shared)]
    solid = solid.difference(*groups)
    out = out.joined(StructureRoles.from_atoms(
        {AtomRole.REACTIVE_GROUP: [i for g in groups for i in g],
         AtomRole.SUBSTRATE: solid},
        groups={f"group{k + 1}": g for k, g in enumerate(sorted(groups, key=min))}))
    frozen = {int(i) for c in atoms.constraints if isinstance(c, FixAtoms) for i in c.index}
    ligands = sorted(g for n, g in out.groups if n.startswith("ligand"))
    others = [(n, g) for n, g in out.groups if not n.startswith("ligand")]
    return StructureRoles(out.atoms, tuple(sorted(
        others + [(f"ligand{k + 1}", g) for k, g in enumerate(ligands)])), frozenset(frozen))
