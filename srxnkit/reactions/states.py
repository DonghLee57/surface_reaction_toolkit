"""Network states: formulas, the bond graph of a surface state and of a molecule,
and what leaves it for the gas.  The rules a state is judged by, closed shells
and bond orders, are in :mod:`.valence`."""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING, NamedTuple

from ..graphs.bonds import (
    bonded_neighbors,
    haptic_donors,
    ligands_around,
    reached_atoms,
)
from ..graphs.elements import HYDROGEN_BOND_ELEMENTS, is_metal
from ..graphs.identity import graph_name
from ..graphs.roles import StructureRoles
from .valence import (
    bond_orders,
    check_divalent,
    closed_shell,
    dative_donor,
    multiple_bonds,
    radical_shell,
    slipped_donors,
)

if TYPE_CHECKING:
    from typing import Any

__all__ = [
    "DEFAULT_MAX_DEGREE",
    "GasSpecies",
    "Molecule",
    "NetworkState",
    "TouchingAtoms",
    "bond_orders",
    "check_divalent",
    "closed_shell",
    "dative_donor",
    "gas_species",
    "hill_formula",
    "molecules_of",
    "multiple_bonds",
    "named_ledger",
    "radical_shell",
    "release",
    "slipped_donors",
    "species_names",
]


#: bonds an atom of these elements may have after a move; elements not listed
#: (oxygen, metals) are not limited -- a surface oxygen of an oxide has four
DEFAULT_MAX_DEGREE = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1,
                      "B": 4, "C": 4, "N": 4}


# ---------------------------------------------------------------------------
# formulas


def hill_formula(symbols: Iterable[str]) -> str:
    """Hill formula: C, then H, then the rest alphabetically; with no carbon,
    all alphabetically (``CH4``, ``C3H9Al``, ``ClH``, ``Cl4Ti``) -- the same
    strings as ASE's ``Formula(...).format("hill")``."""
    c = Counter(symbols)
    if "C" in c:
        order = ["C", "H"] + sorted(k for k in c if k not in ("C", "H"))
    else:
        order = sorted(c)
    return "".join(f"{el}{c[el] if c[el] > 1 else ''}" for el in order if c[el])


def _composition(formula: str) -> Counter:
    out = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        out[el] += int(n) if n else 1
    return out


class GasSpecies(NamedTuple):
    """A molecule of the gas: its formula, and the name of its bond graph
    (:func:`~srxnkit.graphs.identity.graph_name`), which tells isomers apart."""

    formula: str
    graph: str


def gas_species(symbols: dict, bonds: Iterable[tuple]) -> GasSpecies:
    """The species of the molecule with these atoms and bonds."""
    return GasSpecies(hill_formula(symbols.values()), graph_name(symbols, bonds))


def _by_formula(ledger: dict) -> tuple:
    """``ledger`` as ``(gas, species)``: the counts by formula, and those of
    the entries whose graph is known."""
    gas, species = Counter(), {}
    for what, n in ledger.items():
        if isinstance(what, GasSpecies):
            gas[what.formula] += int(n)
            species[what] = int(n)
        else:
            gas[str(what)] += int(n)
    return tuple(tuple(sorted((k, n) for k, n in counts.items() if n))
                 for counts in (gas, species))


def species_names(species: Iterable) -> dict:
    """A name for each of ``species``: the formula, with the first letters of
    its graph's name where two of them share it."""
    species = set(species)
    shared = Counter(k.formula for k in species if isinstance(k, GasSpecies))
    return {k: (k if not isinstance(k, GasSpecies) else k.formula if shared[k.formula] < 2
                else f"{k.formula}[{k.graph[:4]}]") for k in species}


def named_ledger(ledger: dict) -> dict:
    """``ledger`` by name (:func:`species_names`)."""
    names, out = species_names(ledger), Counter()
    for k, n in ledger.items():
        out[names[k]] += n
    return {k: n for k, n in sorted(out.items()) if n}


# ---------------------------------------------------------------------------
# states


def _pieces(atoms, neighbors) -> list:
    """The connected pieces ``atoms`` are in, as sets, in the order met."""
    seen, out = set(), []
    for i in atoms:
        if i not in seen:
            piece = reached_atoms(i, neighbors)
            seen |= piece
            out.append(piece)
    return out


@dataclass(frozen=True)
class NetworkState:
    """A surface cell as a bond graph, and what it exchanged with the gas.

    ``atoms`` -- ``((id, symbol), ...)`` sorted by id; ids are labels, not
    positions in an array, so removing atoms renumbers nothing.  ``bonds`` --
    ``{(i, j)}`` with ``i < j``.  ``gas`` -- ``((formula, n), ...)``: ``n > 0``
    molecules released to the gas, ``n < 0`` taken from it.  ``species`` --
    the same by :class:`GasSpecies`, where the graph is known: a molecule that
    came and left as its isomer nets to nothing by formula and to two entries
    here.  Both enter the canonical key; :attr:`ledger` has all of it, to give
    to another state.  ``contacts`` --
    hydrogen bonds ``{(i, j)}``, ``i < j``: not covalent (no valence), but
    they hold a piece on the surface and enter the canonical key.  ``roles`` --
    what the atoms are there for, by id (:class:`~srxnkit.graphs.roles.StructureRoles`);
    an atom without one came from the gas.  A new state keeps them.
    """

    atoms: tuple
    bonds: frozenset
    gas: tuple = ()
    contacts: frozenset = frozenset()
    species: tuple = ()
    roles: StructureRoles | None = field(default=None, hash=False)

    @staticmethod
    def _pairs(pairs, ids, what):
        out = set()
        for i, j in pairs:
            i, j = int(i), int(j)
            if i == j or i not in ids or j not in ids:
                raise ValueError(f"{what} ({i}, {j}) is not between two atoms "
                                 "of the state")
            out.add((min(i, j), max(i, j)))
        return frozenset(out)

    @classmethod
    def from_graph(cls, symbols: dict, bonds: Iterable[tuple], gas: dict | None = None,
                   contacts: Iterable[tuple] = (),
                   roles: StructureRoles | None = None) -> NetworkState:
        """From ``{id: symbol}`` and bonded pairs, as
        ``srxnkit.graphs.bonds.graph_data`` gives them.  ``gas`` counts
        molecules by :class:`GasSpecies`, or by formula when only that is
        known.  ``roles`` are of these ids."""
        atoms = tuple(sorted((int(k), str(v)) for k, v in symbols.items()))
        ids = {k for k, _ in atoms}
        if roles is not None and not roles.by_atom.keys() <= ids:
            raise ValueError(f"roles are given to atoms {sorted(roles.by_atom.keys() - ids)[:6]}"
                             ", which the state has not")
        bonds = cls._pairs(bonds, ids, "bond")
        contacts = cls._pairs(contacts, ids, "contact") - bonds
        by_formula, species = _by_formula(gas or {})
        return cls(atoms, bonds, by_formula, contacts, species, roles)

    @cached_property
    def symbols(self) -> dict:
        """``{id: element}``."""
        return dict(self.atoms)

    @cached_property
    def neighbors(self) -> dict:
        """``{id: ids}`` bonded to it."""
        return bonded_neighbors((i for i, _ in self.atoms), self.bonds)

    @cached_property
    def contact_neighbors(self) -> dict:
        """``{id: ids}`` in contact with it without a bond."""
        return bonded_neighbors((i for i, _ in self.atoms), self.contacts)

    @property
    def gas_dict(self) -> dict:
        """``{formula: molecules}`` the gas gained, or lost when negative."""
        return dict(self.gas)

    @property
    def ledger(self) -> dict:
        """``{species: n}`` of the exchange with the gas; a formula stands for
        what is known by it only."""
        out = dict(self.species)
        rest = Counter(self.gas_dict)
        for one, n in self.species:
            rest[one.formula] -= n
        out.update((f, n) for f, n in rest.items() if n)
        return out

    @property
    def next_id(self) -> int:
        """The first id no atom has."""
        return max((i for i, _ in self.atoms), default=-1) + 1

    def composition(self) -> Counter:
        """``{element: atoms}``, without the gas."""
        return Counter(s for _, s in self.atoms)

    def balance(self) -> Counter:
        """The state's atoms plus its gas ledger, by element: the same for
        every state of one network."""
        total = self.composition()
        for formula, n in self.gas:
            for el, k in _composition(formula).items():
                total[el] += n * k
        return Counter({el: n for el, n in total.items() if n != 0})

    def distances(self, source: int, limit: int) -> dict:
        """Graph distance from ``source`` of every atom within ``limit`` bonds."""
        dist, queue = {source: 0}, deque([source])
        while queue:
            k = queue.popleft()
            if dist[k] == limit:
                continue
            for m in self.neighbors[k]:
                if m not in dist:
                    dist[m] = dist[k] + 1
                    queue.append(m)
        return dist

    def donors(self, center: int, atom: int) -> frozenset:
        """The atoms that hold ``center`` together with ``atom``
        (:func:`~srxnkit.graphs.bonds.haptic_donors`)."""
        return haptic_donors(center, atom, self.symbols, self.neighbors)

    def coordination(self, i: int) -> int:
        """How many bonds atom ``i`` has, a pi system on a metal counted once."""
        if not is_metal(self.symbols[i]):
            return len(self.neighbors[i])
        return len({self.donors(i, j) for j in self.neighbors[i]})

    def components(self) -> list:
        """Connected pieces, through bonds and contacts."""
        near = self.neighbors
        if self.contacts:
            near = {i: near[i] | self.contact_neighbors[i] for i in near}
        return _pieces((i for i, _ in self.atoms), near)

    def edit(self, *, add_atoms: dict | None = None, form: Iterable[tuple] = (),
             break_: Iterable[tuple] = (), remove: Iterable[int] = (),
             gas: dict | None = None, touch: Iterable[tuple] = (),
             untouch: Iterable[tuple] = ()) -> NetworkState:
        """A new state: atoms added (``{id: symbol}``) and removed, bonds
        broken and formed, contacts formed (``touch``) and broken
        (``untouch``), ``gas`` added to the ledger."""
        symbols = {**self.symbols, **{int(k): str(v) for k, v in (add_atoms or {}).items()}}
        gone = set(remove)
        for i in gone:
            del symbols[i]
        bonds = set(self.bonds)
        for i, j in break_:
            bonds.discard((min(i, j), max(i, j)))
        # what this state has was checked when it was made
        bonds |= self._pairs((b for b in form if gone.isdisjoint(b)), symbols, "bond")
        if gone:
            bonds = {b for b in bonds if b[0] not in gone and b[1] not in gone}
        contacts = set(self.contacts)
        for i, j in untouch:
            contacts.discard((min(i, j), max(i, j)))
        contacts |= self._pairs((c for c in touch if gone.isdisjoint(c)), symbols, "contact")
        if gone:
            contacts = {c for c in contacts if c[0] not in gone and c[1] not in gone}
        ledger = Counter(self.ledger)
        for f, n in (gas or {}).items():
            ledger[f] += n
        by_formula, species = _by_formula(dict(ledger))
        atoms = tuple(sorted(symbols.items())) if add_atoms or gone else self.atoms
        out = NetworkState(atoms, frozenset(bonds), by_formula,
                           frozenset(contacts - bonds), species, self.roles)
        # the neighbors too, from those of this state: a set is never changed
        near = {**dict.fromkeys(symbols, frozenset()), **self.neighbors}
        for i, j in self.bonds - bonds:
            near[i], near[j] = near[i] - {j}, near[j] - {i}
        for i, j in bonds - self.bonds:
            near[i], near[j] = near[i] | {j}, near[j] | {i}
        for i in gone:
            del near[i]
        out.__dict__["neighbors"] = near           # the cached property
        return out

    def adsorbate_formula(self, framework: Iterable[int]) -> str:
        """Formula of the atoms that are not framework."""
        return hill_formula(s for i, s in self.atoms if i not in framework)


@dataclass(frozen=True)
class Molecule:
    """A gas molecule as a graph: ``{local id: symbol}``, bonds, and its
    center (the metal of a precursor: what binds to the surface)."""

    symbols: dict
    bonds: tuple
    center: int

    @classmethod
    def from_graph(cls, graph: dict, center: int) -> Molecule:
        """From ``{"symbols": {id: element}, "bonds": pairs}`` and its center."""
        return cls(dict(graph["symbols"]),
                   tuple(sorted((min(i, j), max(i, j)) for i, j in graph["bonds"])),
                   int(center))

    @property
    def formula(self) -> str:
        """In Hill order."""
        return hill_formula(self.symbols.values())

    @cached_property
    def species(self) -> GasSpecies:
        """What the gas ledger calls it: its formula and which isomer."""
        return gas_species(self.symbols, self.bonds)

    def ligands(self) -> list:
        """``(binding atom, atoms)`` of each piece left when the center goes."""
        return ligands_around(self.center, self.neighbors)

    @cached_property
    def neighbors(self) -> dict:
        """``{id: ids}`` bonded to it."""
        return bonded_neighbors(self.symbols, self.bonds)

    def donors(self, atom: int) -> frozenset:
        """The atoms that hold the center together with ``atom``
        (:func:`~srxnkit.graphs.bonds.haptic_donors`)."""
        return haptic_donors(self.center, atom, self.symbols, self.neighbors)


# ---------------------------------------------------------------------------
# reaction families


@dataclass(frozen=True)
class TouchingAtoms:
    """Which atoms of a structure reach each other as their pieces turn.

    ``pairs`` -- ``{id: ids}``, both ways.  ``held_by`` -- ``{id: bonds}``, those of the
    atom's piece and to what holds it: once one of them has changed, the atom is no longer
    where it was and reaches nothing."""

    pairs: dict
    held_by: dict

    def joined(self, state: NetworkState, i: int, j: int) -> bool:
        """Whether ``i`` and ``j`` reach each other in ``state``."""
        return (j in self.pairs.get(i, ()) and self.held_by[i] <= state.bonds
                and self.held_by[j] <= state.bonds)


@dataclass
class MoveContext:
    """What a family has to know of the network beside the state: which atoms are
    the surface, which may react, and how far a partner may be.
    """

    framework: frozenset
    root_ids: frozenset
    reactive: frozenset | None
    max_degree: dict
    #: {id: ids} -- root atoms that count as one step apart for reach
    proximity: dict = field(default_factory=dict)
    #: pieces off the framework go to the gas (False: the gas phase, where a
    #: state is its set of molecules)
    release: bool = True
    #: when release is True, reject moves that would detach a non-closed-shell
    #: (radical) fragment to the gas ledger
    closed_shell_release: bool = True
    #: an adsorbate metal touching a framework metal is bonded to it (a bare
    #: metal substrate); False reads such a contact as no bond (an oxide)
    allow_metal_surface_bonds: bool = False
    #: atoms of the root that keep every bond they have and gain none
    protected: frozenset = frozenset()
    #: {id: ids} -- atoms of the slab, protected or not, and the groups on them that
    #: may leave: such a bond breaks only as another of the same atom forms
    exchanges: dict = field(default_factory=dict)
    #: root atoms that reach each other in space; ``None``: not looked at
    touching: TouchingAtoms | None = None
    #: permutations of the root's atoms that keep it and all of the above
    operations: tuple = ()

    def moves(self, family: Any, state: NetworkState) -> Iterable:
        """The moves of ``family`` from ``state`` that leave the bonds of the
        ``protected`` atoms alone but for one of ``exchanges``, whatever the family
        looks at."""
        if not self.protected and not self.exchanges:
            return family.moves(state, self)
        return ((label, new) for label, new in family.moves(state, self)
                if self._keeps_bonds(state, new))

    def _keeps_bonds(self, state: NetworkState, new: NetworkState) -> bool:
        changed = {i for b in state.bonds ^ new.bonds for i in b}
        for i in changed & (self.protected | self.exchanges.keys()):
            lost = state.neighbors[i] - new.neighbors[i]
            leaving = self.exchanges.get(i, frozenset())
            if lost & leaving:
                if len(lost) != 1 or len(new.neighbors[i] - state.neighbors[i]) != 1:
                    return False
            elif i in self.protected:
                return False
        return True

    def may_touch(self, state: NetworkState, i: int, j: int) -> bool:
        """Whether ``i`` and ``j`` reach each other in space (:class:`TouchingAtoms`)."""
        return self.touching is not None and self.touching.joined(state, i, j)

    def distances(self, state: NetworkState, source: int, limit: int) -> dict:
        """Steps from ``source`` of every atom within ``limit``: bonds,
        hydrogen-bond contacts, and the ``proximity`` pairs among atoms the
        state still has."""
        if not self.proximity and not state.contacts:
            return state.distances(source, limit)
        nb, cn, near = state.neighbors, state.contact_neighbors, self.proximity
        dist, queue = {source: 0}, deque([source])
        while queue:
            k = queue.popleft()
            if dist[k] == limit:
                continue
            step = nb[k] | cn[k] | {p for p in near.get(k, ()) if p in nb}
            for m in step:
                if m not in dist:
                    dist[m] = dist[k] + 1
                    queue.append(m)
        return dist

    def may_react(self, i: int) -> bool:
        """Atoms of the root outside ``reactive`` keep their bonds; atoms that
        came from the gas always may react, and ``protected`` ones do only by
        an exchange."""
        if i in self.protected and i not in self.exchanges:
            return False
        return self.reactive is None or i in self.reactive or i not in self.root_ids

    def released(self, state: NetworkState) -> NetworkState | None:
        """``state`` after a move, its pieces off the framework sent to the
        gas; None when a released piece would be a radical and
        ``closed_shell_release`` forbids it.  The gas phase (``release``
        False) keeps every piece."""
        if not self.release:
            return state
        if self.closed_shell_release and not _releases_closed_shell(state, self.framework):
            return None
        return release(state, self.framework)

    def may_break(self, i: int, j: int) -> bool:
        """Framework-framework bonds belong to the slab and are not broken by
        adsorbate/gas reaction families."""
        return not (i in self.framework and j in self.framework)

    def valence_ok(self, state: NetworkState, atoms: Iterable[int]) -> bool:
        """Whether none of ``atoms`` has more neighbors than ``max_degree`` allows its
        element.
        """
        for i in atoms:
            limit = self.max_degree.get(state.symbols[i])
            if limit is not None and state.coordination(i) > limit:
                return False
        return True


def _valid_contact(state: NetworkState, a: int, b: int) -> bool:
    """True when ``(a, b)`` is still a hydrogen bond: one end is an H singly
    bonded to N/O/F, the other is an N/O/F acceptor not bonded to that H."""
    sym, nb = state.symbols, state.neighbors
    if sym[a] == "H" and sym[b] != "H":
        h, acc = a, b
    elif sym[b] == "H" and sym[a] != "H":
        h, acc = b, a
    else:
        return False
    if sym[acc] not in HYDROGEN_BOND_ELEMENTS or len(nb[h]) != 1:
        return False
    (donor,) = nb[h]
    return sym[donor] in HYDROGEN_BOND_ELEMENTS and acc != donor


def _prune_stale_contacts(state: NetworkState) -> NetworkState:
    if not state.contacts:
        return state
    stale = [c for c in state.contacts if not _valid_contact(state, c[0], c[1])]
    return state.edit(untouch=stale) if stale else state


def _covalent_pieces(state: NetworkState, piece) -> list:
    """What a piece of :meth:`NetworkState.components` is made of, through
    covalent bonds only."""
    return _pieces(sorted(piece), state.neighbors)


def _piece_species(state: NetworkState, piece) -> GasSpecies:
    return gas_species({i: state.symbols[i] for i in piece},
                       {(i, j) for i in piece for j in state.neighbors[i] if i < j})


def release(state: NetworkState, framework: Iterable[int]) -> NetworkState:
    """``state`` with every piece that reaches no ``framework`` atom moved to
    the gas ledger, what the network does after every move: stale
    hydrogen-bond contacts are dropped first, and each released covalent
    molecule is counted separately."""
    framework = frozenset(framework)
    state = _prune_stale_contacts(state)
    gone, gas = set(), Counter()
    for piece in state.components():
        if not piece & framework:
            gone |= piece
            for mol in _covalent_pieces(state, piece):
                gas[_piece_species(state, mol)] += 1
    if not gone:
        return state
    return state.edit(remove=gone, gas=dict(gas))


def molecules_of(state: NetworkState) -> tuple:
    """Hill formulas of the state's separate molecules, sorted."""
    return tuple(sorted(hill_formula(state.symbols[i] for i in piece)
                        for piece in state.components()))


def _one_electron_too_many(symbols: Iterable[str]) -> bool:
    """An odd number of electrons in a molecule without a transition metal: one is unpaired,
    whatever the bonds.  The bond rules do not count the electrons of a metal, so they alone
    would let Al(CH3)2 go; a Ti(III) halide may have its d electron."""
    from ase.data import atomic_numbers
    numbers = [atomic_numbers[s] for s in symbols]
    open_shells = any(a <= z <= b for z in numbers
                      for a, b in ((21, 29), (39, 47), (57, 79), (89, 111)))
    return not open_shells and sum(numbers) % 2 == 1


def _releases_closed_shell(state: NetworkState, framework) -> bool:
    state = _prune_stale_contacts(state)
    return all(
        closed_shell(state, mol) and not _one_electron_too_many(state.symbols[i] for i in mol)
        for piece in state.components()
        if not piece & framework
        for mol in _covalent_pieces(state, piece)
    )


def doses_taken(state: NetworkState, molecule: Molecule) -> int:
    """How many of ``molecule`` the state holds, in whatever shape: one that
    left as its isomer is still taken."""
    ledger = state.ledger
    return max(0, -ledger.get(gas_species(molecule.symbols, molecule.bonds), 0)
               - ledger.get(molecule.formula, 0))


def removable_ligands(state: NetworkState, center: int,
                      framework: Iterable[int]) -> list:
    """``(binding atom, atoms)`` of the ligands of an adsorbed center that
    contain no framework atom and hold it by one bond or by one pi system
    (chelating ligands are skipped); a pi system once for each of its atoms."""
    return [(b, piece) for start, piece in ligands_around(center, state.neighbors)
            if not piece & framework
            and state.neighbors[center] & piece == state.donors(center, start)
            for b in sorted(state.donors(center, start))]


def with_new_bonds(state: NetworkState, center: int, leaving: Iterable[int], *,
                   break_: Iterable[tuple] = (), **changes) -> NetworkState:
    """``state.edit`` with the bonds of ``center`` to the atoms ``leaving``
    broken, each of which forms a new bond in ``form``.

    An atom of a pi system takes the whole of it off the metal when what is
    left is closed shell (a cyclopentadienyl that gains an H leaves as
    cyclopentadiene), and only its own bond otherwise (an alkene that gains
    one stays as an alkyl).
    """
    def edited(taken):
        cut = [(center, k) for donors in taken for k in donors]
        return state.edit(break_=[*cut, *break_], **changes)

    single = [frozenset((b,)) for b in leaving]
    whole = [state.donors(center, b) for b in leaving]
    options = [dict.fromkeys(pair) for pair in zip(whole, single)]
    for taken in product(*options):
        if list(taken) == single:
            break
        new = edited(taken)
        metals = {i for i, s in new.atoms if is_metal(s)}
        if all(closed_shell(new, reached_atoms(b, new.neighbors, blocked=metals))
               for b in leaving):
            return new
    return edited(single)


def with_molecule_added(state: NetworkState, molecule: Molecule,
                        broken: Iterable[tuple] = ()) -> tuple:
    """The molecule's atoms with fresh ids; returns (edit kwargs, id map)."""
    base = state.next_id
    ids = {k: base + n for n, k in enumerate(sorted(molecule.symbols))}
    cut = {(min(i, j), max(i, j)) for i, j in broken}
    bonds = [(ids[i], ids[j]) for i, j in molecule.bonds if (i, j) not in cut]
    return {ids[k]: s for k, s in molecule.symbols.items()}, bonds, ids
