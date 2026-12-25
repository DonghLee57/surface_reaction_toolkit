"""Network states: formulas, the bond graph of a surface state and of a molecule,
and the valence rules a state is judged by (release, closed shells, bond orders)."""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations, product
from typing import NamedTuple

from ..graphs.bonds import (
    bonded_neighbors,
    haptic_donors,
    ligands_around,
    reached_atoms,
)
from ..graphs.elements import HYDROGEN_BOND_ELEMENTS, STANDARD_VALENCE, is_metal
from ..graphs.identity import graph_name

__all__ = [
    "DEFAULT_MAX_DEGREE",
    "GasSpecies",
    "Molecule",
    "NetworkState",
    "bond_orders",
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


def hill_formula(symbols) -> str:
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


def gas_species(symbols: dict, bonds) -> GasSpecies:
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


def species_names(species) -> dict:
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
    they hold a piece on the surface and enter the canonical key.
    """

    atoms: tuple
    bonds: frozenset
    gas: tuple = ()
    contacts: frozenset = frozenset()
    species: tuple = ()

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
    def from_graph(cls, symbols: dict, bonds, gas: dict | None = None,
                   contacts=()):
        """From ``{id: symbol}`` and bonded pairs, as
        ``srxnkit.graphs.bonds.graph_data`` gives them.  ``gas`` counts
        molecules by :class:`GasSpecies`, or by formula when only that is
        known."""
        atoms = tuple(sorted((int(k), str(v)) for k, v in symbols.items()))
        ids = {k for k, _ in atoms}
        bonds = cls._pairs(bonds, ids, "bond")
        contacts = cls._pairs(contacts, ids, "contact") - bonds
        by_formula, species = _by_formula(gas or {})
        return cls(atoms, bonds, by_formula, contacts, species)

    @cached_property
    def symbols(self) -> dict:
        return dict(self.atoms)

    @cached_property
    def neighbors(self) -> dict:
        return bonded_neighbors((i for i, _ in self.atoms), self.bonds)

    @cached_property
    def contact_neighbors(self) -> dict:
        return bonded_neighbors((i for i, _ in self.atoms), self.contacts)

    @property
    def gas_dict(self) -> dict:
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
        return max((i for i, _ in self.atoms), default=-1) + 1

    def composition(self) -> Counter:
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

    def edit(self, *, add_atoms: dict | None = None, form=(), break_=(),
             remove=(), gas: dict | None = None, touch=(),
             untouch=()) -> NetworkState:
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
                           frozenset(contacts - bonds), species)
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

    def adsorbate_formula(self, framework) -> str:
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
    def from_graph(cls, graph: dict, center: int):
        return cls(dict(graph["symbols"]),
                   tuple(sorted((min(i, j), max(i, j)) for i, j in graph["bonds"])),
                   int(center))

    @property
    def formula(self) -> str:
        return hill_formula(self.symbols.values())

    @cached_property
    def species(self) -> GasSpecies:
        return gas_species(self.symbols, self.bonds)

    def ligands(self) -> list:
        """``(binding atom, atoms)`` of each piece left when the center goes."""
        return ligands_around(self.center, self.neighbors)

    @cached_property
    def neighbors(self) -> dict:
        return bonded_neighbors(self.symbols, self.bonds)

    def donors(self, atom: int) -> frozenset:
        """The atoms that hold the center together with ``atom``
        (:func:`~srxnkit.graphs.bonds.haptic_donors`)."""
        return haptic_donors(self.center, atom, self.symbols, self.neighbors)


# ---------------------------------------------------------------------------
# reaction families


@dataclass
class MoveContext:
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
        came from the gas always may react."""
        return self.reactive is None or i in self.reactive or i not in self.root_ids

    def released(self, state: NetworkState):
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

    def valence_ok(self, state: NetworkState, atoms) -> bool:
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


def release(state: NetworkState, framework) -> NetworkState:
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


def _room_on_metal(i, symbols, neighbors, valence) -> int:
    """Pi bonds an atom on a metal can make to its other neighbors, its bond to
    the metal being a dative one if need be."""
    return max(0, valence[symbols[i]] - sum(symbols[j] in valence for j in neighbors[i]))


def _valence_deficits(state: NetworkState, piece, valence=None):
    """``(deficit, free, neighbors)`` for ``piece``, or ``None`` if any
    non-metal not bonded to a metal exceeds its standard valence.  ``free`` --
    ``{atom on a metal: pi bonds it has room for}`` (:func:`_room_on_metal`)."""
    valence = STANDARD_VALENCE if valence is None else valence
    sym, nb = state.symbols, state.neighbors
    piece = set(piece)
    deficit, free = {}, {}
    for i in piece:
        if sym[i] not in valence:
            continue
        if any(sym[j] not in valence for j in nb[i]):
            free[i] = _room_on_metal(i, sym, nb, valence)
            continue
        d = valence[sym[i]] - len(nb[i])
        if d < 0:
            return None
        if sym[i] == "C" and len(nb[i]) == 1 and sym[next(iter(nb[i]))] in ("N", "O"):
            d -= 2                # the lone pair of CO and of an isocyanide
        if d:
            deficit[i] = d
    nbr = {i: [j for j in nb[i] if j in piece] for i in deficit}
    return deficit, free, nbr


def check_divalent(divalent) -> frozenset:
    """The elements as a set; each must have a valence of four, to have two
    bonds and a lone pair left of it."""
    divalent = frozenset(divalent)
    wrong = sorted(s for s in divalent if STANDARD_VALENCE.get(s) != 4)
    if wrong:
        raise ValueError(f"divalent: elements of valence four, not {wrong}")
    return divalent


#: atoms that keep a lone pair beside this many bonds or fewer, and can share it
_SHARES_A_PAIR = {"N": 3, "O": 2, "S": 2}
_ELECTRONEGATIVE = frozenset({"N", "O"})


def shared_lone_pairs(symbols, neighbors, short, valence=None) -> list:
    """``(center, ends)`` for every three-atom group in which the lone pair of
    the center pays for one electron of each end: O3, SO2, N2O, the nitro and
    nitrate groups.  The bond graph shows two ends short of an electron with a
    saturated atom between them, which reads as a diradical.

    The center is N, O or S and on no metal; the ends are O and O, or O and N.
    ``short`` -- the electrons each atom lacks, ``{atom: number}``.  ``ends``
    are those that lack one: an end bonded to a metal lacks none."""
    valence = STANDARD_VALENCE if valence is None else valence
    on_metal = {}

    def bonded_to_metal(i):
        if i not in on_metal:
            on_metal[i] = any(symbols[j] not in valence for j in neighbors[i])
        return on_metal[i]

    out = set()
    for i, d in short.items():
        if d < 1 or symbols[i] not in _ELECTRONEGATIVE:
            continue
        for c in neighbors[i]:
            if (len(neighbors[c]) > _SHARES_A_PAIR.get(symbols[c], 0)
                    or bonded_to_metal(c)):
                continue
            for k in neighbors[c] - {i}:
                if (symbols[k] not in _ELECTRONEGATIVE or k in neighbors[i]
                        or "O" not in (symbols[i], symbols[k])):
                    continue
                if short.get(k, 0) >= 1:
                    out.add((c, frozenset({i, k})))
                elif (bonded_to_metal(k) and sum(symbols[j] in valence for j in neighbors[k])
                        < valence[symbols[k]]):
                    out.add((c, frozenset({i})))
    return sorted(out, key=lambda pair: (pair[0], sorted(pair[1])))


def paid_by_lone_pairs(short, able, shared):
    """``{atom: electrons}`` that lone pairs pay of what the atoms lack, for
    every choice of the atoms of ``able`` that keep one (two electrons) and of
    the groups ``shared`` (:func:`shared_lone_pairs`), fewest first."""
    options = ([(i, {i: 2}) for i in sorted(able)]
               + [(c, dict.fromkeys(ends, 1)) for c, ends in shared])
    for n in range(len(options) + 1):
        for chosen in combinations(options, n):
            if len({c for c, _ in chosen}) < n:
                continue
            paid = Counter()
            for _, each in chosen:
                paid.update(each)
            if all(short.get(i, 0) >= p for i, p in paid.items()):
                yield paid


def _deficit_choices(state, deficit, divalent):
    """``deficit`` less what lone pairs pay, for every choice of these: of the
    atoms of ``divalent`` elements and of :func:`shared_lone_pairs`."""
    able = [i for i, d in deficit.items() if d >= 2 and state.symbols[i] in divalent]
    shared = shared_lone_pairs(state.symbols, state.neighbors, deficit)
    for paid in paid_by_lone_pairs(deficit, able, shared):
        yield {i: d - paid[i] for i, d in deficit.items() if d > paid[i]}


def closed_shell(state: NetworkState, piece, valence=None, divalent=()) -> bool:
    """``piece`` is a neutral closed-shell molecule (or a metal complex whose
    ligands are): every atom with a listed :data:`STANDARD_VALENCE` has that
    many bonds counting pi bonds -- an atom short of its valence is paired
    with a bonded neighbor in ``piece`` short of its own (at most a triple
    bond), or is bonded to a metal (whose multiple or dative bonds are not
    counted).  No atom may have more bonds than its valence unless it is
    bonded to a metal (a donor in an adduct).  A lone pair shared by two
    neighbors counts for both (:func:`shared_lone_pairs`: O3, a nitro group).
    An atom of an element in
    ``divalent`` may keep two of its electrons as a lone pair: the Si of a
    silylene."""
    parsed = _valence_deficits(state, piece, valence)
    if parsed is None:
        return False
    deficit, free, nbr = parsed
    return any(_pi_match(d, nbr, free, {}) is not None
               for d in _deficit_choices(state, deficit, divalent))


def radical_shell(state: NetworkState, piece, *, max_radicals: int = 1,
                  valence=None, divalent=()) -> bool:
    """``piece`` is closed shell or carries at most ``max_radicals`` unpaired
    electrons after pi-bond pairing (a monoradical like CH3., H., Cl., or
    allyl when ``max_radicals == 1``, rejecting carbenes and nitrenes).
    ``divalent`` as in :func:`closed_shell`."""
    if max_radicals < 0:
        raise ValueError("max_radicals must be non-negative")
    parsed = _valence_deficits(state, piece, valence)
    if parsed is None:
        return False
    deficit, free, nbr = parsed
    choices = list(_deficit_choices(state, deficit, divalent))
    if any(_pi_match(d, nbr, free, {}) is not None for d in choices):
        return True
    if max_radicals == 0:
        return False

    def _with_unpaired(d_map: dict, remaining: int, start_idx: int) -> bool:
        keys = sorted(k for k, v in d_map.items() if v > 0)
        for idx in range(start_idx, len(keys)):
            k = keys[idx]
            nxt = dict(d_map)
            nxt[k] -= 1
            if _pi_match(nxt, nbr, free, {}) is not None:
                return True
            if remaining > 1 and _with_unpaired(nxt, remaining - 1, idx):
                return True
        return False

    return any(_with_unpaired(d, max_radicals, 0) for d in choices)


def _pi_match(deficit: dict, nb: dict, free: dict, order: dict):
    """Extra bond orders (<= 2 per bond) that pay the deficits -- between
    bonded atoms that both lack them, or onto a metal-bonded atom with room
    (``free``) -- or ``None`` when there are none."""
    i = next((k for k, d in deficit.items() if d > 0), None)
    if i is None:
        return order
    for j in nb[i]:
        if free.get(j, deficit.get(j, 0)) <= 0:
            continue
        pair = (min(i, j), max(i, j))
        if order.get(pair, 0) >= 2:
            continue
        d = dict(deficit)
        d[i] -= 1
        room = free
        if j in free:
            room = {**free, j: free[j] - 1}
        else:
            d[j] -= 1
        o = dict(order)
        o[pair] = o.get(pair, 0) + 1
        found = _pi_match(d, nb, room, o)
        if found is not None:
            return found
    return None


def bond_orders(state: NetworkState, valence=None) -> dict:
    """A Lewis structure for drawing: ``{(i, j): order}`` for every bond, the
    order 1, 2, 3 or ``"dative"`` (``i`` the donor).  Pi bonds pair bonded
    atoms short of their valence (:func:`closed_shell`'s rule); what an atom
    bonded to a metal still lacks becomes a multiple bond to the metal (M=N
    of an imido); a donor with more bonds than its valence gives a dative bond
    to the metal (M<-O of an adduct).  A radical keeps its single bonds.  The
    graph has no bond orders; this is one consistent assignment, not a
    measurement."""
    valence = STANDARD_VALENCE if valence is None else valence
    sym, nb = state.symbols, state.neighbors
    orders = {b: 1 for b in state.bonds}
    deficit, free = {}, {}
    for i, s in state.atoms:
        if s not in valence:
            continue
        if any(sym[j] not in valence for j in nb[i]):
            free[i] = _room_on_metal(i, sym, nb, valence)
        d = valence[s] - len(nb[i])
        if d > 0:
            deficit[i] = d
    plain = {i: d for i, d in deficit.items() if i not in free}
    nbr = {i: [j for j in nb[i] if sym[j] in valence] for i in plain}
    extra = _pi_match(plain, nbr, free, {}) or {}
    left = dict(deficit)
    for pair, k in extra.items():
        orders[pair] += k
        for a in pair:
            left[a] = left.get(a, 0) - k
    for i in sorted(free):
        metals = sorted(j for j in nb[i] if sym[j] not in valence)
        pair = (min(i, metals[0]), max(i, metals[0]))
        if left.get(i, 0) > 0:
            orders[pair] = min(3, orders[pair] + left[i])
        elif len(nb[i]) > valence[sym[i]]:
            orders[pair] = "dative"
    return orders


def multiple_bonds(symbols: dict, neighbors: dict, among=None) -> dict:
    """``{(i, j): order}`` of the bonds of non-metals that are double (2) or
    triple (3) in some Lewis structure: both bonds of a carbon dioxide, all six
    of a benzene, but not the middle one of a butadiene.  A structure that has
    no closed-shell one, a radical, counts every bond between two atoms
    short of electrons.  ``among`` -- the atoms to look at; the rest is taken
    as saturated."""
    atoms = symbols if among is None else among
    short = {i: STANDARD_VALENCE[symbols[i]] - len(neighbors[i]) for i in atoms
             if symbols[i] in STANDARD_VALENCE}
    short = {i: n for i, n in short.items() if n > 0}
    on_metal = {i: _room_on_metal(i, symbols, neighbors, STANDARD_VALENCE)
                for i in short if any(is_metal(symbols[j]) for j in neighbors[i])}
    # the carbon of CO and of an isocyanide keeps a lone pair and takes one
    lone = {i for i in short if symbols[i] == "C" and len(neighbors[i]) == 1
            and symbols[next(iter(neighbors[i]))] in ("N", "O") and short[i] == 3
            and short.get(next(iter(neighbors[i]))) == 1}
    out = {(i, j): 3 if {i, j} & lone else 1 + min(short[i], short[j], 2)
           for i in short for j in neighbors[i] if i < j and j in short}
    need = {i: n - 2 if i in lone else n for i, n in short.items() if i not in on_metal}
    near = {i: [j for j in neighbors[i] if j in short] for i in need}
    if _pi_match(dict(need), near, on_metal, {}) is None:
        return out
    for pair in list(out):
        rest = {i: n - (i in pair) for i, n in need.items()}
        if min(rest.values(), default=0) < 0 or _pi_match(
                rest, near, on_metal, {}) is None:
            del out[pair]
    return out


def dative_donor(state: NetworkState, pair) -> int:
    """The donor atom of a dative bond (the one that is not a metal)."""
    i, j = pair
    return i if state.symbols[i] in STANDARD_VALENCE else j


def molecules_of(state: NetworkState) -> tuple:
    """Hill formulas of the state's separate molecules, sorted."""
    return tuple(sorted(hill_formula(state.symbols[i] for i in piece)
                        for piece in state.components()))


def _releases_closed_shell(state: NetworkState, framework) -> bool:
    state = _prune_stale_contacts(state)
    return all(
        closed_shell(state, mol)
        for piece in state.components()
        if not piece & framework
        for mol in _covalent_pieces(state, piece)
    )


def doses_taken(state: NetworkState, molecule) -> int:
    """How many of ``molecule`` the state holds, in whatever shape: one that
    left as its isomer is still taken."""
    ledger = state.ledger
    return max(0, -ledger.get(gas_species(molecule.symbols, molecule.bonds), 0)
               - ledger.get(molecule.formula, 0))


def removable_ligands(state: NetworkState, center: int, framework) -> list:
    """``(binding atom, atoms)`` of the ligands of an adsorbed center that
    contain no framework atom and hold it by one bond or by one pi system
    (chelating ligands are skipped); a pi system once for each of its atoms."""
    return [(b, piece) for start, piece in ligands_around(center, state.neighbors)
            if not piece & framework
            and state.neighbors[center] & piece == state.donors(center, start)
            for b in sorted(state.donors(center, start))]


def with_new_bonds(state: NetworkState, center: int, leaving, *, break_=(),
                    **changes) -> NetworkState:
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


def slipped_donors(center: int, atom: int, symbols: dict, neighbors: dict, *,
                   elements=("C",), most: int = 8) -> list:
    """The other sets of atoms by which the ligand at ``atom`` can hold
    ``center`` after its pi system slips by one electron pair or more, as
    frozensets: atoms added two by two, or let go two by two, still side by
    side.  No atom is given up for another: that is a slip each way.

    Each donor gives the metal the one p electron it is short of; the atoms of
    the pi system left free must pair up in double bonds.  So a
    cyclopentadienyl holds by five, three or one, an allyl by three or one, an
    arene by six, four or two, and a phenyl, bound by its sigma orbital, by
    one only.  Atoms of ``elements`` slip, onto at most ``most`` of them.
    """
    def short(i):
        return STANDARD_VALENCE[symbols[i]] - sum(
            not is_metal(symbols[j]) for j in neighbors[i])

    held = haptic_donors(center, atom, symbols, neighbors)
    metals = {i for i, s in symbols.items() if is_metal(s)}
    ligand = reached_atoms(atom, neighbors, blocked=metals)
    lacking = {i: short(i) for i in ligand if short(i) > 0}
    carriers = {i: {j for j in neighbors[i] if j in lacking} for i in lacking
                if symbols[i] in elements and lacking[i] == 1
                and not (neighbors[i] & metals) - {center}}
    if not held <= carriers.keys():
        return []

    def pairs_up(group):
        free = {i: d for i, d in lacking.items() if i not in group}
        return _pi_match(free, {i: [j for j in neighbors[i] if j in free] for i in free},
                         {}, {}) is not None

    def fewer(group):
        for pair in combinations(sorted(group), 2):
            left = group - set(pair)
            if left and reached_atoms(min(left), {i: carriers[i] & left for i in left}) == left:
                yield left

    def more(group):
        if len(group) + 2 <= most:
            for a in {k for i in group for k in carriers[i]} - group:
                for b in {k for i in group | {a} for k in carriers[i]} - group - {a}:
                    yield group | {a, b}

    found = set()
    for change in (fewer, more):
        reached = [held]
        while reached:
            reached = {g for old in reached for g in change(old) if pairs_up(g)} - found
            found |= reached
    return sorted(found, key=lambda g: (len(g), sorted(g)))


def with_molecule_added(state: NetworkState, molecule: Molecule, broken=()):
    """The molecule's atoms with fresh ids; returns (edit kwargs, id map)."""
    base = state.next_id
    ids = {k: base + n for n, k in enumerate(sorted(molecule.symbols))}
    cut = {(min(i, j), max(i, j)) for i, j in broken}
    bonds = [(ids[i], ids[j]) for i, j in molecule.bonds if (i, j) not in cut]
    return {ids[k]: s for k, s in molecule.symbols.items()}, bonds, ids
