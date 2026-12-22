"""Network states: formulas, the bond graph of a surface state and of a molecule,
and the valence rules a state is judged by (release, closed shells, bond orders)."""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import cached_property

from ..graphs.elements import HYDROGEN_BOND_ELEMENTS, STANDARD_VALENCE

__all__ = [
    "DEFAULT_MAX_DEGREE",
    "Molecule",
    "NetworkState",
    "bond_orders",
    "closed_shell",
    "dative_donor",
    "hill_formula",
    "molecules_of",
    "radical_shell",
    "release",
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


def _gas_tuple(gas: dict) -> tuple:
    return tuple(sorted((str(f), int(n)) for f, n in gas.items() if int(n) != 0))


# ---------------------------------------------------------------------------
# states


@dataclass(frozen=True)
class NetworkState:
    """A surface cell as a bond graph, and what it exchanged with the gas.

    ``atoms`` -- ``((id, symbol), ...)`` sorted by id; ids are labels, not
    positions in an array, so removing atoms renumbers nothing.  ``bonds`` --
    ``{(i, j)}`` with ``i < j``.  ``gas`` -- ``((formula, n), ...)``: ``n > 0``
    molecules released to the gas, ``n < 0`` taken from it.  ``contacts`` --
    hydrogen bonds ``{(i, j)}``, ``i < j``: not covalent (no valence), but
    they hold a piece on the surface and enter the canonical key.
    """

    atoms: tuple
    bonds: frozenset
    gas: tuple = ()
    contacts: frozenset = frozenset()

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
        ``srxnkit.graphs.bonds.graph_data`` gives them."""
        atoms = tuple(sorted((int(k), str(v)) for k, v in symbols.items()))
        ids = {k for k, _ in atoms}
        bonds = cls._pairs(bonds, ids, "bond")
        contacts = cls._pairs(contacts, ids, "contact") - bonds
        return cls(atoms, bonds, _gas_tuple(gas or {}), contacts)

    @cached_property
    def symbols(self) -> dict:
        return dict(self.atoms)

    @cached_property
    def neighbors(self) -> dict:
        nb = {i: set() for i, _ in self.atoms}
        for i, j in self.bonds:
            nb[i].add(j)
            nb[j].add(i)
        return nb

    @cached_property
    def contact_neighbors(self) -> dict:
        nb = {i: set() for i, _ in self.atoms}
        for i, j in self.contacts:
            nb[i].add(j)
            nb[j].add(i)
        return nb

    @property
    def gas_dict(self) -> dict:
        return dict(self.gas)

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

    def components(self) -> list:
        """Connected pieces, through bonds and contacts."""
        seen, out = set(), []
        for i, _ in self.atoms:
            if i in seen:
                continue
            piece, stack = set(), [i]
            seen.add(i)
            while stack:
                k = stack.pop()
                piece.add(k)
                for m in self.neighbors[k] | self.contact_neighbors[k]:
                    if m not in seen:
                        seen.add(m)
                        stack.append(m)
            out.append(piece)
        return out

    def edit(self, *, add_atoms: dict | None = None, form=(), break_=(),
             remove=(), gas: dict | None = None, touch=(),
             untouch=()) -> NetworkState:
        """A new state: atoms added (``{id: symbol}``) and removed, bonds
        broken and formed, contacts formed (``touch``) and broken
        (``untouch``), ``gas`` added to the ledger."""
        symbols = dict(self.symbols)
        symbols.update(add_atoms or {})
        gone = set(remove)
        for i in gone:
            del symbols[i]
        bonds = set(self.bonds)
        for i, j in break_:
            bonds.discard((min(i, j), max(i, j)))
        for i, j in form:
            bonds.add((min(i, j), max(i, j)))
        bonds = {b for b in bonds if b[0] not in gone and b[1] not in gone}
        contacts = set(self.contacts)
        for i, j in untouch:
            contacts.discard((min(i, j), max(i, j)))
        for i, j in touch:
            contacts.add((min(i, j), max(i, j)))
        contacts = {c for c in contacts if c[0] not in gone and c[1] not in gone}
        ledger = Counter(self.gas_dict)
        for f, n in (gas or {}).items():
            ledger[f] += n
        return NetworkState.from_graph(symbols, bonds, dict(ledger), contacts)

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

    def ligands(self) -> list:
        """``(binding atom, atoms)`` of each piece left when the center goes."""
        nb = {i: set() for i in self.symbols}
        for i, j in self.bonds:
            nb[i].add(j)
            nb[j].add(i)
        out, seen = [], {self.center}
        for start in sorted(nb[self.center]):
            if start in seen:
                continue
            piece, stack = set(), [start]
            seen.add(start)
            while stack:
                k = stack.pop()
                piece.add(k)
                for m in nb[k]:
                    if m not in seen:
                        seen.add(m)
                        stack.append(m)
            out.append((start, piece))
        return out


# ---------------------------------------------------------------------------
# reaction families


@dataclass
class _Context:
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
        return _release(state, self.framework)

    def may_break(self, i: int, j: int) -> bool:
        """Framework-framework bonds belong to the slab and are not broken by
        adsorbate/gas reaction families."""
        return not (i in self.framework and j in self.framework)

    def valence_ok(self, state: NetworkState, atoms) -> bool:
        for i in atoms:
            limit = self.max_degree.get(state.symbols[i])
            if limit is not None and len(state.neighbors[i]) > limit:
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


def _covalent_pieces(state: NetworkState, atoms) -> list:
    """Connected components of ``atoms`` through covalent bonds only."""
    subset, seen, out = set(atoms), set(), []
    for i in sorted(subset):
        if i in seen:
            continue
        piece, stack = set(), [i]
        seen.add(i)
        while stack:
            k = stack.pop()
            piece.add(k)
            for m in state.neighbors[k]:
                if m in subset and m not in seen:
                    seen.add(m)
                    stack.append(m)
        out.append(piece)
    return out


def _release(state: NetworkState, framework) -> NetworkState:
    """Move every piece that no longer reaches the framework to the gas,
    dropping stale hydrogen-bond contacts first and counting each released
    covalent molecule separately."""
    state = _prune_stale_contacts(state)
    gone, gas = set(), Counter()
    for piece in state.components():
        if not piece & framework:
            gone |= piece
            for mol in _covalent_pieces(state, piece):
                gas[hill_formula(state.symbols[i] for i in mol)] += 1
    if not gone:
        return state
    return state.edit(remove=gone, gas=dict(gas))


def release(state: NetworkState, framework) -> NetworkState:
    """The state with every piece that reaches no ``framework`` atom moved
    to the gas ledger -- what the network does after every move."""
    return _release(state, frozenset(framework))


def _valence_deficits(state: NetworkState, piece, valence=None):
    """``(deficit, free, neighbors)`` for ``piece``, or ``None`` if any
    non-metal not bonded to a metal exceeds its standard valence."""
    valence = STANDARD_VALENCE if valence is None else valence
    sym, nb = state.symbols, state.neighbors
    piece = set(piece)
    deficit, free = {}, set()
    for i in piece:
        if sym[i] not in valence:
            continue
        if any(sym[j] not in valence for j in nb[i]):
            free.add(i)
            continue
        d = valence[sym[i]] - len(nb[i])
        if d < 0:
            return None
        if d:
            deficit[i] = d
    nbr = {i: [j for j in nb[i] if j in piece] for i in deficit}
    return deficit, free, nbr


def closed_shell(state: NetworkState, piece, valence=None) -> bool:
    """``piece`` is a neutral closed-shell molecule (or a metal complex whose
    ligands are): every atom with a listed :data:`STANDARD_VALENCE` has that
    many bonds counting pi bonds -- an atom short of its valence is paired
    with a bonded neighbor in ``piece`` short of its own (at most a triple
    bond), or is bonded to a metal (whose multiple or dative bonds are not
    counted).  No atom may have more bonds than its valence unless it is
    bonded to a metal (a donor in an adduct)."""
    parsed = _valence_deficits(state, piece, valence)
    if parsed is None:
        return False
    deficit, free, nbr = parsed
    return _pi_match(deficit, nbr, free, {}) is not None


def radical_shell(state: NetworkState, piece, *, max_radicals: int = 1,
                  valence=None) -> bool:
    """``piece`` is closed shell or carries at most ``max_radicals`` unpaired
    electrons after pi-bond pairing (a monoradical like CH3., H., Cl., or
    allyl when ``max_radicals == 1``, rejecting carbenes and nitrenes)."""
    if max_radicals < 0:
        raise ValueError("max_radicals must be non-negative")
    parsed = _valence_deficits(state, piece, valence)
    if parsed is None:
        return False
    deficit, free, nbr = parsed
    if _pi_match(deficit, nbr, free, {}) is not None:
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

    return _with_unpaired(deficit, max_radicals, 0)


def _pi_match(deficit: dict, nb: dict, free: set, order: dict):
    """Extra bond orders (<= 2 per bond) that pay the deficits -- between
    bonded atoms that both lack them, or onto a metal-bonded atom -- or
    ``None`` when there are none."""
    i = next((k for k, d in deficit.items() if d > 0), None)
    if i is None:
        return order
    for j in nb[i]:
        if j not in free and deficit.get(j, 0) <= 0:
            continue
        pair = (min(i, j), max(i, j))
        if order.get(pair, 0) >= 2:
            continue
        d = dict(deficit)
        d[i] -= 1
        if j not in free:
            d[j] -= 1
        o = dict(order)
        o[pair] = o.get(pair, 0) + 1
        found = _pi_match(d, nb, free, o)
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
    deficit, free = {}, set()
    for i, s in state.atoms:
        if s not in valence:
            continue
        if any(sym[j] not in valence for j in nb[i]):
            free.add(i)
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


def _doses(state: NetworkState, formula: str) -> int:
    return max(0, -state.gas_dict.get(formula, 0))


def _ligands_of(state: NetworkState, center: int, framework) -> list:
    """``(binding atom, atoms)`` of the ligands of an adsorbed center: pieces
    reached through one bond of the center that contain no framework atom and
    are bound to the center by that bond only (chelating ligands are skipped)."""
    out, seen = [], {center}
    for start in sorted(state.neighbors[center]):
        if start in seen:
            continue
        piece, stack = set(), [start]
        seen.add(start)
        while stack:
            k = stack.pop()
            piece.add(k)
            for m in state.neighbors[k]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        if piece & framework:
            continue
        if sum(1 for m in state.neighbors[center] if m in piece) != 1:
            continue
        out.append((start, piece))
    return out


def _add_molecule(state: NetworkState, molecule: Molecule, broken=()):
    """The molecule's atoms with fresh ids; returns (edit kwargs, id map)."""
    base = state.next_id
    ids = {k: base + n for n, k in enumerate(sorted(molecule.symbols))}
    cut = {(min(i, j), max(i, j)) for i, j in broken}
    bonds = [(ids[i], ids[j]) for i, j in molecule.bonds if (i, j) not in cut]
    return {ids[k]: s for k, s in molecule.symbols.items()}, bonds, ids
