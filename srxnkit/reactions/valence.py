"""The valence rules a bond graph is judged by: what an atom is short of, which
pi bonds pay for it, whether a piece is closed shell, and the ways a pi system
can hold a metal.

A graph has no bond orders.  An atom short of its standard valence must pair
with a bonded neighbor short of its own, up to a triple bond; an atom bonded to
a metal is free, its missing bonds are the metal's, and it takes pi bonds as far
as its valence has room.  A lone pair between two neighbors can pay for one
electron of each, as in O3.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from itertools import combinations
from typing import Protocol

from ..graphs.bonds import haptic_donors, reached_atoms
from ..graphs.elements import STANDARD_VALENCE, is_metal

__all__ = [
    "BondGraph",
    "bond_orders",
    "check_divalent",
    "closed_shell",
    "dative_donor",
    "multiple_bonds",
    "paid_by_lone_pairs",
    "radical_shell",
    "shared_lone_pairs",
    "slipped_donors",
]


class BondGraph(Protocol):
    """What the rules need of a state, such as a
    :class:`~srxnkit.reactions.states.NetworkState`: ``atoms`` as ``(id,
    element)``, ``bonds`` as pairs, and both as mappings."""

    atoms: Iterable
    bonds: Iterable

    @property
    def symbols(self) -> Mapping:
        """``{atom: element}``."""

    @property
    def neighbors(self) -> Mapping:
        """``{atom: atoms}`` bonded to it."""


def _room_on_metal(i, symbols, neighbors, valence) -> int:
    """Pi bonds an atom on a metal can make to its other neighbors, its bond to
    the metal being a dative one if need be."""
    return max(0, valence[symbols[i]] - sum(symbols[j] in valence for j in neighbors[i]))


def _valence_deficits(state: BondGraph, piece, valence=None):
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


def check_divalent(divalent: Iterable[str]) -> frozenset:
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


def shared_lone_pairs(symbols: Mapping[int, str],
                      neighbors: Mapping[int, Iterable[int]], short: Mapping[int, int],
                      valence: Mapping[str, int] | None = None) -> list:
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


def paid_by_lone_pairs(short: Mapping[int, int], able: Iterable[int],
                       shared: Iterable[tuple]) -> Iterator:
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


def closed_shell(state: BondGraph, piece: Iterable[int],
                 valence: Mapping[str, int] | None = None,
                 divalent: Iterable[str] = ()) -> bool:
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


def radical_shell(state: BondGraph, piece: Iterable[int], *, max_radicals: int = 1,
                  valence: Mapping[str, int] | None = None,
                  divalent: Iterable[str] = ()) -> bool:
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


def bond_orders(state: BondGraph, valence: Mapping[str, int] | None = None) -> dict:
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


def multiple_bonds(symbols: dict, neighbors: dict,
                   among: Iterable[int] | None = None) -> dict:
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


def dative_donor(state: BondGraph, pair: tuple[int, int]) -> int:
    """The donor atom of a dative bond (the one that is not a metal)."""
    i, j = pair
    return i if state.symbols[i] in STANDARD_VALENCE else j


def slipped_donors(center: int, atom: int, symbols: dict, neighbors: dict, *,
                   elements: Iterable[str] = ("C",), most: int = 8) -> list:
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
