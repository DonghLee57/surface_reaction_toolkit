"""Gas networks of metal precursors and water against a second search that
shares no code with the first: its own rule, its own test of sameness.

The rule is sigma-bond metathesis, ``M-L + H-X -> M-X + H-L``, with the H
within three bonds of the metal or in another molecule, and no radical left:
every atom that is not on a metal has all its bonds, double ones counted.
A pi system on the metal is one ligand: it takes the H on any of the atoms it
holds the metal by and leaves whole if that closes its shell; its own C-H bonds
do not react.  Two states are the
same when some renumbering of like atoms takes one onto the other, looked for
atom by atom.
"""

from __future__ import annotations

from collections import Counter

import pytest

from srxnkit.networks import enumerate_gas_network
from srxnkit.reactions import BondMetathesis, NetworkState

METALS = {"Ti", "Al", "Zr", "Pd"}
BONDS = {"H": 1, "Cl": 1, "O": 2, "C": 4}
WATER = ("OHH", [(0, 1), (0, 2)])
TICL4 = (["Ti", "Cl", "Cl", "Cl", "Cl"], [(0, i) for i in range(1, 5)])
TMA = ("ACCC" + "H" * 9, [(0, 1), (0, 2), (0, 3)] + [(1 + k // 3, 4 + k) for k in range(9)])
#: CpZrCl3, and an allyl on palladium
CPZRCL3 = (["Zr", *"CCCCC", "Cl", "Cl", "Cl", *"HHHHH"],
           [(0, i) for i in range(1, 9)] + [(i, i % 5 + 1) for i in range(1, 6)]
           + [(i, i + 8) for i in range(1, 6)])
ALLYL = (["Pd", *"CCC", "Cl", *"HHHHH"],
         [(0, i) for i in range(1, 5)] + [(1, 2), (2, 3)]
         + [(1, 5), (1, 6), (2, 7), (3, 8), (3, 9)])


def _together(*molecules):
    symbols, bonds = {}, []
    for names, pairs in molecules:
        n = len(symbols)
        symbols.update({n + i: {"A": "Al"}.get(s, s) for i, s in enumerate(names)})
        bonds += [(n + i, n + j) for i, j in pairs]
    return symbols, frozenset(bonds)


def _neighbors(symbols, bonds):
    out = {i: set() for i in symbols}
    for i, j in bonds:
        out[i].add(j)
        out[j].add(i)
    return out


def _surroundings(symbols, near):
    """Each atom described by its neighbors, theirs, and so on."""
    seen = dict(symbols)
    for _ in range(5):
        seen = {i: hash((seen[i], tuple(sorted(hash(seen[j]) for j in near[i]))))
                for i in symbols}
    return seen


def _same(symbols, one, other):
    a, b = _neighbors(symbols, one), _neighbors(symbols, other)
    seen_a, seen_b = _surroundings(symbols, a), _surroundings(symbols, b)
    many = Counter(seen_a.values())
    if many != Counter(seen_b.values()):
        return False
    order = sorted(symbols, key=lambda i: many[seen_a[i]])

    def place(k, onto):
        if k == len(order):
            return True
        i = order[k]
        return any(place(k + 1, {**onto, i: j}) for j in symbols
                   if j not in onto.values() and seen_b[j] == seen_a[i]
                   and all((onto[q] in b[j]) == (q in a[i]) for q in onto))

    return place(0, {})


def _piece(near, start):
    """``{atom: bonds away}`` of everything ``start`` is connected to."""
    away, queue = {start: 0}, [start]
    for i in queue:
        for j in near[i] - away.keys():
            away[j] = away[i] + 1
            queue.append(j)
    return away


def _paired(must, may, near):
    """Whether the atoms ``must`` pair up in double bonds, among themselves or
    with some of ``may``."""
    if not must:
        return True
    i = min(must)
    return any(_paired(must - {i, j}, may - {j}, near) for j in near[i] & (must | may))


def _no_radical(symbols, near):
    """An atom on a metal may lack bonds, one beside it may not."""
    lacks = {i: BONDS[s] - sum(symbols[j] not in METALS for j in near[i])
             for i, s in symbols.items() if s not in METALS}
    off = {i for i in lacks if not any(symbols[j] in METALS for j in near[i])}
    return (min(lacks.values()) >= 0 and all(lacks[i] <= 1 for i in off)
            and _paired(frozenset(i for i in off if lacks[i]),
                        frozenset(i for i in lacks if lacks[i] and i not in off), near))


def _ligand(near, metal, atom):
    """The atoms through which the ligand of ``atom`` holds ``metal``: those
    bonded to it that are joined by bonds among themselves."""
    out, queue = {atom}, [atom]
    for i in queue:
        for j in (near[i] & near[metal]) - out:
            out.add(j)
            queue.append(j)
    return out


def _metatheses(symbols, bonds, reach=3):
    near = _neighbors(symbols, bonds)
    for m in (i for i in symbols if symbols[i] in METALS):
        away = _piece(near, m)
        for h in (i for i in symbols if symbols[i] == "H" and away.get(i, 0) <= reach):
            for x in near[h]:
                if len(_ligand(near, m, x) if x in near[m] else ()) > 1:
                    continue                            # a C-H of the pi system
                for leaving in near[m] - {h, x} - near[h]:
                    # all of a pi system goes when the H closes its shell;
                    # else the atom that took it alone
                    for held in (_ligand(near, m, leaving), {leaving}):
                        lost = {tuple(sorted(p)) for p in ((h, x), *((m, i) for i in held))}
                        made = {tuple(sorted(p)) for p in ((m, x), (h, leaving))}
                        after = frozenset((bonds - lost) | made)
                        if _no_radical(symbols, _neighbors(symbols, after)):
                            yield after
                            break


def _exhaustive(symbols, bonds, depth):
    states, steps, last = [bonds], set(), [0]
    for _ in range(depth):
        new = []
        for k in last:
            for after in set(_metatheses(symbols, states[k])):
                to = next((n for n, s in enumerate(states) if _same(symbols, s, after)), None)
                if to is None:
                    to = len(states)
                    states.append(after)
                    new.append(to)
                if to != k:
                    steps.add((k, to))
        last = new
    return states, steps


@pytest.mark.parametrize("molecules, depth", [
    pytest.param((TICL4, WATER), 4, id="TiCl4 + H2O"),
    pytest.param((TICL4, WATER, WATER), 4, id="TiCl4 + 2 H2O"),
    pytest.param((TICL4, TICL4, WATER), 3, id="2 TiCl4 + H2O"),
    pytest.param((TMA, WATER), 4, id="Al(CH3)3 + H2O"),
    pytest.param((TMA, WATER, WATER), 3, id="Al(CH3)3 + 2 H2O"),
    pytest.param((CPZRCL3, WATER), 3, id="CpZrCl3 + H2O"),
    pytest.param((ALLYL, WATER), 3, id="allyl-PdCl + H2O"),
])
def test_states_and_steps_are_those_of_an_exhaustive_search(molecules, depth):
    symbols, bonds = _together(*molecules)
    states, steps = _exhaustive(symbols, bonds, depth)
    net = enumerate_gas_network([NetworkState.from_graph(symbols, bonds)],
                                [BondMetathesis()], max_depth=depth)
    keys = list(net.states)
    found = [frozenset(tuple(sorted(b)) for b in net.states[k].bonds) for k in keys]
    match = {k: [n for n, s in enumerate(states) if _same(symbols, s, b)]
             for k, b in zip(keys, found)}
    assert all(len(m) == 1 for m in match.values())             # each once, none extra
    assert len({m[0] for m in match.values()}) == len(states)   # and none missed
    assert {(match[e.source][0], match[e.target][0]) for e in net.edges
            if e.source != e.target} == steps
