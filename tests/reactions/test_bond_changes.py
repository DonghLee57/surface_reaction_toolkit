"""Elementary steps from valence alone, against an exhaustive search that knows
none of the shortcuts, and on reactions whose bond changes are known."""

from itertools import combinations, product

import pytest

from srxnkit.graphs.elements import STANDARD_VALENCE
from srxnkit.reactions.bond_changes import (
    LONE_PAIRS,
    enumerate_bond_edits,
    unpaired_electrons,
)

ETHYLENE = ("CCHHHH", [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)])
HCL = ("HCl", [(0, 1)])
WATER = ("OHH", [(0, 1), (0, 2)])
ALANE = ("AlHHH", [(0, 1), (0, 2), (0, 3)])
SILANE = ("SiHHHH", [(0, 1), (0, 2), (0, 3), (0, 4)])


def _together(*molecules):
    symbols, bonds = {}, []
    for text, pairs in molecules:
        n = len(symbols)
        names = [c if i + 1 == len(text) or not text[i + 1].islower()
                 else text[i:i + 2] for i, c in enumerate(text) if not c.islower()]
        symbols.update({n + k: s for k, s in enumerate(names)})
        bonds += [(n + i, n + j) for i, j in pairs]
    return symbols, bonds


def _all_edits(symbols, bonds, **options):
    """Canonical edits with their multiplicities summed."""
    edits = list(enumerate_bond_edits(symbols, bonds, **options))
    return edits, sum(e.multiplicity for e in edits)


def _is_molecule(symbols, bonds):
    """Bond orders exist that fill every non-metal; one bonded to a metal may
    stay short, or give the metal its lone pairs."""
    degree = {i: sum(i in b for b in bonds) for i in symbols}
    free = {i for b in bonds for i, j in (b, b[::-1]) if symbols[j] not in STANDARD_VALENCE}
    for i, s in symbols.items():
        on_metal = sum(i in b and any(symbols[j] not in STANDARD_VALENCE for j in b)
                       for b in bonds)
        if s in STANDARD_VALENCE and (degree[i] - on_metal > STANDARD_VALENCE[s]
                             or degree[i] > STANDARD_VALENCE[s] + LONE_PAIRS.get(s, 0)
                             or (not on_metal and degree[i] > STANDARD_VALENCE[s])):
            return False
    short = {i: STANDARD_VALENCE.get(s, 0) - degree[i] for i, s in symbols.items()}
    double = [b for b in bonds if all(short[i] > 0 for i in b)]
    for orders in product((0, 1, 2), repeat=len(double)):
        left = dict(short)
        for (i, j), k in zip(double, orders):
            left[i] -= k
            left[j] -= k
        if all(left[i] >= 0 if short[i] > 0 and i in free else left[i] <= 0
               and (left[i] == 0 or short[i] <= 0) for i in symbols):
            return True
    return False


def _one_piece(edges, links):
    piece, rest = set(edges[0]), [*edges[1:], *links]
    while any(set(e) & piece and not set(e) <= piece for e in rest):
        piece |= {i for e in rest if set(e) & piece for i in e}
    return all(set(e) <= piece for e in edges)


@pytest.mark.parametrize("molecules", [(WATER, HCL), (ALANE, WATER),
                                       (SILANE, WATER), (ETHYLENE, HCL)])
def test_every_step_of_an_exhaustive_search_is_found(molecules):
    symbols, bonds = _together(*molecules)
    pairs = [p for p in combinations(symbols, 2) if p not in bonds]

    def pi(present):
        return [b for b in present if all(
            sum(i in p for p in present) < STANDARD_VALENCE.get(symbols[i], 0) for i in b)]

    expected = set()
    for n, m in product(range(3), repeat=2):
        for broken in combinations(sorted(bonds), n):
            kept = [b for b in bonds if b not in broken]
            for formed in combinations(pairs, m):
                after = kept + list(formed)
                if (n + m and _is_molecule(symbols, after)
                        and _one_piece(broken + formed, pi(bonds) + pi(after))):
                    expected.add((broken, formed))
    edits = list(enumerate_bond_edits(symbols, bonds, min_ring=3))
    assert {(e.broken, e.formed) for e in edits} <= expected
    assert sum(e.multiplicity for e in edits) == len(expected)


def test_interchangeable_atoms_only_change_how_many_are_listed():
    """Holding every atom switches the shortcut off: the same number of steps."""
    symbols, bonds = _together(ETHYLENE, HCL)
    short, n = _all_edits(symbols, bonds)
    full, m = _all_edits(symbols, bonds, held=symbols)
    assert n == m == len(full) and len(short) < len(full) / 2


def test_pi_bonds_need_no_third_bond_change():
    symbols, bonds = _together(ETHYLENE, HCL)
    found = {(e.broken, e.formed) for e in enumerate_bond_edits(symbols, bonds)}
    assert (((6, 7),), ((0, 6), (1, 7))) in found               # HCl adds to C=C
    butadiene = ("CCCC", [(0, 1), (1, 2), (2, 3)])
    carbons = {**STANDARD_VALENCE, "C": 2}       # two ends and two middles of CH: pi only
    assert unpaired_electrons({0: "C", 1: "C"}, [(0, 1)], carbons) == 0
    symbols, bonds = _together(butadiene, ("CC", [(0, 1)]))
    hydrogens = [(0, 2), (1, 1), (2, 1), (3, 2), (4, 2), (5, 2)]
    for c, k in hydrogens:
        for _ in range(k):
            bonds.append((c, len(symbols)))
            symbols[len(symbols)] = "H"
    ring = list(enumerate_bond_edits(symbols, bonds, breaks=0, active=range(6)))
    assert {e.formed for e in ring} >= {((0, 4), (3, 5)), ((0, 5), (3, 4))}


def test_shells_stay_closed_unless_asked():
    symbols, bonds = _together(WATER)
    assert not list(enumerate_bond_edits(symbols, bonds, forms=0))
    (homolysis,) = enumerate_bond_edits(symbols, bonds, breaks=1, forms=0,
                                        extra_unpaired=2)
    assert homolysis.multiplicity == 2
    assert unpaired_electrons({0: "C", 1: "O"}, [(0, 1)]) == 0
    assert unpaired_electrons({0: "O", 1: "H"}, [(0, 1)]) == 1


def test_a_lone_pair_binds_a_metal_and_nothing_else():
    symbols, bonds = _together(ALANE, WATER)
    adducts = list(enumerate_bond_edits(symbols, bonds, breaks=0, forms=1))
    assert [e.formed for e in adducts] == [((0, 4),)]
    symbols, bonds = _together(SILANE, WATER)
    assert not list(enumerate_bond_edits(symbols, bonds, breaks=0))
    # five-coordinate silicon and three-coordinate oxygen, when admitted
    assert list(enumerate_bond_edits(symbols, bonds, breaks=0,
                                     max_bonds={"Si": 5, "O": 3}))


def test_unrelated_changes_are_not_one_step():
    symbols, bonds = _together(ALANE, ALANE, WATER, WATER)
    for e in enumerate_bond_edits(symbols, bonds, breaks=0):
        assert len(e.formed) == 1 or set(e.formed[0]) & set(e.formed[1])


def test_atoms_out_of_reach_do_not_bond():
    symbols, bonds = _together(SILANE, WATER)
    apart = enumerate_bond_edits(symbols, bonds,
                                 formable=lambda i, j: (i < 5) == (j < 5))
    assert all((i < 5) == (j < 5) for e in apart for i, j in e.formed)
