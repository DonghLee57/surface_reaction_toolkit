"""Steps over a metal: the surface is one partner, the site is chosen after."""

import pytest

from srxnkit.networks import (
    contract_surface,
    place_step,
    surface_sites,
    surface_steps,
)

# a rhombus of four metal atoms, 0-1-2 and 1-2-3 its two hollows
TOP = {0: "Pt", 1: "Pt", 2: "Pt", 3: "Pt"}
METAL = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]


def _kinds(edits, symbols):
    def side(bonds):
        return tuple(sorted("".join(sorted(symbols[i] for i in b)) for b in bonds))
    return {(side(e.broken), side(e.formed)): e.multiplicity for e in edits}


def test_methane_on_a_metal_gives_methyl_and_hydrogen():
    symbols = {**TOP, 4: "C", 5: "H", 6: "H", 7: "H", 8: "H"}
    steps = surface_steps(symbols, METAL + [(4, k) for k in range(5, 9)], TOP)
    kinds = _kinds(steps, symbols)
    assert kinds[("CH",), ("CPt", "HPt")] == 4              # any of the four C-H
    assert all("PtPt" not in formed for _, formed in kinds)


def test_an_oxygen_leaves_its_hollow_in_one_change():
    symbols = {**TOP, 4: "C", 5: "O", 6: "O"}
    bonds = METAL + [(3, 4), (4, 5), (0, 6), (1, 6), (2, 6)]
    steps = surface_steps(symbols, bonds, TOP)
    kinds = _kinds(steps, symbols)
    assert (("CPt", "OPt"), ("CO",)) in kinds                # CO + O -> CO2(g)
    assert len(steps) < 25
    oxidation = next(e for e in steps if not any(0 in b for b in e.formed)
                     and len(e.broken) == 2 and e.formed == ((4, 6),))
    (placed,) = place_step(oxidation, bonds, TOP, surface_sites(METAL, TOP))
    assert placed.broken == ((0, 6), (1, 6), (2, 6), (3, 4)) and placed.formed == ((4, 6),)


def test_sites_are_sets_of_mutually_bonded_atoms():
    sites = surface_sites(METAL, TOP)
    assert [len(s) for s in sites].count(1) == 4 and [len(s) for s in sites].count(2) == 5
    assert [s for s in sites if len(s) == 3] == [(0, 1, 2), (1, 2, 3)]


def test_landing_atoms_take_different_free_sites():
    symbols = {**TOP, 4: "H", 5: "H", 6: "O"}
    bonds = METAL + [(4, 5), (0, 6), (1, 6), (2, 6)]
    split = next(e for e in surface_steps(symbols, bonds, TOP)
                 if e.broken == ((4, 5),) and len(e.formed) == 2 and all(0 in b for b in e.formed))
    placed = list(place_step(split, bonds, TOP, [(0, 1, 2), (1, 2, 3), (0,)]))
    assert len(placed) == 2                                 # the filled hollow is left out


def test_a_shifted_adsorbate_is_the_same_state():
    symbols = {**TOP, 4: "O"}
    a = contract_surface(symbols, METAL + [(0, 4), (1, 4), (2, 4)], TOP)
    b = contract_surface(symbols, METAL + [(1, 4), (3, 4)], TOP)
    assert a == b


def test_a_covalent_surface_is_not_contracted():
    with pytest.raises(ValueError, match="only metal"):
        contract_surface({0: "Si", 1: "O"}, [(0, 1)], [0])
