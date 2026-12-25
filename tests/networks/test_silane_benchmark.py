"""Pyrolysis of silane and disilane: the steps a network finds against the
published mechanism.

The reference is table 3 of M. T. Swihart and S. L. Girshick, J. Phys. Chem. B
103, 64 (1999): H2 and silylenes leave silanes and silenes by 1,1-elimination,
silylenes insert into Si-H and H-H, a silylene turns into its silene, a ring
opens to a silylene; built on the mechanism of P. Ho, M. E. Coltrin and W. G.
Breiland, J. Phys. Chem. 98, 10138 (1994).  How many equivalent ways a step has
is counted by hand, and the states two silicon atoms allow are listed by a
search of its own.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from srxnkit.networks import enumerate_gas_network
from srxnkit.networks.from_structures import (
    BOND_CHANGE,
    gas_families,
    gas_phase_network,
)
from srxnkit.reactions import BondChange, Molecule, unpaired_electrons

SILICON = ("Si",)
RULES = {"families": gas_families(divalent=SILICON),
         "valence": [BondChange(bimolecular=True, reach=5, divalent=frozenset(SILICON),
                                min_ring=3)]}


def _silane(hydrogens, *bonds):
    """``hydrogens`` on each silicon, and the bonds between these."""
    symbols, bonds = ["Si"] * len(hydrogens), list(bonds)
    for i, n in enumerate(hydrogens):
        for _ in range(n):
            bonds.append((i, len(symbols)))
            symbols.append("H")
    return Molecule.from_graph({"symbols": dict(enumerate(symbols)), "bonds": bonds}, 0)


CHAIN = [(0, 1), (1, 2)]
SPECIES = {
    "H2": Molecule.from_graph({"symbols": {0: "H", 1: "H"}, "bonds": [(0, 1)]}, 0),
    "SiH4": _silane([4]), "SiH2": _silane([2]),
    "Si2H6": _silane([3, 3], (0, 1)),
    "H3SiSiH": _silane([3, 1], (0, 1)), "H2SiSiH2": _silane([2, 2], (0, 1)),
    "Si3H8": _silane([3, 2, 3], *CHAIN),
    "H3SiSiH2SiH": _silane([3, 2, 1], *CHAIN), "H3SiSiHSiH2": _silane([3, 1, 2], *CHAIN),
    "(SiH3)2Si": _silane([3, 0, 3], *CHAIN), "cyclo-Si3H6": _silane([2, 2, 2], *CHAIN, (0, 2)),
}


def _named(state):
    """The species of a state, sorted."""
    from srxnkit.reactions import gas_species
    names = {gas_species(m.symbols, m.bonds): name for name, m in SPECIES.items()}
    out = []
    for piece in state.components():
        inside = set(piece)
        species = gas_species({i: state.symbols[i] for i in piece},
                              [b for b in state.bonds if inside.issuperset(b)])
        out.append(names.get(species, species.formula))
    return tuple(sorted(out))


def _steps(reactants, rules, depth=1):
    """``{products: equivalent ways}`` of one step from ``reactants``."""
    net = enumerate_gas_network([SPECIES[r] for r in reactants], RULES[rules],
                                max_depth=depth, divalent=SILICON)
    assert net.verdicts[0].severity.name == "PASS"
    return {_named(net.states[e.target]): e.paths for e in net.edges if e.source == net.root}


#: reactants, products, ways forward and back
TABLE = [
    # two of four H; both H of H2 on one Si
    (["SiH4"], ["H2", "SiH2"], 6, 1),
    # two H of one of two SiH3
    (["Si2H6"], ["H2", "H3SiSiH"], 6, 1),
    # either Si takes one of the three H of the other; into any of four Si-H
    (["Si2H6"], ["SiH2", "SiH4"], 6, 4),
    # one of two H of the middle Si goes to either end; into any of four Si-H
    (["Si3H8"], ["H3SiSiH", "SiH4"], 4, 4),
    # an end loses an H to the middle (2 x 3), or the ends join and the middle
    # leaves; into any of six Si-H, and into the Si-Si, which only valence allows
    (["Si3H8"], ["Si2H6", "SiH2"], 7, {"families": 6, "valence": 7}),
    # silylene to silene: any H of the SiH3; back, any H of four
    (["H3SiSiH"], ["H2SiSiH2"], 3, 4),
    # an H of the SiH3 to the middle; into any of four Si-H of the disilene
    (["H3SiSiHSiH2"], ["H2SiSiH2", "SiH2"], None, None),
    # an H goes across one of three Si-Si, either way, from two; back, one of
    # the three H of the far end
    (["cyclo-Si3H6"], ["H3SiSiH2SiH"], 12, 3),
]


@pytest.mark.parametrize("rules", RULES)
@pytest.mark.parametrize("reactants, products, ways, back", TABLE,
                         ids=[f"{'+'.join(r)}-{'+'.join(p)}" for r, p, *_ in TABLE])
def test_the_steps_of_the_mechanism_and_their_reverse(reactants, products, ways, back, rules):
    for start, end, count in ((reactants, products, ways), (products, reactants, back)):
        found = _steps(start, rules)
        assert tuple(sorted(end)) in found
        count = count[rules] if isinstance(count, dict) else count
        if count is not None:
            assert found[tuple(sorted(end))] == count


def test_nothing_else_happens_to_a_silane_by_the_families():
    """1,1-eliminations only.  The 1,2-elimination of H2 from disilane, which has
    a much higher barrier, is a step valence allows: 3 x 3 ways."""
    assert _steps(["SiH4"], "families") == _steps(["SiH4"], "valence") == {("H2", "SiH2"): 6}
    by_family, by_valence = (_steps(["Si2H6"], rules) for rules in RULES)
    assert set(by_family) == {("H2", "H3SiSiH"), ("SiH2", "SiH4")}
    assert set(by_valence) - set(by_family) == {("H2", "H2SiSiH2")}
    assert by_valence["H2", "H2SiSiH2"] == 9
    assert set(_steps(["Si3H8"], "families")) == {
        ("SiH2", "Si2H6")[::-1], ("H3SiSiH", "SiH4"), ("H2", "H3SiSiH2SiH"),
        ("(SiH3)2Si", "H2")}


def _closed_states_of_two_silicon():
    """``(joined, H on one, H on the other)`` of every closed shell Si2H6 can
    break into, the other H in pairs: an Si shares what it lacks of four
    with the other, up to three bonds in all, or keeps two of it."""
    out = set()
    for joined, a, b in product((0, 1), range(5), range(5)):
        lacks = 4 - joined - a, 4 - joined - b
        if a > b or min(lacks) < 0 or a + b > 6 or (a + b) % 2:
            continue
        kept = [{n} | ({n - 2} if n >= 2 else set()) for n in lacks]
        if any(p == q and (p == 0 or joined and p <= 2) for p, q in product(*kept)):
            out.add((joined, a, b))
    return out


def test_every_closed_shell_state_of_disilane_is_reached_and_no_other():
    want = _closed_states_of_two_silicon()
    assert len(want) == 8
    net = enumerate_gas_network([SPECIES["Si2H6"]], RULES["valence"], max_depth=4,
                                divalent=SILICON)
    got = set()
    for state in net.states.values():
        on = [state.neighbors[i] for i in (0, 1)]
        got.add((int(1 in on[0]), *sorted(sum(state.symbols[j] == "H" for j in n)
                                          for n in on)))
    assert got == want and len(net.states) == 8
    # what goes forward goes back
    edges = {(e.source, e.target) for e in net.edges}
    assert edges == {(b, a) for a, b in edges}
    # the families reach no state that is not among them
    fewer = enumerate_gas_network([SPECIES["Si2H6"]], RULES["families"], max_depth=4,
                                  divalent=SILICON)
    assert set(fewer.states) <= set(net.states)
    assert {(e.source, e.target) for e in fewer.edges} <= edges


def test_silylenes_are_states_only_when_asked_for():
    assert len(enumerate_gas_network([SPECIES["SiH4"]], RULES["families"],
                                     max_depth=3).states) == 1
    with pytest.raises(ValueError, match="divalent"):
        enumerate_gas_network([SPECIES["SiH2"]], [], max_depth=1)
    with pytest.raises(ValueError, match="valence four"):
        enumerate_gas_network([SPECIES["SiH4"]], [], max_depth=1, divalent=("O",))
    electrons = {name: unpaired_electrons(m.symbols, m.bonds, divalent=SILICON)
                 for name, m in SPECIES.items()}
    assert not any(electrons.values())
    silyl, atom = _silane([3]), _silane([0])
    assert unpaired_electrons(silyl.symbols, silyl.bonds, divalent=SILICON) == 1
    assert unpaired_electrons(atom.symbols, atom.bonds, divalent=SILICON) == 2
    assert unpaired_electrons(SPECIES["SiH2"].symbols, SPECIES["SiH2"].bonds) == 2


@pytest.mark.parametrize("families", [None, BOND_CHANGE])
def test_from_structures_to_structures(families):
    """From the positions of disilane to a structure of each product."""
    pytest.importorskip("ase")
    from ase.build import molecule

    from srxnkit.geometry import build_structure, state_of
    disilane = molecule("Si2H6")
    net = gas_phase_network(disilane, families=families, divalent=SILICON, max_depth=1)
    source = net.states[net.root]
    assert len(net.states) == (3 if families is None else 4)
    for edge in net.edges:
        target = net.states[edge.target]
        atoms, ids, mismatched = build_structure(disilane, source, target, framework=())
        assert not mismatched
        assert state_of(atoms, ids).bonds == target.bonds
        assert np.isfinite(atoms.positions).all()
