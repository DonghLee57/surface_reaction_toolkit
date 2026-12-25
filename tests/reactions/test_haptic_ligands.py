"""A ligand that holds its metal by a pi system leaves, or stays, as one."""

from __future__ import annotations

from itertools import pairwise

import pytest
from hydroxyl_ring import FRAMEWORK, ring_surface

from srxnkit.graphs.bonds import haptic_donors
from srxnkit.networks import enumerate_gas_network, enumerate_network
from srxnkit.reactions import (
    BondChange,
    BondMetathesis,
    Dissociation,
    DissociativeAdsorption,
    HapticityChange,
    LigandExchange,
    MolecularAdsorption,
    Molecule,
    NetworkState,
    ReductiveElimination,
    molecules_of,
)

RING = range(1, 6)


def cp_zr_cl3():
    symbols = {0: "Zr", **{i: "C" for i in RING}, **{i + 5: "H" for i in RING},
               11: "Cl", 12: "Cl", 13: "Cl"}
    bonds = [(0, i) for i in (*RING, 11, 12, 13)] + [(i, i + 5) for i in RING]
    return symbols, bonds + [(i, i % 5 + 1) for i in RING]


def _state(symbols, bonds):
    return NetworkState.from_graph(symbols, bonds)


def _with_hydrogen_chloride(symbols, bonds):
    n = max(symbols) + 1
    return _state({**symbols, n: "H", n + 1: "Cl"}, [*bonds, (n, n + 1)])


def ethene_on(extra):
    """Zr with an ethene lying on it and the atom ``extra``."""
    symbols = {0: "Zr", 1: "C", 2: "C", **{i: "H" for i in range(3, 7)}, 7: extra, 8: "Cl"}
    return symbols, [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (0, 7), (0, 8)]


def _haptic(state):
    """Zr-C bonds of every state of a network."""
    (zr,) = [i for i, s in state.atoms if s == "Zr"]
    return sum(state.symbols[j] == "C" for j in state.neighbors[zr])


def _products(state, *families):
    net = enumerate_gas_network([state], list(families), max_depth=1)
    return [s for k, s in net.states.items() if k != net.root]


def test_the_donors_of_a_pi_system_are_one_group():
    s = _state(*cp_zr_cl3())
    assert s.donors(0, 3) == frozenset(RING)
    assert s.donors(0, 11) == {11}
    assert s.coordination(0) == 4 and s.coordination(1) == 4
    # an ethane-1,2-diamine: two nitrogens apart, each a bond of its own
    symbols = {0: "Zr", 1: "N", 2: "C", 3: "C", 4: "N"}
    near = {0: {1, 4}, 1: {0, 2}, 2: {1, 3}, 3: {2, 4}, 4: {0, 3}}
    assert haptic_donors(0, 1, symbols, near) == {1}


def test_a_cyclopentadienyl_is_exchanged_for_a_surface_oxygen():
    molecule = Molecule.from_graph(dict(zip(("symbols", "bonds"), cp_zr_cl3())), 0)
    net = enumerate_network(ring_surface(), [
        MolecularAdsorption(molecule), LigandExchange(centers=("Zr",))], framework=FRAMEWORK, max_depth=2)
    released = [s for s in net.states.values() if dict(s.gas).get("C5H6")]
    assert released and all(_haptic(s) == 0 for s in released)
    assert any(dict(s.gas).get("ClH") and _haptic(s) == 5 for s in net.states.values())


def test_a_cyclopentadienyl_moves_to_the_surface_whole():
    molecule = Molecule.from_graph(dict(zip(("symbols", "bonds"), cp_zr_cl3())), 0)
    net = enumerate_network(ring_surface(), [
        DissociativeAdsorption(molecule, acceptors=("Al",), reach=3)], framework=FRAMEWORK, max_depth=1)
    counts = {_haptic(s) for k, s in net.states.items() if k != net.root}
    assert counts == {0, 5}                     # the ring moved, or a chlorine did


@pytest.mark.parametrize("family", [BondMetathesis(), BondChange()])
def test_a_proton_takes_the_ring_off_in_the_gas(family):
    if family.name == "bond_change":            # joins no separate molecules
        symbols, bonds = cp_zr_cl3()            # so the H is on the metal
        start = _state({**symbols, 14: "H"}, [*bonds, (0, 14)])
    else:
        start = _with_hydrogen_chloride(*cp_zr_cl3())
    products = _products(start, family)
    assert any("C5H6" in molecules_of(s) and _haptic(s) == 0 for s in products)
    if family.name != "bond_change":            # which has the ring slip as well
        assert {_haptic(s) for s in products} <= {0, 5}


def test_an_alkene_leaves_whole_and_gains_a_hydrogen_as_an_alkyl():
    left, = _products(_state(*ethene_on("H")), Dissociation())
    assert molecules_of(left) == ("C2H4", "ClHZr")
    products = _products(_state(*ethene_on("H")), ReductiveElimination())
    ethyl = [s for s in products if molecules_of(s) == ("C2H5ClZr",)]
    assert ethyl and all(_haptic(s) == 1 for s in ethyl)


def test_a_limit_on_the_metal_counts_the_ring_once():
    molecule = Molecule.from_graph(dict(zip(("symbols", "bonds"), cp_zr_cl3())), 0)

    def adducts(limit):
        return len(enumerate_network(ring_surface(), [MolecularAdsorption(molecule)],
                                     framework=FRAMEWORK, max_depth=1,
                                     max_degree={"Zr": limit}).states) - 1
    assert adducts(5) > 0 and adducts(4) == 0


def _slips(symbols, bonds):
    return {(_haptic(s), molecules_of(s)) for s in _products(_state(symbols, bonds),
                                                            HapticityChange())}


def _on_zirconium(carbons, bonds, held, hydrogens):
    """A hydrocarbon on ZrCl by the atoms ``held``; ``hydrogens`` of each carbon."""
    symbols = {0: "Zr", 90: "Cl", **{i: "C" for i in carbons}}
    pairs = [(0, 90), *bonds, *((0, i) for i in held)]
    for i, n in zip(carbons, hydrogens):
        for k in range(n):
            symbols[100 + 10 * i + k] = "H"
            pairs.append((i, 100 + 10 * i + k))
    return symbols, pairs


def test_a_ring_slips_by_electron_pairs_and_back():
    assert {n for n, _ in _slips(*cp_zr_cl3())} == {3, 1}
    symbols, bonds = cp_zr_cl3()
    sigma = [b for b in bonds if b[0] != 0 or b[1] in (1, 11, 12, 13)]
    assert {n for n, _ in _slips(symbols, sigma)} == {3, 5}
    net = enumerate_gas_network([_state(symbols, bonds)], [HapticityChange()], max_depth=2)
    edges = {(e.source, e.target) for e in net.edges}
    assert len(net.states) == 3 and edges == {(b, a) for a, b in edges}


@pytest.mark.parametrize("carbons, held, hydrogens, reached", [
    ((1, 2, 3), (1, 2, 3), (2, 1, 2), {1}),                    # allyl
    ((1, 2, 3, 4), (1, 2, 3, 4), (2, 1, 1, 2), {2}),           # butadiene
    ((1, 2), (1, 2), (2, 2), set()),                           # ethene
    ((1, 2), (1,), (1, 2), set()),                             # vinyl: a sigma bond
])
def test_open_pi_systems_slip_by_their_electron_pairs(carbons, held, hydrogens, reached):
    chain = list(pairwise(carbons))
    assert {n for n, _ in _slips(*_on_zirconium(carbons, chain, held, hydrogens))} == reached


def test_arenes_slip_and_a_phenyl_does_not():
    ring = [(i, i % 6 + 1) for i in range(1, 7)]
    six = tuple(range(1, 7))
    assert {n for n, _ in _slips(*_on_zirconium(six, ring, six, (1,) * 6))} == {4, 2}
    assert _slips(*_on_zirconium(six, ring, (1,), (0, 1, 1, 1, 1, 1))) == set()


def test_cyclopentadiene_comes_back_as_an_eta_5_ring():
    """The reverse of the protonolysis: a C-H of the diene gives a sigma-bound
    ring, which slips."""
    ring = [(i, i % 5 + 1) for i in range(1, 6)]
    diene = {**{i: "C" for i in range(1, 6)}, **{i + 5: "H" for i in range(1, 6)}, 11: "H"}
    symbols = {0: "Zr", **diene, 12: "Cl", 13: "Cl", 14: "Cl", 15: "Cl"}
    bonds = [*ring, *((i, i + 5) for i in range(1, 6)), (1, 11),
             *((0, i) for i in range(12, 16))]
    net = enumerate_gas_network([_state(symbols, bonds)],
                                [BondMetathesis(), HapticityChange()], max_depth=2)
    held = [s for s in net.states.values() if "C5H5Cl3Zr" in molecules_of(s)]
    assert {_haptic(s) for s in held} == {1, 3, 5}
