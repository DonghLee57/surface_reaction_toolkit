"""Molecules of the gas are told apart by their bonds, not by their formula."""

from __future__ import annotations

import random

import pytest
from hydroxyl_ring import FRAMEWORK, ether, graph, ring_operations, ring_surface

from srxnkit.networks import canonical_key, enumerate_network
from srxnkit.reactions import (
    BondChange,
    HydrogenBondAdsorption,
    Molecule,
    NetworkState,
    closed_shell,
    gas_species,
    named_ledger,
    release,
)


def linear(symbols, bonds):
    return Molecule.from_graph({"symbols": dict(enumerate(symbols)), "bonds": bonds}, 0)


ETHANOL = graph("CCO", [(0, 1), (1, 2)])
HCN = linear("HCN", [(0, 1), (1, 2)])
HNC = linear("HNC", [(0, 1), (1, 2)])
#: pairs of one formula; the last cannot be told apart by refined colors alone
ISOMERS = {
    "ethanol, dimethyl ether": (ETHANOL, ether()),
    "HCN, HNC": (HCN, HNC),
    "propanol, isopropanol": (graph("CCCO", [(0, 1), (1, 2), (2, 3)]),
                              graph("CCCO", [(0, 1), (1, 2), (1, 3)])),
    "cyclopropane, propene": (
        graph("CCC", [(0, 1), (1, 2), (0, 2)]),
        linear("CCCHHHHHH", [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5),
                             (2, 6), (2, 7), (2, 8)])),
    "decalin, bicyclopentyl": (
        graph("C" * 10, [(i, (i + 1) % 10) for i in range(10)] + [(0, 5)]),
        graph("C" * 10, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
                         (5, 6), (6, 7), (7, 8), (8, 9), (9, 5), (0, 5)])),
}


def renumbered(molecule, rng):
    ids = list(molecule.symbols)
    to = dict(zip(ids, rng.sample(range(100), len(ids))))
    return ({to[i]: s for i, s in molecule.symbols.items()},
            [(to[i], to[j]) for i, j in molecule.bonds])


@pytest.mark.parametrize("pair", ISOMERS)
def test_isomers_differ_and_numberings_do_not(pair):
    one, other = ISOMERS[pair]
    assert one.formula == other.formula
    rng = random.Random(3)
    names = [{gas_species(*renumbered(m, rng)) for _ in range(20)} | {m.species}
             for m in (one, other)]
    assert len(names[0]) == len(names[1]) == 1 and names[0] != names[1]


@pytest.mark.parametrize("pair", ISOMERS)
def test_leaving_as_an_isomer_is_not_plain_desorption(pair):
    """The first molecule is held by a contact, turns into the second, leaves."""
    one, other = ISOMERS[pair]
    root = ring_surface()

    def left_as(molecule):
        base = root.next_id
        ids = {k: base + n for n, k in enumerate(molecule.symbols)}
        held = root.edit(add_atoms={ids[k]: s for k, s in molecule.symbols.items()},
                         form=[(ids[i], ids[j]) for i, j in molecule.bonds],
                         gas={one.species: -1})
        return release(held, FRAMEWORK)

    desorbed, isomerized = left_as(one), left_as(other)
    key = canonical_key(root, FRAMEWORK)
    assert canonical_key(desorbed, FRAMEWORK) == key and desorbed.ledger == {}
    assert canonical_key(isomerized, FRAMEWORK) != key
    assert isomerized.ledger == {one.species: -1, other.species: 1}
    assert isomerized.gas == () and isomerized.balance() == root.balance()
    assert sorted(named_ledger(isomerized.ledger).values()) == [-1, 1]
    # the ledger given to another state keeps all of it
    again = NetworkState.from_graph(root.symbols, root.bonds, isomerized.ledger)
    assert canonical_key(again, FRAMEWORK) == canonical_key(isomerized, FRAMEWORK)


@pytest.mark.slow
def test_a_network_reaches_the_isomer_and_the_empty_surface_apart():
    families = [HydrogenBondAdsorption(HCN), BondChange(reach=3)]
    net = enumerate_network(ring_surface(), families, framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=2)
    bare = [k for k, s in net.states.items() if len(s.atoms) == 12 and not s.gas]
    assert net.root in bare
    turned = [net.states[k].ledger for k in bare if k != net.root]
    assert {HCN.species: -1, HNC.species: 1} in turned
    (key,) = [k for k in bare if net.states[k].ledger == {HCN.species: -1, HNC.species: 1}]
    assert "CHN[" in net.describe(key)


def test_a_dose_that_left_as_its_isomer_is_still_taken():
    family = HydrogenBondAdsorption(HCN)
    net = enumerate_network(ring_surface(), [family], framework=FRAMEWORK, max_depth=1)
    root = net.states[net.root]
    gone = root.edit(gas={HCN.species: -1, HNC.species: 1})
    assert list(family.moves(root, net.context)) and not list(family.moves(gone, net.context))


def test_carbon_monoxide_and_isocyanides_are_closed_shell():
    for symbols, bonds in (("CO", [(0, 1)]), ("HNC", [(0, 1), (1, 2)])):
        state = NetworkState.from_graph(dict(enumerate(symbols)), bonds)
        assert closed_shell(state, state.symbols)
