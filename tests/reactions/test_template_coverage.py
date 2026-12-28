"""Every product of every reaction template is also a product of the family
without templates, :class:`~srxnkit.reactions.BondChange`.

Each system is enumerated with templates to depth 1 or 2; from every state so
reached, each template product must be among the states one bond change leads
to, by canonical key.  A template that yields nothing fails, so none passes
unseen.  A hydrogen bond is no bond change:
:class:`~srxnkit.reactions.HydrogenBondAdsorption` leaves the bonds as they are.
"""

from __future__ import annotations

from collections import Counter

import pytest
from every_case import every
from hydroxyl_ring import (
    FRAMEWORK,
    ether,
    ethyl_acetate,
    methylimido_chloride,
    mo_amido_imido,
    ring_operations,
    ring_surface,
    ticl4,
    tma,
)
from test_haptic_ligands import cp_zr_cl3

from srxnkit.networks import canonical_key, enumerate_gas_network, enumerate_network
from srxnkit.networks.from_structures import (
    coadsorbed_families,
    default_families,
    gas_families,
    organic_families,
)
from srxnkit.reactions import (
    BondChange,
    Homolysis,
    HydrogenBondAdsorption,
    HydrogenTransfer,
    Molecule,
)
from srxnkit.reactions.gas_families import gas_valid, radical_valid


def molecule(symbols, bonds, center=0):
    return Molecule.from_graph({"symbols": dict(enumerate(symbols)), "bonds": bonds}, center)


def alkane_of_titanium():
    """Cl2Ti(H)(C2H5)."""
    return molecule(["Ti", "Cl", "Cl", "H", "C", "C", *"HHHHH"],
                    [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (4, 6), (4, 7),
                     (5, 8), (5, 9), (5, 10)])


def zirconocene_chloride():
    symbols, bonds = cp_zr_cl3()
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, 0)


WATER = molecule("OHH", [(0, 1), (0, 2)])
HCL = molecule(["H", "Cl"], [(0, 1)])
AMMONIA = molecule("NHHH", [(0, 1), (0, 2), (0, 3)])


def composition(state) -> tuple:
    """What equal states must share; cheaper to compare than their keys."""
    symbols = state.symbols
    return (state.gas, len(state.contacts),
            tuple(sorted(tuple(sorted((symbols[i], symbols[j]))) for i, j in state.bonds)))


def unreproduced(net, changes, valid=lambda state: True) -> tuple:
    """``(steps by family, those no bond change reproduces)``."""
    steps, missing = Counter(), []
    for source in {edge.source for edge in net.edges}:
        edges = [edge for edge in net.edges if edge.source == source]
        steps.update(edge.family for edge in edges)
        wanted = {edge.target for edge in edges}
        alike = {composition(net.states[k]) for k in wanted}
        for _, new in changes.moves(net.states[source], net.context):
            child = net.context.released(new)
            if child is not None and composition(child) in alike and valid(child):
                wanted.discard(canonical_key(child, net.framework, net.permutations))
                if not wanted:
                    break
        missing += [edge for edge in edges if edge.target in wanted]
    return steps, missing


GAS = {
    "titanium chloride and water": ((ticl4(), WATER), 2),
    "an alkyl hydride": ((alkane_of_titanium(),), 2),
    "an amido imido complex": ((mo_amido_imido(),), 1),
    "an ester": ((ethyl_acetate(),), 1),
    "an ether on aluminum": ((tma(), ether()), 1),
    "a cyclopentadienyl and an acid": ((zirconocene_chloride(), HCL), 1),
}
#: molecules on the hydroxyls of a ring of Al, the families, and the depth
SURFACE = {
    "titanium chloride": (
        (ticl4(),), default_families(ticl4(), parent="O", terminal="H", acceptors=("Al",)), 2),
    "an imido complex": (
        (methylimido_chloride(),),
        default_families(methylimido_chloride(), parent="O", terminal="H",
                         acceptors=("Al",), reach=5), 2),
    "a cyclopentadienyl": (
        (zirconocene_chloride(),),
        default_families(zirconocene_chloride(), parent="O", terminal="H",
                         acceptors=("Al",)), 1),
    "an ether, hydrogen bonded": (
        (ether(),), organic_families(ether(), parent="O"), 2),
    "a precursor beside an amine": (
        (ticl4(), AMMONIA),
        coadsorbed_families((ticl4(), AMMONIA), parent="O", acceptors=("Al",)), 2),
}


SLOW = {"an ether, hydrogen bonded", "an imido complex", "a precursor beside an amine", "a cyclopentadienyl", "titanium chloride"}


def on_the_ring(families, depth, **changed):
    return enumerate_network(ring_surface(), families, framework=FRAMEWORK,
                             permutations=ring_operations(), max_depth=depth, **changed)


@every("system", GAS)
def test_gas_phase_templates_are_bond_changes(system):
    molecules, depth = GAS[system]
    net = enumerate_gas_network(molecules, gas_families(), max_depth=depth)
    steps, missing = unreproduced(net, BondChange(reach=5, bimolecular=True), gas_valid)
    assert steps and not missing


def test_homolysis_is_a_bond_change_that_leaves_two_electrons():
    net = enumerate_gas_network([tma()], [Homolysis()], max_depth=1, allow_radicals=True)
    steps, missing = unreproduced(net, BondChange(extra_unpaired=2), radical_valid)
    assert steps["homolysis"] and not missing
    assert unreproduced(net, BondChange(), radical_valid)[1]


def test_no_gas_phase_template_goes_untried():
    seen = {edge.family for molecules, _ in GAS.values()
            for edge in enumerate_gas_network(molecules, gas_families(), max_depth=1).edges}
    assert seen == {family.name for family in gas_families()} - {"dissociation"}
    net = enumerate_gas_network(*GAS["titanium chloride and water"][:1], gas_families(),
                                max_depth=2)
    assert any(edge.family == "dissociation" for edge in net.edges)


@pytest.mark.parametrize("system", [
    pytest.param(name, marks=pytest.mark.slow if name in SLOW else ()) for name in SURFACE])
def test_surface_templates_are_bond_changes(system):
    molecules, families, depth = SURFACE[system]
    net = on_the_ring(families, depth)
    steps, missing = unreproduced(net, BondChange(molecules=molecules, reach=7))
    held = HydrogenBondAdsorption.name
    assert set(steps) - {held}
    assert not [step for step in missing if step.family != held]


def test_a_water_on_a_metal_takes_no_third_hydrogen():
    transfer = HydrogenTransfer(donors=("O",), acceptors=("O",), reach=3)
    net = on_the_ring([transfer], 3)
    assert len(net.states) > 2
    for state in net.states.values():
        for i, symbol in state.atoms:
            if symbol == "O":
                assert sum(state.symbols[k] == "H" for k in state.neighbors[i]) <= 2


def test_separate_molecules_bond_only_when_they_may_meet():
    apart = enumerate_gas_network([ticl4(), WATER], [BondChange()], max_depth=1)
    meeting = enumerate_gas_network([ticl4(), WATER], [BondChange(bimolecular=True)],
                                    max_depth=1)
    assert not [s for s in apart.states.values() if len(s.components()) == 1]
    assert [s for s in meeting.states.values() if len(s.components()) == 1]
