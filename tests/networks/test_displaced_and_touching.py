"""Steps without templates that bonds alone do not reach: a surface group that leaves as
another takes its place, and ligands that meet in space."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import molecule

from srxnkit.geometry import network_structures
from srxnkit.graphs.bonds import graph_data
from srxnkit.graphs.roles import AtomRole, StructureRoles
from srxnkit.networks import enumerate_network, half_reaction_network
from srxnkit.networks.contacts import touching_atoms
from srxnkit.reactions import BondChange, NetworkState


def _silanol():
    """Si-O-H, the silicon held by three H that stand for the solid, and the roles."""
    x = [[0, 0, 0], [0, 0, 1.65], [0.9, 0, 1.95],
         *([1.40 * np.cos(t), 1.40 * np.sin(t), -0.49] for t in 2 * np.pi * np.arange(3) / 3)]
    slab = Atoms("SiOH4", positions=x, cell=[9, 9, 20], pbc=[True, True, False])
    return slab, StructureRoles.from_atoms({AtomRole.SUBSTRATE: [0, 3, 4, 5],
                                            AtomRole.REACTIVE_GROUP: [1, 2]})


def test_a_group_leaves_as_another_takes_its_place():
    """Si-OH + NH3 -> Si-NH2 + H2O, and nothing else happens to the silicon."""
    slab, roles = _silanol()
    given = dict(families="bond_change", max_depth=1, roles=roles)
    kept = half_reaction_network(slab, molecule("NH3"), **given)
    assert not any(s.gas_dict.get("H2O") for s in kept.states.values())
    net = half_reaction_network(slab, molecule("NH3"), displace_groups=True, **given)
    (key,) = (k for k, s in net.states.items() if s.gas_dict == {"H2O": 1, "H3N": -1})
    assert sorted(net.states[key].symbols[j] for j in net.states[key].neighbors[0]) == [
        "H", "H", "H", "N"]
    for state in net.states.values():
        assert {3, 4, 5} < state.neighbors[0] and len(state.neighbors[0]) == 4
    built = network_structures(net, slab, {"H3N": molecule("NH3")})
    assert built[key]["mismatched"] == 0


def test_the_templates_say_that_they_do_not_look():
    slab, roles = _silanol()
    for name in ("displace_groups", "touching"):
        with pytest.raises(ValueError, match=name):
            half_reaction_network(slab, molecule("NH3"), roles=roles, **{name: True})


def _two_methoxides(apart_A, turn=0.0):
    """Two Ti-O-CH3 side by side, the second turned about its Ti-O bond; a bond graph."""
    ligand = molecule("CH3OH")
    n = ligand.symbols.search("O")[0]
    (h,) = (i for i in ligand.symbols.search("H") if ligand.get_distance(i, n) < 1.2)
    ligand.positions -= ligand.positions[n]
    ligand.rotate(ligand.positions[h], "-z")
    ligand.symbols[h] = "Ti"
    ligand.positions[h] = [0, 0, -1.95]
    other = ligand.copy()
    other.rotate(turn, "z")
    other.positions += [apart_A, 0, 0]
    both = ligand + other
    g = graph_data(both)
    return both, NetworkState.from_graph(g["symbols"], g["bonds"])


def test_ligands_meet_in_space_whichever_way_they_point():
    size = len(molecule("CH3OH"))
    for apart_A, turn, meet in ((4.5, 0, True), (4.5, 90, True), (12.0, 0, False)):
        atoms, root = _two_methoxides(apart_A, turn)
        metals = {i for i, s in root.atoms if s == "Ti"}
        touch = touching_atoms(atoms, root, root.symbols)
        first = [i for i in root.symbols if i < size]
        hydrogen = [i for i in first if root.symbols[i] == "H"]
        (donor,) = (i for i, s in root.atoms if s == "O" and i >= size)
        assert all(touch.joined(root, h, donor) is meet for h in hydrogen)
        assert not metals & touch.pairs.keys()

        steps = {}
        for name, some in (("bonds", None), ("space", touch)):
            net = enumerate_network(root, [BondChange(breaks=1, forms=1, reach=3)],
                                    framework=metals, touching_atoms=some, max_depth=1)
            steps[name] = {k for k, s in net.states.items()
                           if any(root.symbols[j] == "H" for j in s.neighbors[donor])}
        assert not steps["bonds"] and bool(steps["space"]) is meet

    # an atom whose piece has changed is not where it was
    (oxygen,) = (i for i in first if root.symbols[i] == "O")
    atoms, root = _two_methoxides(4.5)
    touch = touching_atoms(atoms, root, root.symbols)
    carbon = next(i for i in root.neighbors[oxygen] if root.symbols[i] == "C")
    changed = root.edit(break_=[(oxygen, carbon)])
    assert not any(touch.joined(changed, h, donor) for h in hydrogen)


def test_what_hangs_from_an_atom_held_at_several_places_turns():
    """Two CH3-SiH(OTi)2 side by side, each silicon held through two oxygens: its methyl
    turns about the carbon, 1.09 A to the H, and the silicon stays where it is."""
    one = Atoms("SiCH3HO2Ti2", positions=[
        [0, 0, 0], [0, 0, 1.87], [1.03, 0, 2.23], [-0.51, 0.89, 2.23], [-0.51, -0.89, 2.23],
        [0, 1.40, -0.49], [1.34, -0.77, -0.55], [-1.34, -0.77, -0.55],
        [2.70, -0.77, -1.95], [-2.70, -0.77, -1.95]])
    n = len(one)
    # to the carbon beside it an H gets 1.09 + 1.20 + 1.70 = 3.99 A, to an H there 4.58 A
    for apart_A, to_carbon, to_hydrogen in ((3.9, True, True), (4.3, False, True),
                                            (4.7, False, False)):
        other = one.copy()
        other.positions += [0, apart_A, 0]
        g = graph_data(one + other)
        root = NetworkState.from_graph(g["symbols"], g["bonds"])
        assert len(root.bonds) == 2 * (n - 1)
        touch = touching_atoms(one + other, root, root.symbols)
        for h in (2, 3, 4):
            assert touch.joined(root, h, 1 + n) is to_carbon
            assert all(touch.joined(root, h, k + n) is to_hydrogen for k in (2, 3, 4))
        assert touch.joined(root, 0, n) is (apart_A <= 4.2)       # two radii of silicon
        # an atom whose piece has changed is not where it was
        changed = root.edit(break_=[(0, 5)])
        assert not touch.joined(changed, 2, 2 + n)


def test_ligands_that_do_not_quite_meet_do_with_slack():
    size = len(molecule("CH3OH"))
    atoms, root = _two_methoxides(5.2)
    metals = {i for i, s in root.atoms if s == "Ti"}
    (donor,) = (i for i, s in root.atoms if s == "O" and i >= size)
    for slack_A, meet in ((0.0, False), (0.8, True)):
        net = enumerate_network(
            root, [BondChange(breaks=1, forms=1, reach=3)], framework=metals, max_depth=1,
            touching_atoms=touching_atoms(atoms, root, root.symbols, slack_A=slack_A))
        assert any(root.symbols[j] == "H" for s in net.states.values()
                   for j in s.neighbors[donor]) is meet
    for wrong in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="slack_A"):
            touching_atoms(atoms, root, root.symbols, slack_A=wrong)


def test_a_metal_takes_no_more_bonds_than_it_is_given():
    slab, roles = _silanol()
    chloride = Atoms("TiCl4", positions=[[0, 0, 0], [1.25, 1.25, 1.25], [-1.25, -1.25, 1.25],
                                         [-1.25, 1.25, -1.25], [1.25, -1.25, -1.25]])
    most = {}
    for limit in (None, {"Ti": 4}):
        net = half_reaction_network(slab, chloride, families="bond_change", max_depth=1,
                                    roles=roles, max_bonds=limit)
        most[bool(limit)] = max(len(s.neighbors[i]) for s in net.states.values()
                                for i, e in s.atoms if e == "Ti")
    assert most[False] > 4 and most[True] == 4


def test_settings_that_would_do_nothing_are_refused():
    slab, roles = _silanol()
    changes = dict(families="bond_change")
    for wrong, match in ((dict(changes, touching_slack_A=0.5), "touching=True"),
                         (dict(changes, touching=True, touching_slack_A=float("nan")), "finite"),
                         (dict(changes, touching=True, touching_slack_A=-0.5), "finite"),
                         (dict(max_bonds={"Ti": 4}), "max_bonds needs"),
                         (dict(families=[BondChange()], max_bonds={"Ti": 4}), "max_bonds needs"),
                         (dict(changes, max_bonds={"Ti": 0}), "whole numbers"),
                         (dict(changes, max_bonds={"Ti": 4.5}), "whole numbers")):
        with pytest.raises(ValueError, match=match):
            half_reaction_network(slab, molecule("NH3"), roles=roles, **wrong)
