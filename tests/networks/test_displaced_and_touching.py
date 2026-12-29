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
from srxnkit.networks.from_structures import touching_atoms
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
