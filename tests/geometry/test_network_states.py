"""Structures of network states built from their graphs, nothing relaxed:
TiCl4 on two hydroxyls of a frozen Al slab, an ether on a hydrogen bond, a
metal adsorbate over a metal surface."""

from __future__ import annotations

import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

from srxnkit.geometry import half_reaction_network
from srxnkit.geometry.network_states import build_structure, state_of

TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [1.27, 1.27, 1.27], [-1.27, -1.27, 1.27],
                                  [-1.27, 1.27, -1.27], [1.27, -1.27, -1.27]])


def _hydroxylated():
    slab = fcc111("Al", size=(3, 3, 2), vacuum=8.0)
    x = slab.get_positions()
    tops = [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1]
    n0 = len(slab)
    for i in (tops[0], tops[4]):
        slab += Atoms("OH", positions=[x[i] + [0, 0, 1.9], x[i] + [0, 0, 2.87]])
    slab.set_constraint(FixAtoms(indices=list(range(n0)) + [n0, n0 + 2]))
    return slab


def test_the_embedded_adduct_has_its_graph():
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=1)
    adduct = next(e.target for e in net.edges if e.family == "molecular_adsorption")
    _, _, _, after = net.moves(net.root, adduct)[0]
    atoms, ids, mismatch = build_structure(slab, net.states[net.root], after,
                                           net.framework, molecule=TICL4)
    assert mismatch == 0
    assert net.key(state_of(atoms, ids, after.gas, net.framework)) == adduct


def test_a_physisorbed_molecule_is_built_on_its_hydrogen_bond():
    """The contact is embedded at the hydrogen-bond distance and read back:
    the molecule is not released and the state's key is recovered."""
    from srxnkit.geometry.network_states import HYDROGEN_BOND_A
    ether = Atoms("OCCHHHHHH", positions=[
        [0, 0, 0], [1.17, 0.79, 0], [-1.17, 0.79, 0],
        [1.17, 1.45, 0.89], [1.17, 1.45, -0.89], [2.06, 0.15, 0],
        [-1.17, 1.45, 0.89], [-1.17, 1.45, -0.89], [-2.06, 0.15, 0]])
    slab = _hydroxylated()
    net = half_reaction_network(slab, ether, max_depth=1)
    phys = next(e.target for e in net.edges if e.family == "hydrogen_bond_adsorption")
    _, _, _, after = net.moves(net.root, phys)[0]
    atoms, ids, mismatch = build_structure(slab, net.states[net.root], after,
                                           net.framework, molecule=ether)
    assert mismatch == 0
    ((a, h),) = after.contacts
    d = atoms.get_distance(ids.index(a), ids.index(h), mic=True)
    assert abs(d - HYDROGEN_BOND_A) < 0.3
    got = state_of(atoms, ids, after.gas, net.framework)
    assert got.contacts and net.key(got) == phys


def test_allow_metal_surface_bonds_preserves_metal_metal_adsorption():
    """On bare metal substrates, allow_metal_surface_bonds=True keeps an
    adsorbate metal bonded to a slab metal atom instead of dropping it."""
    slab = fcc111("Al", size=(2, 2, 2), vacuum=8.0)
    top_z = slab.get_positions()[:, 2].max()
    top_xy = slab.get_positions()[0, :2]
    adsorbed = slab + Atoms("Ti", positions=[[top_xy[0], top_xy[1], top_z + 2.4]])
    ids = list(range(len(adsorbed)))
    fw = set(range(len(slab)))
    ti_id = len(slab)
    oxide_mode = state_of(adsorbed, ids, (), fw, released=False,
                          allow_metal_surface_bonds=False)
    metal_mode = state_of(adsorbed, ids, (), fw, released=False,
                          allow_metal_surface_bonds=True)
    assert not oxide_mode.neighbors[ti_id]
    assert metal_mode.neighbors[ti_id]


def test_every_state_gets_a_structure_without_a_calculator():
    from srxnkit.geometry import network_structures
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=2)
    built = network_structures(net, slab, {"Cl4Ti": TICL4})
    assert set(built) == set(net.states)
    assert built[net.root]["changed"] == []
    for key, b in built.items():
        st = net.states[key]
        assert [a.symbol for a in b["atoms"]] == [st.symbols[i] for i in b["ids"]]
        if key != net.root:
            assert any(i >= len(slab) for i in b["changed"])   # the molecule's atoms
