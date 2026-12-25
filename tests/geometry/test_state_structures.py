"""Structures of network states built from their graphs, nothing relaxed:
TiCl4 on two hydroxyls of a frozen Al slab, an ether on a hydrogen bond, a
metal adsorbate over a metal surface."""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

from srxnkit.geometry import network_structures
from srxnkit.geometry.state_structures import (
    build_structure,
    placement_verdict,
    state_of,
)
from srxnkit.graphs.bonds import BOND_SCALE, covalent_distance
from srxnkit.networks import half_reaction_network
from srxnkit.numerics import minimum_image
from srxnkit.validation.verdicts import Severity

TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [1.27, 1.27, 1.27], [-1.27, -1.27, 1.27],
                                  [-1.27, 1.27, -1.27], [1.27, -1.27, -1.27]])


def _hydroxylated(frozen_oxygen=True):
    slab = fcc111("Al", size=(3, 3, 2), vacuum=8.0)
    x = slab.get_positions()
    tops = [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1]
    n0 = len(slab)
    for i in (tops[0], tops[4]):
        slab += Atoms("OH", positions=[x[i] + [0, 0, 1.9], x[i] + [0, 0, 2.87]])
    slab.set_constraint(FixAtoms(indices=list(range(n0)) + [n0, n0 + 2] * frozen_oxygen))
    return slab


def test_the_embedded_adduct_has_its_graph():
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=1)
    adduct = next(e.target for e in net.edges if e.family == "molecular_adsorption")
    _, _, _, after = net.moves(net.root, adduct)[0]
    atoms, ids, mismatch = build_structure(slab, net.states[net.root], after,
                                           net.framework, molecule=TICL4)
    assert mismatch == 0
    assert net.key(state_of(atoms, ids, after.ledger, net.framework)) == adduct


HCL = Atoms("ClH", positions=[[0, 0, 0], [0, 0, 1.29]])


def test_every_state_of_a_dissociating_chloride_has_its_bonds():
    """Four of the eight states put a Cl on the Al that holds an O-H.  The O
    straight above that Al leaves no room; not frozen, it leans aside."""
    slab = _hydroxylated(frozen_oxygen=False)
    net = half_reaction_network(slab, TICL4, max_depth=2)
    built = network_structures(net, slab, {"Cl4Ti": TICL4, "ClH": HCL})
    states = {k: v for k, v in built.items() if k != net.root}
    assert len(states) == 8
    assert [v["mismatched"] for v in states.values()] == [0] * 8
    metal = slab.get_positions()[:18]
    for v in states.values():
        assert np.array_equal(v["atoms"].get_positions()[:18], metal)


def test_under_a_frozen_hydroxyl_there_is_no_place_for_a_chlorine():
    """Why the same states cannot be had with the O frozen: nowhere is a Cl
    within a bond of the Al and beyond one of everything else.  They are built
    as well as they can be and reported as wrong."""
    slab = _hydroxylated()
    side = np.linspace(-2.7, 2.7, 55)
    grid = np.stack(np.meshgrid(side, side, np.linspace(0.0, 2.7, 28), indexing="ij"),
                    axis=-1).reshape(-1, 3)
    x, symbols = slab.get_positions(), slab.get_chemical_symbols()
    al = next(i for i in range(18) if np.linalg.norm(x[i] - x[18]) < 2.0)
    ratio = np.array([np.linalg.norm(minimum_image(x[al] + grid - x[i], slab.cell[:],
                                                   slab.pbc), axis=1)
                      / covalent_distance(symbols[i], "Cl")
                      for i in range(len(slab)) if symbols[i] != "H" and i != al])
    here = np.linalg.norm(grid, axis=1) / covalent_distance("Al", "Cl")
    assert not np.any((here < BOND_SCALE) & (ratio.min(axis=0) > BOND_SCALE))
    net = half_reaction_network(slab, TICL4, max_depth=2)
    built = network_structures(net, slab, {"Cl4Ti": TICL4, "ClH": HCL})
    wrong = [v["placement"] for v in built.values() if v["mismatched"]]
    assert len(wrong) == 4
    for verdict in wrong:
        assert verdict.severity is Severity.FAIL
        assert "missing" in verdict.detail or "not in the state" in verdict.detail
        assert "no place among the held atoms for: Cl" in verdict.detail
        assert "O18" in verdict.detail or "O20" in verdict.detail
    assert all(v["placement"].ok for v in built.values() if not v["mismatched"])


def test_a_wrong_placement_that_had_a_place_says_so():
    """An adduct pushed off its site: the bonds could be had, so the verdict
    blames the search and not the held atoms."""
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=1)
    adduct = next(e.target for e in net.edges if e.family == "molecular_adsorption")
    after = net.moves(net.root, adduct)[0][3]
    atoms, ids, _ = build_structure(slab, net.states[net.root], after,
                                    net.framework, molecule=TICL4)
    atoms.positions[len(slab):] += [0, 0, 3.0]
    verdict = placement_verdict(atoms, ids, after, net.framework, net.framework)
    assert verdict.severity is Severity.FAIL and verdict.value == 1
    assert "missing: O18-Ti22" in verdict.detail or "missing: O20-Ti22" in verdict.detail
    assert "no place" not in verdict.detail and "crowded" in verdict.interpretation


def test_a_physisorbed_molecule_is_built_on_its_hydrogen_bond():
    """The contact is embedded at the hydrogen-bond distance and read back:
    the molecule is not released and the state's key is recovered."""
    from srxnkit.geometry.state_structures import HYDROGEN_BOND_A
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
    got = state_of(atoms, ids, after.ledger, net.framework)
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
