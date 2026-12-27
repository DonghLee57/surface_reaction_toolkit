"""How the ligands of a precursor on a surface fall apart: every mechanism on the precursor
that shows it, none on one that cannot, and none beyond what valence allows."""

from __future__ import annotations

import pytest
from every_case import every

pytest.importorskip("ase")

from bound_precursors import N_CLUSTER, TEMAZ, TITANIUM_ISOPROPOXIDE, TMA, bound

from srxnkit.graphs.roles import read_roles
from srxnkit.networks import (
    compare_with_bond_changes,
    decomposition_network,
    enumerate_network,
    step_ends,
)
from srxnkit.reactions import (
    AlphaAbstraction,
    BetaElimination,
    NetworkState,
    SixCenterSurfaceElimination,
    SurfaceHomolysis,
    SurfaceReductiveElimination,
    decomposition_families,
)
from srxnkit.validation.role_checks import role_integrity

SURFACE = range(3)                 # Al-Al and the oxygen that holds a center


def _bound(symbols, bonds, families, **options):
    """The network of a bare graph on O, atom 2, of a surface Al2O."""
    root = NetworkState.from_graph(dict(enumerate(["Al", "Al", "O", *symbols])),
                                   [(0, 1), (0, 2), (1, 2), *bonds])
    return enumerate_network(root, families, framework=SURFACE, max_depth=1, **options)


def _steps(network) -> set:
    """``(mechanism, what left)`` of every edge."""
    return {(e.family, " ".join(sorted(network.states[e.target].gas_dict)))
            for e in network.edges}


@pytest.fixture(scope="module")
def networks():
    return {tree[0]: (slab := bound(tree), decomposition_network(slab, include_radicals=True))
            for tree in (TEMAZ, TMA, TITANIUM_ISOPROPOXIDE)}


def test_an_amide_loses_an_imine_or_an_amine(networks):
    _, network = networks["Zr"]
    steps = _steps(network)
    assert {("beta_h_elimination", "C3H7N"), ("beta_h_elimination", ""),
            ("beta_alkyl_elimination", "C2H5N"), ("metallaziridine", "C3H9N"),
            ("six_center_elimination", "C2H4"), ("intraligand_cleavage", "")} <= steps
    for e in network.edges:
        before, after = network.states[e.source], network.states[e.target]
        center = N_CLUSTER
        ring = {after.symbols[i] for i in after.neighbors[center]}
        if e.family == "beta_h_elimination":
            assert "H" in ring
        if e.family == "metallaziridine":             # N and C of one ligand, on Zr both
            c, = (i for i in after.neighbors[center] if after.symbols[i] == "C")
            assert any(after.symbols[i] == "N" and center in after.neighbors[i]
                       for i in after.neighbors[c])
            assert len(before.neighbors[center]) == len(after.neighbors[center])
    # from the ethyl or from the methyl: 3 ligands x 2 H and 3 x 3, times 2 amides that leave
    assert sorted(e.paths for e in network.edges if e.family == "metallaziridine") == [12, 18]


def test_a_methyl_has_no_beta_hydrogen(networks):
    _, network = networks["Al"]
    assert _steps(network) == {
        ("alpha_abstraction", ""), ("alpha_abstraction", "CH4"),
        ("reductive_elimination", "C2H6"), ("homolysis", "CH3")}


def test_an_alkoxide_loses_an_alkene_or_a_ketone(networks):
    _, network = networks["Ti"]
    assert {("six_center_elimination", "C3H6"), ("intraligand_cleavage", "C3H6"),
            ("intraligand_cleavage", "C6H14O"), ("beta_h_elimination", "C3H6O"),
            ("homolysis", "C3H7")} <= _steps(network)
    hydroxyl = [network.states[e.target] for e in network.edges
                if e.family == "six_center_elimination" and "-> O-H +" in e.label]
    assert hydroxyl and all(any(s.symbols[i] == "O" and "H" in {
        s.symbols[j] for j in s.neighbors[i]} for i in s.neighbors[N_CLUSTER])
        for s in hydroxyl)


@pytest.mark.parametrize("center", ["Zr", "Al", "Ti"])
def test_valence_allows_every_step_and_no_atom_is_lost(networks, center):
    slab, network = networks[center]
    found = compare_with_bond_changes(network)
    assert found.verdict.ok and not found.only_families and found.shared
    assert found.only_bond_changes == tuple(sorted(found.labels))
    assert network.verdicts[0].ok
    for e in network.edges:
        assert e.open_shell == (e.family == "homolysis")
        _, final, placement = step_ends(network, slab, e)
        assert placement.ok and len(final) == len(slab), e.label


@every("tree", [TEMAZ, TITANIUM_ISOPROPOXIDE])
def test_what_is_not_the_precursor_keeps_its_bonds(tree):
    slab = bound(tree, inhibitor=True)
    roles = read_roles(slab)
    network = decomposition_network(slab, include_radicals=True)
    kept = roles.of("substrate", "inhibitor")
    assert kept == network.framework and roles.of("inhibitor")
    root = network.states[network.root]
    assert len(network.states) > 10
    for state in network.states.values():
        assert not any(kept & set(b) for b in root.bonds ^ state.bonds)
        assert role_integrity(roles, root.bonds, state.bonds, symbols=root.symbols).ok


def test_without_roles_the_surface_is_what_is_held():
    slab, bare = bound(TMA), bound(TMA, roles=False)
    named = decomposition_network(slab)
    assert set(decomposition_network(bare, center="Al").states) == set(named.states)
    assert set(decomposition_network(bare, center=N_CLUSTER).states) == set(named.states)
    with pytest.raises(ValueError, match="which atom is the center"):
        decomposition_network(bare)
    bare.set_constraint()
    with pytest.raises(ValueError, match="does not look like a surface"):
        decomposition_network(bare, center="Al")
    with pytest.raises(ValueError, match="no atom of the slab"):
        decomposition_network(slab, center="W")
    with pytest.raises(ValueError, match="not of the precursor"):
        decomposition_network(slab, center="Si")


def test_steps_without_templates_hold_those_with():
    slab = bound(TMA)
    every = decomposition_network(slab, families="bond_change")
    assert set(decomposition_network(slab).states) < set(every.states)


def test_radicals_are_only_made_when_asked_for():
    assert [f.name for f in decomposition_families(include_radicals=True)][:-1] == [
        f.name for f in decomposition_families()]
    network = decomposition_network(bound(TMA))
    assert not any(e.open_shell for e in network.edges)
    inside = _bound(["Al", "C", "C"] + ["H"] * 5,
                    [(2, 3), (3, 4), (4, 5), (4, 6), (4, 7), (5, 8), (5, 9), (5, 10)],
                    [SurfaceHomolysis(hydrogen=True)], closed_shell_release=False)
    assert {s.split()[0] for s in (e.label for e in inside.edges)} == {"Al-C", "C-C", "C-H"}


def test_an_alkyl_leaves_as_the_alkene_held_or_free():
    ethyl = [(2, 3), (3, 4), (4, 5), (4, 6), (4, 7), (5, 8), (5, 9), (5, 10)]
    network = _bound(["Zr", "C", "C"] + ["H"] * 5, ethyl, [BetaElimination(("Zr",))])
    gone, held = sorted((network.states[e.target] for e in network.edges),
                        key=lambda s: len(s.symbols))
    assert gone.gas_dict == {"C2H4": 1} and len(held.donors(3, 4)) == 2
    assert not _bound(["Zr", "C", "C"] + ["H"] * 5, ethyl, [BetaElimination(("Hf",))]).edges


def test_a_carboxylate_gives_its_hydrogen_to_the_other_oxygen():
    """M-O-C(=O)-CH3 -> M-O-H... by six atoms, ketene leaves."""
    acetate = [(2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (7, 8), (7, 9), (7, 10)]
    network = _bound(["Zr", "O", "C", "O", "C", "H", "H", "H"], acetate,
                     [SixCenterSurfaceElimination(cyclometalate=False)])
    assert {tuple(network.states[e.target].gas_dict) for e in network.edges} == {("C2H2O",)}


def test_two_amides_do_not_couple_unless_asked():
    amides = [(2, 3), (3, 4), (3, 5), (4, 6), (4, 7), (5, 8), (5, 9)]
    symbols = ["Zr", "N", "N", "H", "H", "H", "H"]
    assert not _bound(symbols, amides, [SurfaceReductiveElimination()]).edges
    assert _steps(_bound(symbols, amides, [SurfaceReductiveElimination(heteroatoms=True)])) \
        == {("reductive_elimination", "H4N2")}


def test_a_hydrogen_next_to_a_multiple_bond_at_its_limit_stays():
    """M-C-H with one hydrogen is a carbyne already: nothing takes the last one twice."""
    network = _bound(["W", "C", "H", "H"], [(2, 3), (3, 4), (4, 5), (3, 6)],
                     [AlphaAbstraction()])
    assert {e.label for e in network.edges} <= {"W(C-H)(H) -> W=C + H-H"}
