"""Reaction-network states and routes drawn as structural formulas (RDKit).

Graph-only networks (no structures); the drawing needs RDKit.  What is
tested: the Lewis assignment behind a drawing (pi bonds, metal multiple and
dative bonds), routes replayed on one set of ids, highlighted bonds, the
theme-following color, and a self-contained page.
"""


import pytest

from srxnkit.networks import (
    Association,
    BondMetathesis,
    Elimination12,
    Molecule,
    NetworkState,
    bond_orders,
    enumerate_gas_network,
    molecules_of,
)


def ethanol():
    sym = {0: "C", 1: "C", 2: "O", 3: "H", 4: "H", 5: "H", 6: "H", 7: "H", 8: "H"}
    bonds = [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)]
    return Molecule.from_graph({"symbols": sym, "bonds": bonds}, 2)


def imido_adduct():
    """Cl3Mo=N-CH3 with dimethyl ether on the Mo: the N short of one bond
    (Mo=N), the O with three (Mo<-O)."""
    sym = {0: "Mo", 1: "N", 2: "C", 3: "Cl", 4: "Cl", 5: "Cl", 6: "O", 7: "C", 8: "C"}
    bonds = [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (0, 6), (6, 7), (6, 8)]
    n = 9
    for c in (2, 7, 8):
        for _ in range(3):
            sym[n] = "H"
            bonds.append((c, n))
            n += 1
    return NetworkState.from_graph(sym, bonds)


def test_bond_orders_for_drawing():
    ethylene = NetworkState.from_graph({0: "C", 1: "C", 2: "H", 3: "H", 4: "H", 5: "H"},
                                       [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)])
    assert bond_orders(ethylene)[(0, 1)] == 2
    orders = bond_orders(imido_adduct())
    assert orders[(0, 1)] == 2                 # Mo=N of the imido
    assert orders[(0, 6)] == "dative"          # Mo<-O of the adduct
    assert orders[(1, 2)] == 1


def test_a_route_is_replayed_on_one_set_of_ids():
    net = enumerate_gas_network([ethanol()], [Elimination12()], max_depth=1)
    (target,) = [k for k in net.states if k != net.root]
    assert net.path(target) == [target]
    ((family, _label, before, moved, after),) = net.replay(net.path(target))
    assert family == "elimination_12"
    assert molecules_of(after) == ("C2H4", "H2O")
    assert len(before.bonds - moved.bonds) == 2 and len(moved.bonds - before.bonds) == 1
    with pytest.raises(KeyError):
        net.path("no such key")


def test_drawings_highlight_the_bonds_and_follow_the_page_color():
    pytest.importorskip("rdkit")
    from srxnkit.computed_networks.drawings import (
        path_svgs,
        paths_html,
        state_svg,
    )
    svg = state_svg(imido_adduct())
    assert svg.startswith("<svg") and "currentColor" in svg and "#000000" not in svg
    net = enumerate_gas_network([ethanol()], [Elimination12()], max_depth=1)
    (target,) = [k for k in net.states if k != net.root]
    panels = path_svgs(net, target)
    assert [p.get("family") for p in panels] == [None, "elimination_12"]
    assert panels[0]["formula"] == "C2H6O" and panels[1]["formula"] == "C2H4 + H2O"
    assert "#DB3833" in panels[0]["svg"].upper() or "#DC3833" in panels[0]["svg"].upper() \
        or "rgb" in panels[0]["svg"] or panels[0]["svg"] != state_svg(net.states[net.root])
    page = paths_html(net, {"ethanol loses water": target}, title="Ethanol")
    assert page.startswith("<!doctype html>") and "1,2-elimination" in page
    assert page.count("<svg") >= 3 and "<script" not in page


def test_bimolecular_route_with_an_adduct():
    pytest.importorskip("rdkit")
    from srxnkit.computed_networks.drawings import (
        path_svgs,
    )
    mo = Molecule.from_graph({"symbols": {0: "Mo", 1: "Cl", 2: "Cl", 3: "Cl", 4: "Cl"},
                              "bonds": [(0, 1), (0, 2), (0, 3), (0, 4)]}, 0)
    ether = Molecule.from_graph(
        {"symbols": {0: "O", 1: "C", 2: "C", **{k: "H" for k in range(3, 9)}},
         "bonds": [(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)]}, 0)
    net = enumerate_gas_network([mo, ether], [Association(), BondMetathesis()], max_depth=1)
    (adduct,) = [k for k, st in net.states.items() if len(st.components()) == 1]
    panels = path_svgs(net, adduct)
    assert panels[-1]["family"] == "association"
    assert panels[-1]["formula"] == "C2H6Cl4MoO"


def test_a_surface_state_is_drawn_with_the_atoms_that_hold_it():
    """Al-O-H, an aluminum beside it that nothing is on, a water held to the
    oxygen by a hydrogen bond, and an HCl gone to the gas."""
    pytest.importorskip("rdkit")
    from srxnkit.computed_networks.drawings import _drawn_atoms, _formula, state_svg
    from srxnkit.networks import NetworkState
    state = NetworkState.from_graph(
        dict(enumerate(["Al", "Al", "O", "H", "O", "H", "H", "C", "H"])),
        [(0, 1), (0, 2), (2, 3), (4, 5), (4, 6), (7, 8)], contacts=[(5, 2)])
    assert _formula(state, {0, 1}) == "*H3O2 + CH"      # the contact holds the water
    assert _drawn_atoms(state, {0, 1}, "all") == [0, 2, 3, 4, 5, 6, 7, 8]
    assert _drawn_atoms(state, {0, 1}, "hetero") == [0, 2, 3, 4, 5, 6, 7]
    assert "<svg" in state_svg(state, framework={0, 1}, hydrogens="all")
