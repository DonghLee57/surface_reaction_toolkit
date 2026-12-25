"""Gas-phase reaction networks with the gas-phase reaction families:
known decomposition channels of metal amides and imides, adducts and ether
cleavage, and literature mechanisms of TDMAT and TiCl4 hydrolysis."""

from collections import Counter

import pytest

from srxnkit.reactions import Molecule
from srxnkit.validation.verdicts import Severity


def ticl4():
    return Molecule.from_graph({"symbols": {0: "Ti", 1: "Cl", 2: "Cl", 3: "Cl", 4: "Cl"},
                                "bonds": [(0, k) for k in range(1, 5)]}, center=0)


def ether():
    """Dimethyl ether, CH3-O-CH3."""
    symbols = {0: "O", 1: "C", 2: "C", **{k: "H" for k in range(3, 9)}}
    bonds = [(0, 1), (0, 2)] + [(1, k) for k in (3, 4, 5)] + [(2, k) for k in (6, 7, 8)]
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def graph(symbols, bonds, center=0, bare=()):
    """A Molecule from ``symbols`` (a list) and heavy-atom bonds; hydrogens
    fill every C, N, O to its valence except the atoms in ``bare``."""
    from srxnkit.graphs.elements import STANDARD_VALENCE
    sym = dict(enumerate(symbols))
    deg = Counter()
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1
    bonds, n = list(bonds), len(sym)
    for i, s in list(sym.items()):
        if s not in ("C", "N", "O") or i in bare:
            continue
        for _ in range(STANDARD_VALENCE[s] - deg[i]):
            sym[n] = "H"
            bonds.append((i, n))
            n += 1
    return Molecule.from_graph({"symbols": sym, "bonds": bonds}, center)


def mo_amido_imido():
    """Cl2Mo(NMe2)(=NtBu): Mo 0; amide N 1 (C 2, 3); imido N 4 (C 5, methyls
    6-8).  The imido N has two bonds, short of three: free, it is on Mo."""
    return graph(["Mo", "N", "C", "C", "N", "C", "C", "C", "C", "Cl", "Cl"],
                 [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (5, 6), (5, 7), (5, 8),
                  (0, 9), (0, 10)], bare=(4,))


def test_a_metal_amide_imido_decomposes_by_known_channels():
    from srxnkit.networks import enumerate_gas_network
    from srxnkit.networks.from_structures import gas_families
    from srxnkit.reactions import molecules_of
    net = enumerate_gas_network([mo_amido_imido()], gas_families(bimolecular=False),
                                max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    small = {f for st in net.states.values() for f in molecules_of(st) if "Mo" not in f}
    assert "C4H8" in small            # isobutylene from the tert-butyl imido
    assert "C2H5N" in small           # CH2=NMe by beta-H elimination of the amide
    assert not small & {"CH3", "C4H9N", "C2H6N"}         # no radicals


def test_two_gas_molecules_make_an_adduct_and_cleave_the_ether():
    from srxnkit.networks import enumerate_gas_network
    from srxnkit.networks.from_structures import gas_families
    from srxnkit.reactions import molecules_of
    ether = graph(["C", "O", "C"], [(0, 1), (1, 2)], center=1)
    net = enumerate_gas_network([mo_amido_imido(), ether], gas_families(), max_depth=1)
    root = net.states[net.root]
    assert len(root.components()) == 2
    sets = {molecules_of(st) for st in net.states.values()}
    adduct = [s for s in sets if len(s) == 1]
    assert adduct                                          # Mo<-O(Me)2, one molecule
    # sigma-bond metathesis: Mo-NMe2 + Me-OMe -> Mo-OMe + NMe3
    assert any("C3H9N" in s for s in sets)
    radical = Molecule.from_graph({"symbols": {0: "C", 1: "H", 2: "H", 3: "H"},
                                   "bonds": [(0, 1), (0, 2), (0, 3)]}, 0)
    with pytest.raises(ValueError):
        enumerate_gas_network([radical], gas_families())


def test_literature_tdmat_azatitanacyclopropane_and_imine():
    """Sen et al., Dalton Trans. 2014 (10.1039/C4DT00262A); Rodriguez-Reyes &
    Teplyakov, J. Phys. Chem. C 2008 (10.1021/jp800436w): Ti(NMe2)4 yields
    azatitanacyclopropane Ti(eta2-CH2NMe) + HNMe2 and H-Ti(NMe2)3 + CH2=NMe
    at depth 1."""
    from srxnkit.networks import enumerate_gas_network
    from srxnkit.networks.from_structures import gas_families
    from srxnkit.reactions import molecules_of
    tdmat = graph(
        ["Ti", "N", "C", "C", "N", "C", "C", "N", "C", "C", "N", "C", "C"],
        [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (4, 6),
         (0, 7), (7, 8), (7, 9), (0, 10), (10, 11), (10, 12)],
    )
    net = enumerate_gas_network([tdmat], gas_families(bimolecular=False), max_depth=1)
    assert net.verdicts[0].severity == Severity.PASS
    # Depth-1 azatitanacyclopropane (3-membered Ti-C-N ring) + HNMe2
    aza = [
        k for k, st in net.states.items()
        if molecules_of(st) == ("C2H7N", "C6H17N3Ti")
        and any(st.symbols[c] == "C" and st.symbols[n] == "N" and n in st.neighbors[c]
                for c in st.neighbors[0] for n in st.neighbors[0])
    ]
    assert aza
    # Depth-1 beta-H elimination to H-Ti(NMe2)3 + CH2=NMe
    imine = [
        k for k, st in net.states.items()
        if molecules_of(st) == ("C2H5N", "C6H19N3Ti")
        and any(st.symbols[j] == "H" for j in st.neighbors[0])
    ]
    assert imine


def test_literature_ticl4_hydrolysis_oxychloride_and_condensation():
    """Wang, Navarrete-Lopez, Li, Dixon & Gole, J. Phys. Chem. A 2010
    (10.1021/jp102020h): sequential TiCl4 + H2O -> Cl4Ti<-OH2 -> Cl3Ti-OH + HCl
    -> Cl2Ti=O + 2 HCl with exact path degeneracies (1, 8, 3), plus oxo-bridged
    dimer condensation of 2 TiCl3(OH)."""
    from srxnkit.networks import enumerate_gas_network
    from srxnkit.networks.from_structures import gas_families
    from srxnkit.reactions import molecules_of
    h2o = Molecule.from_graph(
        {"symbols": {0: "O", 1: "H", 2: "H"}, "bonds": [(0, 1), (0, 2)]}, 0)
    net = enumerate_gas_network([ticl4(), h2o], gas_families(bimolecular=True),
                                max_depth=3)
    assert net.verdicts[0].severity == Severity.PASS
    adduct = next(
        k for k, st in net.states.items()
        if molecules_of(st) == ("Cl4H2OTi",)
        and sum(1 for j in st.neighbors[0] if st.symbols[j] == "O") == 1
        and sum(1 for j in st.neighbors[0] if st.symbols[j] == "Cl") == 4
    )
    ti_oh = next(
        k for k, st in net.states.items()
        if molecules_of(st) == ("Cl3HOTi", "ClH")
        and sum(1 for j in st.neighbors[0] if st.symbols[j] == "Cl") == 3
    )
    ti_o = next(
        k for k, st in net.states.items()
        if molecules_of(st) == ("Cl2OTi", "ClH", "ClH")
        and any(s == "O" and list(st.neighbors[i]) == [0] for i, s in st.atoms)
    )
    e1 = next(e for e in net.edges if e.source == net.root and e.target == adduct)
    e2 = next(e for e in net.edges if e.source == adduct and e.target == ti_oh)
    e3 = next(e for e in net.edges if e.source == ti_oh and e.target == ti_o)
    assert (e1.family, e1.paths) == ("association", 1)
    assert (e2.family, e2.paths) == ("bond_metathesis", 8)
    assert (e3.family, e3.paths) == ("bond_metathesis", 3)

    # Oxo-bridged condensation of 2 TiCl3(OH)
    ticl3oh = graph(["Ti", "Cl", "Cl", "Cl", "O"],
                    [(0, 1), (0, 2), (0, 3), (0, 4)])
    dimer = enumerate_gas_network([ticl3oh, ticl3oh], gas_families(bimolecular=True),
                                  max_depth=1)
    assert dimer.verdicts[0].severity == Severity.PASS
    prods = {molecules_of(st) for st in dimer.states.values()}
    assert ("Cl6OTi2", "H2O") in prods and ("Cl5HO2Ti2", "ClH") in prods
