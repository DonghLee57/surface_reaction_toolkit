"""Reaction networks by reaction families: balance, symmetry, known products.

A toy hydroxylated surface as a bare graph, no structure and no calculator:
four Al framework atoms in a ring, an O on each, an H on each O -- four
equivalent hydroxyls under the ring's rotations and reflections.  The
precursors are trimethylaluminum (by-product CH4) and TiCl4 (HCl).
"""

from collections import Counter

import numpy as np
import pytest

from srxnkit.evidence.verdicts import Severity
from srxnkit.networks import (
    HydrogenTransfer,
    LigandExchange,
    MolecularAdsorption,
    Molecule,
    NetworkState,
    canonical_key,
    enumerate_network,
    hill_formula,
    prune,
    release,
)

N_RING = 4
AL, O, H = range(4), range(4, 8), range(8, 12)
FRAMEWORK = set(AL) | set(O)


def ring_surface():
    symbols = {**{i: "Al" for i in AL}, **{i: "O" for i in O}, **{i: "H" for i in H}}
    bonds = [(i, (i + 1) % N_RING) for i in AL]
    bonds += [(i, i + 4) for i in AL] + [(i + 4, i + 8) for i in AL]
    return NetworkState.from_graph(symbols, bonds)


def ring_operations():
    """The dihedral group of the ring as permutations of the 12 atoms."""
    perms = []
    for k in range(N_RING):
        for mirror in (False, True):
            m = [((-i if mirror else i) + k) % N_RING for i in range(N_RING)]
            perms.append(m + [x + 4 for x in m] + [x + 8 for x in m])
    return perms


def tma():
    symbols = {0: "Al", 1: "C", 2: "C", 3: "C"}
    bonds = [(0, 1), (0, 2), (0, 3)]
    n = 4
    for c in (1, 2, 3):
        for _ in range(3):
            symbols[n] = "H"
            bonds.append((c, n))
            n += 1
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def ticl4():
    return Molecule.from_graph({"symbols": {0: "Ti", 1: "Cl", 2: "Cl", 3: "Cl", 4: "Cl"},
                                "bonds": [(0, k) for k in range(1, 5)]}, center=0)


def families(molecule, reach=3):
    center = molecule.symbols[molecule.center]
    return [MolecularAdsorption(molecule, parent_elements=("O",)),
            LigandExchange(centers=(center,), terminal="H", parent_elements=("O",), reach=reach),
            HydrogenTransfer(donors=("O",), acceptors=("O",), reach=reach)]


def network(molecule, *, symmetric=True, depth=2, reach=3, **kw):
    return enumerate_network(ring_surface(), families(molecule, reach), framework=FRAMEWORK,
                             permutations=ring_operations() if symmetric else None,
                             max_depth=depth, **kw)


def test_hill_formulas_match_the_gas_names():
    assert hill_formula("CHHHH") == "CH4"
    assert hill_formula(["Al", "C", "C", "C"] + ["H"] * 9) == "C3H9Al"
    assert hill_formula(["H", "Cl"]) == "ClH"
    assert hill_formula(["Ti"] + ["Cl"] * 4) == "Cl4Ti"


def test_every_state_is_atom_balanced():
    for molecule in (tma(), ticl4()):
        net = network(molecule, depth=3, reach=4)
        balance = net.verdicts[0]
        assert balance.id == "law.atom_balance"
        assert balance.severity == Severity.PASS
        ref = net.states[net.root].balance()
        assert all(s.balance() == ref for s in net.states.values())


def test_a_template_that_loses_atoms_breaks_the_law():
    class Leaky:
        name = "leaky"

        def moves(self, state, ctx):
            h = next(i for i, s in state.atoms if s == "H")
            yield "lose an H", state.edit(remove=[h])     # no gas ledger entry

    net = enumerate_network(ring_surface(), [Leaky()], framework=FRAMEWORK, max_depth=1)
    assert net.verdicts[0].id == "law.atom_balance"
    assert net.verdicts[0].severity == Severity.LAW


def test_symmetry_equivalent_states_collapse():
    adsorb = [MolecularAdsorption(tma(), parent_elements=("O",))]
    plain = enumerate_network(ring_surface(), adsorb, framework=FRAMEWORK, max_depth=1)
    sym = enumerate_network(ring_surface(), adsorb, framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=1)
    # the adduct on each of the four hydroxyls: four states without the
    # operations, one with them, reached by four equivalent moves
    assert len(plain.states) == 1 + 4
    assert len(sym.states) == 1 + 1
    (edge,) = sym.edges
    assert edge.family == "molecular_adsorption" and edge.paths == 4
    # deeper, symmetry still removes duplicates without losing a product
    deep_plain, deep_sym = network(tma(), symmetric=False), network(tma())
    assert len(deep_sym.states) < len(deep_plain.states)
    assert ({deep_plain.states[k].gas for k in deep_plain.states}
            == {deep_sym.states[k].gas for k in deep_sym.states})


def test_the_key_ignores_which_equal_atom_moved_but_not_where():
    s = ring_surface()
    ops = ring_operations()
    # an H moved from O4 onto O5 versus from O6 onto O7: equivalent by rotation
    a = s.edit(break_=[(4, 8)], form=[(5, 8)])
    b = s.edit(break_=[(6, 10)], form=[(7, 10)])
    assert canonical_key(a, FRAMEWORK, ops) == canonical_key(b, FRAMEWORK, ops)
    assert canonical_key(a, FRAMEWORK) != canonical_key(b, FRAMEWORK)
    # relabeling the moving H atoms changes nothing
    c = s.edit(break_=[(4, 8), (5, 9)], form=[(4, 9), (5, 8)])
    assert canonical_key(c, FRAMEWORK) == canonical_key(s, FRAMEWORK)


def test_the_first_exchange_product_appears():
    net = network(tma())
    first = net.find(lambda st: st.gas_dict == {"C3H9Al": -1, "CH4": 1})
    assert len(first) == 1                      # one product, up to symmetry
    st = net.states[first[0]]
    al = [i for i, s in st.atoms if s == "Al" and i not in FRAMEWORK]
    (m,) = al
    neighbors = Counter(st.symbols[j] for j in st.neighbors[m])
    assert neighbors == {"C": 2, "O": 1}       # ||-O-Al(CH3)2
    assert st.adsorbate_formula(FRAMEWORK) == "C2H9Al"   # 3 H of the other OHs
    edge = next(e for e in net.edges if e.target == first[0])
    assert edge.family == "ligand_exchange"
    assert edge.paths == 3                      # any of the three methyls

    tc = network(ticl4())
    assert tc.find(lambda st: st.gas_dict == {"Cl4Ti": -1, "ClH": 1})


def test_the_second_exchange_needs_reach():
    near = network(tma(), depth=3, reach=3)
    far = network(tma(), depth=3, reach=4)
    two = {"C3H9Al": -1, "CH4": 2}
    assert not near.find(lambda st: st.gas_dict == two)    # O-Al-Al-O is 4 bonds
    assert far.find(lambda st: st.gas_dict == two)


def test_proton_transfer_reaches_as_far_as_it_is_allowed():
    # H moves between O through the ring: O-Al-Al-O to the next hydroxyl is
    # 3 bonds, O-Al-Al-Al-O to the opposite one 4; one state per distance
    for reach, n in ((3, 1), (4, 2)):
        net = enumerate_network(ring_surface(), [HydrogenTransfer(reach=reach)],
                                framework=FRAMEWORK, permutations=ring_operations(),
                                max_depth=1)
        assert len(net.states) == 1 + n
        # 4 protons x 2 neighbors, 4 protons x 1 opposite hydroxyl
        assert sorted(e.paths for e in net.edges if e.source == net.root) == \
            ([8] if reach == 3 else [4, 8])


def test_the_beam_and_the_size_limit_are_reported():
    net = network(tma(), depth=3, reach=4, beam=2)
    assert net.truncated
    assert any(v.id == "network.beam" for v in net.verdicts)
    small = network(tma(), depth=3, reach=4, max_states=3)
    assert len(small.states) == 3
    assert any(v.id == "network.size" and v.severity == Severity.WARN
               for v in small.verdicts)


def test_operations_that_are_not_symmetries_are_refused():
    s = ring_surface().edit(break_=[(4, 8)], form=[(5, 8)])   # breaks the C4
    with pytest.raises(ValueError, match="invariant"):
        enumerate_network(s, families(tma()), framework=FRAMEWORK,
                          permutations=ring_operations(), max_depth=1)


def test_pruning_drops_uphill_steps_and_what_only_they_reach():
    net = network(tma())
    # a fake energy: -0.5 eV per CH4 released, the adduct +0.3, the rest 0
    energies = {}
    for k, st in net.states.items():
        e = -0.5 * st.gas_dict.get("CH4", 0)
        if st.gas_dict == {"C3H9Al": -1}:
            e += 0.3
        energies[k] = e
    kept = prune(net, energies, max_step_eV=0.2)
    # the adduct is uphill: nothing that took a precursor survives
    assert not kept.find(lambda st: "C3H9Al" in st.gas_dict)
    assert kept.find(lambda st: st.gas == ())     # proton transfers are level
    kept = prune(net, energies, max_step_eV=0.4)
    assert kept.find(lambda st: st.gas_dict.get("CH4") == 1)
    assert kept.verdicts[-1].id == "network.pruned"
    assert all(kept.names[k] == net.names[k] for k in kept.states)
    with pytest.raises(KeyError):
        prune(net, {}, max_step_eV=1.0)


def test_moves_are_regenerated_with_the_state_before_release():
    net = network(tma())
    first = net.find(lambda st: st.gas_dict == {"C3H9Al": -1, "CH4": 1})[0]
    parent = net.parents[first]
    (family, _, before, after), *_ = net.moves(parent, first)
    assert family == "ligand_exchange"
    assert net.key(after) == first
    # before the release the CH4 is still in the cell, detached from the surface
    assert len(before.atoms) == len(after.atoms) + 5
    assert before.gas == net.states[parent].gas
    assert release(before, FRAMEWORK) == after


def test_exact_isomorphism_confirms_every_merge():
    pytest.importorskip("networkx")
    net = enumerate_network(ring_surface(), families(tma(), reach=4), framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=3,
                            verify_keys=True)
    (v,) = [v for v in net.verdicts if v.id == "network.key_collision"]
    assert v.severity == Severity.PASS
    plain = network(tma(), depth=3, reach=4)
    assert set(net.states) == set(plain.states)


def test_the_coreactant_half_runs_on_surface_ligands():
    # the ring after the first half: a methyl on each Al, water from the gas
    symbols = {i: "Al" for i in AL}
    bonds = [(i, (i + 1) % N_RING) for i in AL]
    n = 4
    for al in AL:
        symbols[n] = "C"
        bonds.append((al, n))
        c, n = n, n + 1
        for _ in range(3):
            symbols[n] = "H"
            bonds.append((c, n))
            n += 1
    root = NetworkState.from_graph(symbols, bonds)
    perms = []
    for k in range(N_RING):
        for mirror in (False, True):
            m = [((-i if mirror else i) + k) % N_RING for i in range(N_RING)]
            perm = list(m)
            for al in AL:                 # methyl atoms follow their Al
                img = 4 + 4 * m[al]
                perm += [img + j for j in range(4)]
            perms.append(perm)
    water = Molecule.from_graph({"symbols": {0: "O", 1: "H", 2: "H"},
                                 "bonds": [(0, 1), (0, 2)]}, center=0)
    fams = [MolecularAdsorption(water, parent_elements=("Al",)),
            LigandExchange(centers=("Al",), terminal="H", parent_elements=("O",), reach=1)]
    net = enumerate_network(root, fams, framework=set(AL), permutations=perms,
                            max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    (product,) = net.find(lambda st: st.gas_dict == {"H2O": -1, "CH4": 1})
    st = net.states[product]
    (o,) = [i for i, s in st.atoms if s == "O"]
    assert sorted(st.symbols[j] for j in st.neighbors[o]) == ["Al", "H"]   # ||-Al-OH
    edge = next(e for e in net.edges if e.target == product)
    assert edge.paths == 2                # either proton of the water


def methylimido_chloride():
    """Cl-Mo=N-CH3: the imido N has two bonds (Mo, C), one short of three."""
    symbols = {0: "Mo", 1: "N", 2: "C", 3: "H", 4: "H", 5: "H", 6: "Cl"}
    bonds = [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (0, 6)]
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def imido_families(protonation=True):
    out = [MolecularAdsorption(methylimido_chloride(), parent_elements=("O",)),
           LigandExchange(centers=("Mo",), parent_elements=("O",), reach=5)]
    if protonation:          # the neighboring hydroxyl: O-Al-Al-O-Mo-N
        out.append(HydrogenTransfer(donors=("O",), acceptors=("N",), reach=5,
                                    unsaturated_only=True, name="ligand_protonation"))
    return out


def test_by_products_are_closed_shell():
    from srxnkit.networks import closed_shell
    st = NetworkState.from_graph({0: "N", 1: "C", 2: "H"}, [(0, 1), (0, 2)])
    assert not closed_shell(st, {0, 1, 2} - {1})          # N-H: a radical
    amine = NetworkState.from_graph({0: "N", 1: "H", 2: "H", 3: "Mo"},
                                    [(0, 1), (0, 2), (0, 3)])
    assert closed_shell(amine, {0, 1, 2, 3})              # metals not checked
    net = enumerate_network(ring_surface(), imido_families(protonation=False),
                            framework=FRAMEWORK, permutations=ring_operations(),
                            max_depth=3)
    gas = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert gas == {"ClH"}                                 # never CH4N (MeNH radical)


def test_an_imido_leaves_as_the_amine_after_two_protons():
    net = enumerate_network(ring_surface(), imido_families(), framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=4)
    assert net.verdicts[0].severity == Severity.PASS
    gas = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert "CH5N" in gas and "CH4N" not in gas           # MeNH2, not MeNH
    # protonation only onto the unsaturated N: never a four-bonded N on Mo
    for st in net.states.values():
        for i, s in st.atoms:
            if s == "N":
                assert len(st.neighbors[i]) <= 3


def ether():
    """Dimethyl ether, CH3-O-CH3."""
    symbols = {0: "O", 1: "C", 2: "C", **{k: "H" for k in range(3, 9)}}
    bonds = [(0, 1), (0, 2)] + [(1, k) for k in (3, 4, 5)] + [(2, k) for k in (6, 7, 8)]
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, center=0)


def test_physisorption_by_a_hydrogen_bond_and_ether_cleavage():
    from srxnkit.networks import (
        ContactExchange,
        HydrogenBondAdsorption,
    )
    fams = [HydrogenBondAdsorption(ether(), donors=("O",)), ContactExchange(donors=("O",))]
    net = enumerate_network(ring_surface(), fams, framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    (phys,) = [k for k in net.states if net.depth[k] == 1]
    st = net.states[phys]
    assert len(st.contacts) == 1 and st.gas_dict == {"C2H6O": -1}   # held, not released
    (edge,) = [e for e in net.edges if e.target == phys]
    assert edge.paths == 4                                           # four equal OH
    # the methyl moves to the surface O, methanol leaves; no contact is left
    (cleaved,) = [k for k in net.states if net.depth[k] == 2]
    assert net.states[cleaved].gas_dict == {"C2H6O": -1, "CH4O": 1}
    assert not net.states[cleaved].contacts
    # the contact is part of the key: same bonds, different state
    assert canonical_key(st, FRAMEWORK) != canonical_key(st.edit(untouch=st.contacts),
                                                         FRAMEWORK)


def test_proximity_counts_as_one_step_for_reach():
    """Two hydroxyls on Al atoms four bonds apart through a chain: with reach
    2 the second exchange needs the proximity pair."""
    symbols = {0: "Al", 1: "Al", 2: "Al", 3: "Al", 4: "O", 5: "O", 6: "H", 7: "H"}
    bonds = [(0, 1), (1, 2), (2, 3), (0, 4), (3, 5), (4, 6), (5, 7)]
    root = NetworkState.from_graph(symbols, bonds)
    fams = [MolecularAdsorption(tma(), parent_elements=("O",)),
            LigandExchange(centers=("Al",), parent_elements=("O",), reach=2)]
    kw = dict(framework={0, 1, 2, 3, 4, 5}, reactive={4, 5, 6, 7}, max_depth=3)
    far = enumerate_network(root, fams, **kw)
    near = enumerate_network(root, fams, proximity=[(4, 5)], **kw)
    two = lambda net: [k for k, st in net.states.items() if st.gas_dict.get("CH4") == 2]
    assert not two(far) and two(near)
    with pytest.raises(ValueError):
        enumerate_network(root, fams, proximity=[(4, 99)], **kw)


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


def test_closed_shell_knows_pi_bonds_and_metal_bonds():
    from srxnkit.networks import closed_shell
    ethylene = NetworkState.from_graph({0: "C", 1: "C", 2: "H", 3: "H", 4: "H", 5: "H"},
                                       [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)])
    assert closed_shell(ethylene, ethylene.symbols)
    methyl = NetworkState.from_graph({0: "C", 1: "H", 2: "H", 3: "H"},
                                     [(0, 1), (0, 2), (0, 3)])
    assert not closed_shell(methyl, methyl.symbols)
    st = NetworkState.from_graph(mo_amido_imido().symbols, mo_amido_imido().bonds)
    assert closed_shell(st, st.symbols)                    # M=N-R: N is on the metal
    torn = st.edit(break_=[(0, 4)])
    imido = next(p for p in torn.components() if 4 in p)
    assert not closed_shell(torn, imido)                   # tBuN: a nitrene


def test_ethanol_loses_water_not_a_methyl():
    from srxnkit.networks import (
        Elimination12,
        enumerate_gas_network,
        molecules_of,
    )
    net = enumerate_gas_network([graph(["C", "C", "O"], [(0, 1), (1, 2)])], [Elimination12()],
                                max_depth=2)
    products = {molecules_of(st) for st in net.states.values()}
    assert products == {("C2H6O",), ("C2H4", "H2O")}
    wide = enumerate_gas_network([graph(["C", "C", "O"], [(0, 1), (1, 2)])],
                                 [Elimination12(leaving=("O", "C", "H"))], max_depth=1)
    assert len(wide.states) > len(net.states)              # C-C and H2 channels


def ethyl_acetate():
    """CH3-C(=O)-O-CH2-CH3: acyl C 0 (methyl), carbonyl C 1, carbonyl O 2,
    ester O 3, CH2 4, CH3 5; the carbonyl O and C bare (their pi bond)."""
    return graph(["C", "C", "O", "O", "C", "C"],
                 [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)], bare=(1, 2))


def test_an_ester_loses_ethylene_through_six_centers_in_one_step():
    from srxnkit.networks import (
        Elimination12,
        SixCenterElimination,
        enumerate_gas_network,
        molecules_of,
    )
    net = enumerate_gas_network([ethyl_acetate()], [SixCenterElimination()], max_depth=1)
    labels = {e.label for e in net.edges}
    assert labels == {"O-C-O-C-C-H -> O-H + C=O + C=C"}
    assert {molecules_of(st) for st in net.states.values()} == {
        ("C4H8O2",), ("C2H4", "C2H4O2")}
    # the hydrogen lands on the carbonyl oxygen, not on the one that left
    edge = net.edges[0]
    after = net.states[edge.target]
    h = next(z for z, s in after.atoms if s == "H" and 2 in after.neighbors[z])
    assert 3 not in after.neighbors[h]
    # the 1,2-elimination reaches the same molecules through four centers
    # (and ketene + ethanol from the acyl side)
    four = enumerate_gas_network([ethyl_acetate()], [Elimination12()], max_depth=1)
    assert ("C2H4", "C2H4O2") in {molecules_of(st) for st in four.states.values()}


def test_the_other_imido_takes_the_gamma_hydrogen_across_the_metal():
    from srxnkit.networks import (
        SixCenterElimination,
        enumerate_gas_network,
        molecules_of,
    )
    # Cl2Mo(=NtBu)2: Mo 0; imido N 1, 6; tert C 2, 7; methyls 3-5, 8-10
    bis = graph(["Mo", "N", "C", "C", "C", "C", "N", "C", "C", "C", "C", "Cl", "Cl"],
                [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (0, 6), (6, 7), (7, 8),
                 (7, 9), (7, 10), (0, 11), (0, 12)], bare=(1, 6))
    net = enumerate_gas_network([bis], [SixCenterElimination()], max_depth=1)
    assert {e.label for e in net.edges} == {"N-Mo-N-C-C-H -> N-H + Mo=N + C=C"}
    products = {molecules_of(st) for st in net.states.values()}
    assert ("C4H10Cl2MoN2", "C4H8") in products


def test_routes_list_the_direct_step_and_the_relays():
    from srxnkit.networks import (
        Addition12,
        Elimination12,
        SixCenterElimination,
        enumerate_gas_network,
    )
    bis = graph(["Mo", "N", "C", "C", "C", "C", "N", "C", "C", "C", "C", "Cl", "Cl"],
                [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (0, 6), (6, 7), (7, 8),
                 (7, 9), (7, 10), (0, 11), (0, 12)], bare=(1, 6))
    net = enumerate_gas_network(
        [bis], [Elimination12(), SixCenterElimination(), Addition12(bimolecular=False)],
        max_depth=2)
    direct = next(e.target for e in net.edges
                  if e.source == net.root and e.family == "six_center_elimination")
    routes = net.routes(direct, max_steps=2)
    assert [len(r) for r in routes][:1] == [1]
    families = {tuple(e.family for e in r) for r in routes}
    assert ("six_center_elimination",) in families
    # the H parked on the leaving N, then handed to the other N across Mo
    assert ("elimination_12", "addition_12") in families
    assert all(r[0].source == net.root and r[-1].target == direct for r in routes)
    assert net.routes(direct, max_steps=1) == [r for r in routes if len(r) == 1]
    with pytest.raises(ValueError):
        net.routes(direct, max_steps=0)
    with pytest.raises(KeyError):
        net.routes("no such state", max_steps=2)


def test_an_adduct_loses_hcl_by_metathesis_with_its_own_donor():
    """Cl4Ti<-OH2 -> Cl3Ti-OH + HCl: the O is already on Ti, so the Ti-O bond
    stays and only H-Cl forms."""
    from srxnkit.networks import (
        Association,
        BondMetathesis,
        enumerate_gas_network,
        molecules_of,
    )
    ticl4 = Molecule.from_graph({"symbols": {0: "Ti", 1: "Cl", 2: "Cl", 3: "Cl", 4: "Cl"},
                                 "bonds": [(0, 1), (0, 2), (0, 3), (0, 4)]}, 0)
    water = Molecule.from_graph({"symbols": {0: "O", 1: "H", 2: "H"},
                                 "bonds": [(0, 1), (0, 2)]}, 0)
    net = enumerate_gas_network([ticl4, water], [Association(), BondMetathesis()],
                                max_depth=2)
    adduct = next(k for k, st in net.states.items() if len(st.components()) == 1)
    products = {molecules_of(net.states[e.target]) for e in net.edges
                if e.source == adduct and e.family == "bond_metathesis"}
    assert ("Cl3HOTi", "ClH") in products


def test_reductive_elimination_and_oxidative_addition_are_reverses():
    from srxnkit.networks import (
        OxidativeAddition,
        ReductiveElimination,
        enumerate_gas_network,
        molecules_of,
    )
    # Al(CH3)3 -> Al(CH3) + C2H6 by reductive elimination
    net = enumerate_gas_network([tma()], [ReductiveElimination()], max_depth=1)
    assert net.verdicts[0].severity == Severity.PASS
    prods = {molecules_of(st) for st in net.states.values()}
    assert ("C2H6", "CH3Al") in prods

    # H-Al(CH3)2 -> Al(CH3) + CH4, and M + H2 -> H-M-H by oxidative addition
    alh = Molecule.from_graph(
        {"symbols": {0: "Al", 1: "H", 2: "Cl"}, "bonds": [(0, 1), (0, 2)]}, 0)
    h2 = Molecule.from_graph({"symbols": {0: "H", 1: "H"}, "bonds": [(0, 1)]}, 0)
    alcl = Molecule.from_graph({"symbols": {0: "Al", 1: "Cl"}, "bonds": [(0, 1)]}, 0)
    fams = [ReductiveElimination(), OxidativeAddition()]
    fwd = enumerate_gas_network([alcl, h2], fams, max_depth=2)
    assert ("AlClH2",) in {molecules_of(st) for st in fwd.states.values()}
    # microscopic reverse: H-Al-Cl -> Al + HCl -> H-Al-Cl
    rev = enumerate_gas_network([alh], fams, max_depth=2)
    assert ("Al", "ClH") in {molecules_of(st) for st in rev.states.values()}
    assert any(e.target == rev.root and e.family == "oxidative_addition"
               for e in rev.edges)


def test_alpha_transfer_makes_metal_multiple_bond_and_releases_methane():
    from srxnkit.networks import (
        AlphaTransfer,
        ReductiveElimination,
        enumerate_gas_network,
        molecules_of,
    )
    net = enumerate_gas_network([tma()], [AlphaTransfer(), ReductiveElimination()],
                                max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    prods = {molecules_of(st) for st in net.states.values()}
    # Depth 1: Me2Al(H)(=CH2); Depth 2: MeAl(=CH2) + CH4
    assert ("C2H5Al", "CH4") in prods
    # Triple-bond cap: AlphaTransfer never strips carbon down to bare M-C (deg 1)
    deep = enumerate_gas_network([tma()], [AlphaTransfer()], max_depth=3)
    for st in deep.states.values():
        for i, s in st.atoms:
            if s == "C":
                assert len(st.neighbors[i]) >= 2


def test_homolysis_requires_allow_radicals_and_rejects_diradicals():
    from srxnkit.networks import (
        Homolysis,
        enumerate_gas_network,
        molecules_of,
        radical_shell,
    )
    methyl = NetworkState.from_graph(
        {0: "C", 1: "H", 2: "H", 3: "H"}, [(0, 1), (0, 2), (0, 3)])
    assert radical_shell(methyl, methyl.symbols)
    carbene = NetworkState.from_graph({0: "C", 1: "H", 2: "H"}, [(0, 1), (0, 2)])
    assert not radical_shell(carbene, carbene.symbols)
    # Allyl radical: C=C-C. has 1 unpaired electron after 1 pi bond
    allyl = NetworkState.from_graph(
        {0: "C", 1: "C", 2: "C", 3: "H", 4: "H", 5: "H", 6: "H", 7: "H"},
        [(0, 1), (1, 2), (0, 3), (0, 4), (1, 5), (2, 6), (2, 7)])
    assert radical_shell(allyl, allyl.symbols)

    closed = enumerate_gas_network([tma()], [Homolysis()], max_depth=1,
                                   allow_radicals=False)
    assert len(closed.states) == 1
    rad = enumerate_gas_network([tma()], [Homolysis()], max_depth=1,
                                allow_radicals=True)
    assert rad.verdicts[0].severity == Severity.PASS
    assert ("C2H6Al", "CH3") in {molecules_of(st) for st in rad.states.values()}
    # Metal-imido multiple bond (M=N) does not homolyze to a nitrene
    mo_rad = enumerate_gas_network([mo_amido_imido()], [Homolysis()], max_depth=1,
                                   allow_radicals=True)
    small = {f for st in mo_rad.states.values() for f in molecules_of(st)
             if "Mo" not in f}
    assert "C2H6N" in small and "Cl" in small and "C4H9N" not in small


def _mo_cl2_ntbu2():
    """MoCl2(NtBu)2: bis(tert-butylimido)dichloromolybdenum(VI)."""
    return graph(
        ["Mo", "Cl", "Cl", "N", "C", "C", "C", "C", "N", "C", "C", "C", "C"],
        [(0, 1), (0, 2), (0, 3), (3, 4), (4, 5), (4, 6), (4, 7),
         (0, 8), (8, 9), (9, 10), (9, 11), (9, 12)],
        bare=(3, 8),
    )


def test_literature_mo_bis_imido_chelation_and_dechelation():
    """Land, Robertson & Barry, Organometallics 2020 (10.1021/acs.organomet.9b00578):
    MoCl2(NtBu)2 + DME forms monodentate kappa1-DME, closes to intact bidentate
    kappa2-DME, and reopens kappa2 -> kappa1 via dative arm dissociation."""
    from srxnkit.networks import (
        Association,
        Dissociation,
        enumerate_gas_network,
    )
    dme = graph(["O", "C", "C", "C", "O", "C"],
                [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5)])
    net = enumerate_gas_network([_mo_cl2_ntbu2(), dme],
                                [Association(), Dissociation()], max_depth=3)
    assert net.verdicts[0].severity == Severity.PASS
    k1 = [k for k, st in net.states.items()
          if len(st.components()) == 1
          and sum(1 for j in st.neighbors[0] if st.symbols[j] == "Cl") == 2
          and sum(1 for j in st.neighbors[0] if st.symbols[j] == "O") == 1]
    k2 = [k for k, st in net.states.items()
          if len(st.components()) == 1
          and sum(1 for j in st.neighbors[0] if st.symbols[j] == "Cl") == 2
          and sum(1 for j in st.neighbors[0] if st.symbols[j] == "O") == 2]
    assert len(k1) == 1 and len(k2) == 1
    assert any(e.source == k1[0] and e.target == k2[0] and e.family == "association"
               for e in net.edges)
    assert any(e.source == k2[0] and e.target == k1[0] and e.family == "dissociation"
               for e in net.edges)


def test_literature_mo_bis_imido_isobutylene_and_nitrido_tautomer():
    """Land et al., Inorg. Chem. 2022 (10.1021/acs.inorgchem.1c03817):
    MoCl2(NtBu)2 eliminates isobutylene to MoCl2(NtBu)(=NH) at depth 1, then
    tautomerizes directly at depth 2 to nitrido-amide MoCl2(≡N)(NHtBu) + C4H8
    and also eliminates a second isobutylene."""
    from srxnkit.networks import (
        Addition12,
        Elimination12,
        bond_orders,
        enumerate_gas_network,
        molecules_of,
    )
    net = enumerate_gas_network([_mo_cl2_ntbu2()],
                                [Elimination12(), Addition12(bimolecular=False)],
                                max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    imido_nh = [
        k for k, st in net.states.items()
        if net.depth[k] == 1 and molecules_of(st) == ("C4H10Cl2MoN2", "C4H8")
        and any(s == "N" and sorted(st.symbols[j] for j in st.neighbors[i]) == ["H", "Mo"]
                for i, s in st.atoms)
    ]
    assert imido_nh
    nitrido_amide = [
        k for k, st in net.states.items()
        if net.depth[k] == 2 and molecules_of(st) == ("C4H10Cl2MoN2", "C4H8")
        and any(s == "N" and len(st.neighbors[i]) == 1 for i, s in st.atoms)
        and any(s == "N" and sorted(st.symbols[j] for j in st.neighbors[i]) == ["C", "H", "Mo"]
                for i, s in st.atoms)
    ]
    assert nitrido_amide
    # Direct tautomerization edge from MoCl2(NtBu)(=NH) to MoCl2(≡N)(NHtBu)
    assert any(e.source in imido_nh and e.target in nitrido_amide
               and e.family == "addition_12" for e in net.edges)
    orders = bond_orders(net.states[nitrido_amide[0]])
    assert 3 in orders.values()         # Mo≡N triple bond assigned
    assert any(molecules_of(st) == ("C4H8", "C4H8", "Cl2H2MoN2")
               for st in net.states.values())


def test_closed_shell_release_blocks_radicals_and_splits_stale_contacts():
    """Guard 1: surface enumeration drops radical-releasing moves by default,
    and stale H-bond contacts are pruned before release so CH4 and DME leave
    as two separate molecules rather than a fused C3H10O."""
    from srxnkit.networks import (
        BondMetathesis,
        Homolysis,
        HydrogenBondAdsorption,
    )
    # 1. Radical release blocked when closed_shell_release=True, allowed when False
    fams = [MolecularAdsorption(tma(), parent_elements=("O",)),
            Homolysis(centers=("Al",), adsorbate_only=True)]
    safe = enumerate_network(ring_surface(), fams, framework=FRAMEWORK,
                             permutations=ring_operations(), max_depth=2,
                             closed_shell_release=True)
    open_r = enumerate_network(ring_surface(), fams, framework=FRAMEWORK,
                               permutations=ring_operations(), max_depth=2,
                               closed_shell_release=False)
    safe_gas = {f for st in safe.states.values() for f, n in st.gas if n > 0}
    open_gas = {f for st in open_r.states.values() for f, n in st.gas if n > 0}
    assert "CH3" not in safe_gas and "CH3" in open_gas

    # 2. Stale H-bond contact pruned before release (CH4 + C2H6O, never C3H10O)
    root = NetworkState.from_graph(
        {0: "Si", 1: "Si", 2: "O", 3: "O", 4: "H", 5: "H"},
        [(0, 2), (1, 3), (2, 4), (3, 5)],
    )
    fw = {0, 1, 2, 3}
    coads_fams = [
        MolecularAdsorption(tma(), parent_elements=("O",)),
        HydrogenBondAdsorption(ether(), donors=("O",)),
        BondMetathesis(centers=("Al",), migrating=("H", "C"), reach=5,
                       bimolecular=False, adsorbate_only=True),
    ]
    net = enumerate_network(root, coads_fams, framework=fw,
                            proximity=[(2, 3)], max_depth=3)
    assert net.verdicts[0].severity == Severity.PASS
    released = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert "C3H10O" not in released
    assert "CH4" in released


def test_framework_bonds_and_adsorbate_only_protect_slab_metals():
    """Guard 2: gas families with adsorbate_only=True never break slab
    framework-framework bonds even when the slab metal shares an element with
    the adsorbate (Al on an Al-O ring)."""
    from srxnkit.networks import (
        BondMetathesis,
        Dissociation,
        OxidativeAddition,
        ReductiveElimination,
    )
    root = ring_surface()
    fw_bonds = {(i, j) for i, j in root.bonds if i in FRAMEWORK and j in FRAMEWORK}
    fams = [
        MolecularAdsorption(tma(), parent_elements=("O",)),
        Dissociation(centers=("Al",), adsorbate_only=True),
        BondMetathesis(centers=("Al",), migrating=("H",), reach=3,
                       bimolecular=False, adsorbate_only=True),
        ReductiveElimination(centers=("Al",), adsorbate_only=True),
        OxidativeAddition(centers=("Al",), reach=3,
                          bimolecular=False, adsorbate_only=True),
    ]
    net = enumerate_network(root, fams, framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    for st in net.states.values():
        assert fw_bonds <= st.bonds


def test_distances_traverse_hydrogen_bond_contacts_for_coadsorbates():
    """Guard 3: ctx.distances traverses hydrogen-bond contacts + proximity so
    a chemisorbed metal precursor reaches a neighboring physisorbed ether for
    Langmuir-Hinshelwood C-O cleavage."""
    from srxnkit.networks import (
        BondMetathesis,
        HydrogenBondAdsorption,
    )
    root = NetworkState.from_graph(
        {0: "Si", 1: "Si", 2: "O", 3: "O", 4: "H", 5: "H"},
        [(0, 2), (1, 3), (2, 4), (3, 5)],
    )
    fw = {0, 1, 2, 3}
    fams = [
        MolecularAdsorption(tma(), parent_elements=("O",)),
        HydrogenBondAdsorption(ether(), donors=("O",)),
        # Al(6) - O(2) --prox-- O(3) - H(5) --contact-- O(DME) - C(Me): 5 steps
        BondMetathesis(centers=("Al",), migrating=("C",), reach=5,
                       bimolecular=False, adsorbate_only=True),
    ]
    net = enumerate_network(root, fams, framework=fw,
                            proximity=[(2, 3)], max_depth=3)
    assert net.verdicts[0].severity == Severity.PASS
    # Al-CH3 + Me-OMe -> Al-OMe* + C2H6(g) (via H-bond contact traversal!)
    released = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert "C2H6" in released


def test_adsorbate_only_keeps_slab_metals_from_being_centers():
    """The same family with and without ``adsorbate_only``: a slab Al takes
    the H of its own hydroxyl (alpha transfer) only when slab metals may be
    centers.  Framework bonds are kept either way (``may_break``)."""
    from srxnkit.networks import AlphaTransfer
    root = ring_surface()

    def grown(adsorbate_only):
        net = enumerate_network(
            root, [AlphaTransfer(centers=("Al",), adsorbate_only=adsorbate_only)],
            framework=FRAMEWORK, permutations=ring_operations(), max_depth=1)
        return len(net.states)

    assert grown(False) > 1
    assert grown(True) == 1


def test_colorings_refined_together_are_those_refined_one_by_one(monkeypatch):
    """Random graphs with contacts, unconnected atoms and a hub."""
    from srxnkit.graphs import identity
    from srxnkit.graphs.identity import refined_colorings, refined_colors
    rng = np.random.default_rng(3)
    for n in (1, 2, 9, 14):
        pairs = [(i, j) for i in range(n) for j in range(i) if rng.random() < 2.0 / n]
        near = {i: {a + b - i for a, b in pairs if i in (a, b)} for i in range(n)}
        touch = {0: {n - 1}, n - 1: {0}} if n > 2 else {}
        colorings = [[str(s) for s in rng.choice(["C", "H", "O@1", "O@12"], n)]
                     for _ in range(6)]
        for together in (0, 10**9):
            monkeypatch.setattr(identity, "REFINED_TOGETHER", together)
            assert refined_colorings(colorings, near, touch) == [
                sorted(refined_colors(dict(enumerate(c)), near, touch).values())
                for c in colorings]


def test_two_rings_and_one_that_look_alike_from_every_atom_are_told_apart():
    """Two rings of three and one of six: every atom has two neighbors, which
    have two ..., so the refined colors, and the keys, are the same.  The
    exact comparison gives the second a name of its own."""
    from srxnkit.networks.keys import _wl_keys, collision_verdict, resolved_key

    def rings(*sizes):
        bonds, first = [], 0
        for n in sizes:
            bonds += [(first + k, first + (k + 1) % n) for k in range(n)]
            first += n
        return NetworkState.from_graph(dict.fromkeys(range(first), "S"), bonds)
    two, one = rings(3, 3), rings(6)
    (key,), (same,) = (_wl_keys(s, frozenset(), [None]) for s in (two, one))
    assert key == same
    assert resolved_key(two, key, {}, {}, frozenset(), None) == (key, 0)
    assert resolved_key(two, key, {key: two}, {}, frozenset(), None) == (key, 0)
    assert resolved_key(one, key, {key: two}, {}, frozenset(), None) == (f"{key}~1", 1)
    states = {key: two, f"{key}~1": one}
    assert resolved_key(one, key, states, {}, frozenset(), None) == (f"{key}~1", 0)
    assert collision_verdict(0, 2).ok and not collision_verdict(1, 2).ok


def test_an_edited_state_is_the_one_made_from_its_graph():
    """Edits carry over what the state before has worked out; random ones, one
    after another, against the state made anew."""
    rng = np.random.default_rng(5)
    state = NetworkState.from_graph(dict.fromkeys(range(8), "C"), [(0, 1), (1, 2), (5, 6)],
                                    contacts=[(0, 7)])
    for step in range(60):
        ids = [i for i, _ in state.atoms]
        pick = [tuple(int(v) for v in rng.choice(ids, 2, replace=False)) for _ in range(4)]
        gone = [ids[0]] if step % 7 == 3 else []
        new = {state.next_id: "O"} if step % 5 == 2 else {}
        after = state.edit(add_atoms=new, form=[*pick[:2], *((ids[-1], k) for k in new)],
                           break_=[*pick[2:3], *list(state.bonds)[:1]],
                           touch=pick[3:], untouch=list(state.contacts)[:1], remove=gone)
        fresh = NetworkState.from_graph(after.symbols, after.bonds, after.ledger,
                                        after.contacts)
        assert after == fresh and after.atoms == fresh.atoms
        assert after.neighbors == fresh.neighbors
        assert after.contacts.isdisjoint(after.bonds)
        state = after
    with pytest.raises(ValueError, match="not between two atoms"):
        state.edit(form=[(ids[0], 999)])
