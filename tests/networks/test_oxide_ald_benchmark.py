"""Atomic layer deposition of Al2O3 and ZrO2 with ozone and water: the steps a
network finds against the published ones.

* Trimethylaluminum and ozone, step by step: density functional calculations of
  M. Kayanuma, Y. K. Choe, T. Hagiwara, N. Kameda and Y. Shimoi, ACS Omega 6,
  26282 (2021), on molecules that stand for the surface.
* The surface species and gases of the same process: infrared and mass spectra
  of D. N. Goldstein, J. A. McCormick and S. M. George, J. Phys. Chem. C 112,
  19530 (2008).
* The amide half and the water half on hydroxyls: R. Xu et al., Front. Chem. 10,
  1035902 (2022), for Zr(NMe2)4; here with the ethylmethylamide.
* The gases with an ethylmethylamide (of hafnium) and ozone: M. Rose et al.,
  ACS Appl. Mater. Interfaces 2, 347 (2010).
"""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from hydroxyl_ring import FRAMEWORK, ring_operations, ring_surface, tma

from srxnkit.graphs.bonds import reached_atoms
from srxnkit.networks import enumerate_gas_network, enumerate_network
from srxnkit.networks.from_structures import coreactant_families, default_families
from srxnkit.reactions import (
    BondChange,
    LigandExchange,
    MolecularAdsorption,
    Molecule,
    NetworkState,
    OxygenTransfer,
    closed_shell,
    gas_species,
    unpaired_electrons,
)

#: a group as its atoms, each hung on an earlier one (0: the metal)
GROUPS = {
    "CH3": "C0 H1 H1 H1", "OCH3": "O0 C1 H2 H2 H2", "OH": "O0 H1", "OH2": "O0 H1 H1",
    "O2": "O0 O1", "O2H": "O0 O1 H2", "O3H": "O0 O1 O2 H3",
    "O3CH3": "O0 O1 O2 C3 H4 H4 H4", "OCH2": "O0 C1 H2 H2",
    "OCH2OOH": "O0 C1 H2 H2 O2 O5 H6", "OCH2OOH, held twice": "O0 C1 H2 H2 O2 O5+0 H6",
    "OCHOH": "O0 C1 H2 O2 H4", "OCHO": "O0 C1 H2 O2", "OCHO, held twice": "O0 C1 H2 O2+0",
    "OCO2H": "O0 C1 O2 O2 H4", "OCO4H": "O0 C1 O2 O2 O4 O5 H6",
    "N(CH3)C2H5": "N0 C1 C1 C3 H2 H2 H2 H3 H3 H4 H4 H4",
}


def _hang(metal, group, symbols, bonds):
    """``group`` on atom ``metal``, its atoms numbered on from the last."""
    base = max(symbols)
    for n, atom in enumerate(GROUPS[group].split(), start=1):
        symbols[base + n] = atom[0]
        for on in atom[1:].split("+"):
            bonds.append((base + int(on) if int(on) else metal, base + n))


def _complex(metal, *groups):
    symbols, bonds = {0: metal}, []
    for group in groups:
        _hang(0, group, symbols, bonds)
    return Molecule.from_graph({"symbols": symbols, "bonds": bonds}, 0)


def _molecule(symbols, *bonds, center=0):
    return Molecule.from_graph({"symbols": dict(enumerate(symbols)), "bonds": bonds}, center)


OZONE = _molecule("OOO", (0, 1), (1, 2), center=1)
WATER = _molecule("OHH", (0, 1), (0, 2))
GAS = {"O3": OZONE, "O2": _molecule("OO", (0, 1)), "CO2": _molecule("OCO", (0, 1), (1, 2)),
       "CO": _molecule("CO", (0, 1)),
       "CH4": _molecule("CHHHH", *((0, k) for k in range(1, 5)))}

#: groups on Al and gas before and after, bonds broken and formed, equivalent ways
STEPS = [
    # any of three CH3, either end of O3
    ("CH3 CH3 CH3; O3", "CH3 CH3 O3CH3", 1, 2, 6),
    ("CH3 CH3 O3CH3", "CH3 CH3 OCH3 O2", 1, 1, 1),
    ("CH3 CH3 OCH3 O2", "CH3 CH3 OCH3; O2", 1, 0, 1),
    # any of three H
    ("CH3 CH3 OCH3 O2", "CH3 CH3 OCH2 O2H", 1, 1, 3),
    ("CH3 CH3 OCH2 O2H", "CH3 CH3 OCH2OOH", 1, 1, 1),
    ("CH3 CH3 OCH2OOH", "CH3 CH3 OCH2OOH, held twice", 0, 1, 1),
    # either H
    ("CH3 CH3 OCH2OOH, held twice", "CH3 CH3 OCHOH OH", 2, 1, 2),
    ("CH3 CH3 OCHOH OH", "CH3 CH3 OCHO OH2", 1, 1, 1),
    # either H of the water, either CH3
    ("CH3 CH3 OCHO OH2", "CH3 OCHO OH; CH4", 2, 1, 4),
    ("CH3 OCHO OH", "CH3 OCHO, held twice OH", 0, 1, 1),
    ("CH3 CH3 OCH3; O3", "CH3 OCH3 O3CH3", 1, 2, 4),
    ("CH3 OCHO OH; O3", "OCHO OH O3CH3", 1, 2, 2),
    # either formate, either end of O3
    ("OCHO OCHO OH; O3", "OCHO OH O3H; CO2", 2, 2, 4),
    # either O of CO2, between Al and O3H or between the first two O of it
    ("OCHO OH O3H; CO2", "OCHO OH OCO4H", 1, 2, 4),
    # H to the O next to the C or to the other O of the C, or OH to the C
    ("OCHO OH OCO4H", "OCHO OH OCO2H; O2", 2, 1, 3),
    # OH from C to Al, or H to the O on Al
    ("OCHO OH OCO2H", "OCHO OH OH; CO2", 2, 1, 2),
    ("OCHO OH OCO2H", "OH OH OCO2H; CO", 2, 1, 1),
]


def _side(text):
    groups, _, gas = text.partition("; ")
    groups = groups.replace(", held twice", "_").split()
    return [_complex("Al", *(g.replace("_", ", held twice") for g in groups)),
            *(GAS[g] for g in gas.split())]


@pytest.mark.parametrize("before, after, breaks, forms, ways", STEPS,
                         ids=[f"{a} - {b}" for a, b, *_ in STEPS])
def test_every_published_step_of_the_ozone_half_is_found(before, after, breaks, forms, ways):
    rule = BondChange(breaks=breaks, forms=forms, reach=5, bimolecular=True)
    net = enumerate_gas_network(_side(before), [rule], max_depth=1)
    target = enumerate_gas_network(_side(after), [], max_depth=0).root
    assert [e.paths for e in net.edges if (e.source, e.target) == (net.root, target)] == [ways]


def test_lone_pairs_shared_by_two_neighbors():
    """Closed shell: ozone, nitrous oxide, sulfur dioxide, nitromethane, nitric
    acid.  Radicals all the same: HO3, NO2.  A carbonyl ylide is not counted."""
    def shell(symbols, *bonds):
        state = NetworkState.from_graph(dict(enumerate(symbols)), bonds)
        electrons = unpaired_electrons(state.symbols, state.bonds)
        assert closed_shell(state, state.symbols) == (electrons == 0)
        return electrons
    chain = (0, 1), (1, 2)
    assert [shell(s, *chain) for s in ("OOO", "NNO", "OSO", "OCO")] == [0] * 4
    assert shell("NOOCHHH", (0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (3, 6)) == 0
    assert shell("NOOOH", (0, 1), (0, 2), (0, 3), (3, 4)) == 0
    assert shell("ONO", *chain) == 1
    assert shell("HOOO", *chain, (2, 3)) == 1
    assert shell("OCHHCHH", (0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (4, 6)) == 2


def _surface(metal, *sites):
    """The ring with ``metal`` in place of the H of some hydroxyls, each with
    its groups; ``(state, the metal atoms)``."""
    ring = ring_surface()
    symbols, bonds, metals = dict(ring.symbols), list(ring.bonds), []
    for o, groups in enumerate(sites, start=4):
        bonds.remove((o, o + 4))
        del symbols[o + 4]
        m = max(max(symbols), 11) + 1
        symbols[m] = metal
        bonds.append((o, m))
        metals.append(m)
        for group in groups:
            _hang(m, group, symbols, bonds)
    return NetworkState.from_graph(symbols, bonds), metals


def _groups_on(state, metal):
    out = []
    for i in state.neighbors[metal] - FRAMEWORK:
        piece = set(reached_atoms(i, state.neighbors, blocked={metal}))
        out.append(gas_species({k: state.symbols[k] for k in piece},
                               [b for b in state.bonds if piece.issuperset(b)]))
    return out


def test_the_ozone_half_burns_a_methyl_to_the_observed_groups():
    """Methoxide, formate, bicarbonate and hydroxyl on Al; CH4, CO2 and H2O in
    the gas.  Each group comes after as many oxygens as it needs."""
    root, (al,) = _surface("Al", ["CH3"])
    net = enumerate_network(root, coreactant_families(OZONE, center="Al", max_doses=4),
                            framework=FRAMEWORK | {al}, max_depth=6)
    assert net.verdicts[0].severity.name == "PASS"
    wanted = {name: _groups_on(*_one(name))[0] for name in ("OCH3", "OCHO", "OCO2H", "OH")}
    ozone = {}
    for state in net.states.values():
        for name, species in wanted.items():
            if species in _groups_on(state, al):
                used = -state.gas_dict["O3"]
                assert state.gas_dict["O2"] == used
                ozone[name] = min(used, ozone.get(name, 9))
    assert ozone == {"OCH3": 1, "OCHO": 3, "OCO2H": 4, "OH": 2}
    assert {"CH4", "CO2", "H2O"} <= {g for s in net.states.values() for g in s.gas_dict}


def _one(group):
    state, (metal,) = _surface("Al", [group])
    return state, metal


def test_the_ozone_half_burns_an_ethylmethylamide():
    root, (zr,) = _surface("Zr", ["N(CH3)C2H5"])
    net = enumerate_network(root, coreactant_families(OZONE, center="Zr", max_doses=4),
                            framework=FRAMEWORK | {zr}, max_depth=5)
    gases = {g.partition(" ")[0] for s in net.states.values() for g in s.gas_dict}
    assert {"C3H9N", "H2O", "CO2", "CH2O", "CH3NO2"} <= gases


@every("precursor, by_product", [
    (tma(), "CH4"), (_complex("Zr", *["N(CH3)C2H5"] * 4), "C3H9N")], ids=["TMA", "TEMAZ"])
def test_the_metal_half_loses_two_ligands_and_bridges(precursor, by_product):
    """M-O with one by-product gone, then O-M-O with two."""
    families = default_families(precursor, parent="O", terminal="H", acceptors=("Al",),
                                reach=4)        # M-O-Al-Al-O: the next hydroxyl
    net = enumerate_network(ring_surface(), families, framework=FRAMEWORK,
                            permutations=ring_operations(), max_depth=3)
    ligands = len(precursor.ligands())
    seen = set()
    for state in net.states.values():
        for m in state.symbols:
            if m > 11 and state.symbols[m] == precursor.symbols[precursor.center]:
                held = state.neighbors[m]
                seen.add((state.gas_dict.get(by_product, 0), len(held & FRAMEWORK),
                          len(held - FRAMEWORK)))
    assert {(0, 1, ligands), (1, 1, ligands - 1), (2, 2, ligands - 2)} <= seen


def test_the_water_half_and_the_couplings():
    """Two amines for two waters; then Zr-O-Zr from amide and hydroxyl, or from
    two hydroxyls, with the amine or water leaving."""
    amide = "N(CH3)C2H5"
    rules = coreactant_families(WATER, center="Zr", max_doses=2)
    root, (zr,) = _surface("Zr", [amide, amide])
    net = enumerate_network(root, rules, framework=FRAMEWORK | {zr}, max_depth=4)
    assert {"H2O": -2, "C3H9N": 2} in [s.gas_dict for s in net.states.values()]
    for other, gas, ways in ((amide, "C3H9N", 1), ("OH", "H2O", 2)):
        root, metals = _surface("Zr", [other], ["OH"])
        net = enumerate_network(root, rules, framework=FRAMEWORK | set(metals), max_depth=1,
                                proximity=[tuple(metals)])
        bridged = [e.paths for e in net.edges if net.states[e.target].gas_dict == {gas: 1}
                   and any(set(metals) <= n for n in net.states[e.target].neighbors.values())]
        assert bridged == [ways]


def test_an_oxidant_gives_only_an_end_oxygen_it_can_spare():
    assert OxygenTransfer(OZONE).gives() == [0, 2]
    assert OxygenTransfer(_molecule("NNO", (0, 1), (1, 2))).gives() == [2]
    for other in (WATER, GAS["CO2"], GAS["O2"]):
        if other is GAS["CO2"]:           # leaves CO: allowed by valence
            assert OxygenTransfer(other).gives()
        else:
            with pytest.raises(ValueError, match="no end oxygen"):
                OxygenTransfer(other)


def _in_space(molecule):
    """A structure of a molecule from its graph alone."""
    from ase import Atoms

    from srxnkit.geometry import embed_graph
    symbols = [molecule.symbols[i] for i in range(len(molecule.symbols))]
    start = np.random.default_rng(0).normal(scale=2.5, size=(len(symbols), 3))
    got = embed_graph(start, symbols, molecule.bonds, range(len(symbols)), known_bonds=(),
                      restarts=20)
    assert got.sound()
    return Atoms(symbols, got.positions)


def _hydroxylated_alumina():
    """Al2O3(0001) cut above an O plane, an H upright on every O, 2x2."""
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.spacegroup import crystal

    from srxnkit.surfaces import generate_slabs
    bulk = crystal(["Al", "O"], [(0, 0, 0.3522), (0.3064, 0, 0.25)], spacegroup=167,
                   cellpar=[4.759, 4.759, 12.991, 90, 90, 120])
    slab = next(t.atoms for t in generate_slabs(bulk, (0, 0, 1), min_thickness_A=4,
                                                vacuum_A=16)
                if t.atoms.symbols[int(np.argmax(t.atoms.positions[:, 2]))] == "O")
    slab = slab.repeat((2, 2, 1))
    z = slab.positions[:, 2]
    outer = np.flatnonzero(z > z.max() - 0.1)
    fixed = np.flatnonzero(z < z.max() - 2.5)
    slab += Atoms(["H"] * len(outer), slab.positions[outer] + [0, 0, 0.97])
    slab.set_constraint(FixAtoms(fixed))
    return slab


@pytest.mark.parametrize("precursor, by_product", [
    (tma(), "CH4"),
    pytest.param(_complex("Zr", *["N(CH3)C2H5"] * 4), "C3H9N", marks=pytest.mark.slow)],
    ids=["TMA", "TEMAZ"])
def test_the_metal_half_as_structures_on_alumina(precursor, by_product):
    """Every state with one by-product gone, the metal on one O or on two, has
    a structure with the bonds of its graph."""
    pytest.importorskip("ase")
    from srxnkit.geometry import network_structures
    from srxnkit.networks import half_reaction_network
    slab, gas = _hydroxylated_alumina(), _in_space(precursor)
    metal = precursor.symbols[0]
    net = half_reaction_network(slab, gas, max_depth=2, families=[
        MolecularAdsorption(precursor), LigandExchange(centers=(metal,))])
    built = network_structures(net, slab, {gas.get_chemical_formula("hill"): gas})
    on = []
    for key, state in net.states.items():
        if state.gas_dict.get(by_product) == 1:
            assert built[key]["mismatched"] == 0, built[key]["placement"].detail
            (m,) = (i for i in state.symbols if i >= len(slab) and state.symbols[i] == metal)
            on.append(sum(state.symbols[j] == "O" for j in state.neighbors[m]))
    assert set(on) == {1, 2}


def _flat_tma():
    """Al(CH3)3 with its Al and C in one plane, as it is in the gas."""
    from ase import Atoms
    methyl = np.array([[1.97, 0, 0], [2.34, 1.03, 0], [2.34, -0.51, 0.89], [2.34, -0.51, -0.89]])
    turns = [np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
             for a in 2 * np.pi * np.arange(3) / 3]
    return Atoms("Al" + "CH3" * 3, np.vstack([np.zeros(3), *(methyl @ t.T for t in turns)]))


def test_the_default_steps_on_alumina_are_those_of_the_precursor():
    """Three rules of the networks from a slab: no proton moves between hydroxyls that touch
    no adsorbate, no methyl goes to an aluminum with six oxygens under the surface, and the
    metal is on three oxygens only where one place reaches them all."""
    pytest.importorskip("ase")
    from srxnkit.geometry import network_structures
    from srxnkit.networks import half_reaction_network
    slab, gas = _hydroxylated_alumina(), _flat_tma()
    n = len(slab)
    net = half_reaction_network(slab, gas, max_depth=2, reach=4)
    assert {e.family for e in net.edges} == {"molecular_adsorption", "ligand_exchange",
                                             "hydrogen_transfer"}
    assert sum(not any(i >= n for i in s.symbols) for s in net.states.values()) == 1
    for state in net.states.values():
        for m in state.symbols:
            if m >= n and state.symbols[m] == "C":
                assert all(j >= n for j in state.neighbors[m])
    built = network_structures(net, slab, {"C3H9Al": gas})
    assert not any(s["mismatched"] for s in built.values())

    families = [MolecularAdsorption(tma()), LigandExchange(centers=("Al",), reach=4)]
    given = dict(max_depth=3, reach=4, families=families)
    fits = half_reaction_network(slab, gas, **given)
    every_one = half_reaction_network(slab, gas, fit_sites=False, **given)
    wrong = {k for k, s in network_structures(every_one, slab, {"C3H9Al": gas}).items()
             if s["mismatched"]}
    assert wrong and set(fits.states) == set(every_one.states) - wrong
    said = fits.verdicts[-1]
    assert said.id == "network.placeable" and said.value > 0 and "Al on O" in said.detail


def _slab_of(symbols, bonds):
    return NetworkState.from_graph(dict(enumerate(symbols)), bonds)


def test_which_cations_have_a_free_site():
    from srxnkit.networks.from_structures import saturated_cations

    def ion(metal, n, first=0):
        """``metal`` with ``n`` oxygens, numbered from ``first``."""
        return [metal] + ["O"] * n, [(first, first + 1 + k) for k in range(n)]

    def both(a, b):
        one, two = ion(*a), ion(*b, first=a[1] + 1)
        return saturated_cations(_slab_of(one[0] + two[0], one[1] + two[1]))

    assert both(("Al", 6), ("Al", 4)) == {0}
    assert both(("Ti", 6), ("Ti", 5)) == {0}
    assert both(("Hf", 7), ("Hf", 6)) == {0}           # six is not all it has elsewhere
    assert both(("Si", 4), ("Al", 3)) == set()
    # an atom of a metal, whatever is on it
    assert saturated_cations(_slab_of(["Al"] + ["O"] * 6 + ["Al"],
                                      [(0, k) for k in range(1, 8)])) == set()
    # five oxygens and a ligand that may leave, beside an ion with six
    one, two = ion("Ti", 6), ion("Ti", 6, first=7)
    slab = _slab_of(one[0] + two[0], one[1] + two[1])
    assert saturated_cations(slab) == {0, 7}
    assert saturated_cations(slab, leaving=[13]) == {0}


def _chloride_on_titania():
    """TiO2(110), 2x2, with a Cl on one five-fold Ti; and the ids of the six-fold ones."""
    from ase import Atoms
    from ase.spacegroup import crystal

    from srxnkit.graphs.bonds import graph_data
    from srxnkit.surfaces import generate_slabs
    rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.3053, 0.3053, 0)], spacegroup=136,
                     cellpar=[4.594, 4.594, 2.959, 90, 90, 90])
    for cut in generate_slabs(rutile, (1, 1, 0), min_thickness_A=5, vacuum_A=14):
        slab = cut.atoms.repeat((2, 2, 1))
        g = graph_data(slab)
        near = NetworkState.from_graph(g["symbols"], g["bonds"]).neighbors
        z = slab.positions[:, 2]
        top = [i for i in range(len(slab)) if slab.symbols[i] == "Ti"
               and z[i] > z[slab.symbols == "Ti"].max() - 0.3]
        if sorted(len(near[i]) for i in top) == [5] * 4 + [6] * 4:
            five = next(i for i in top if len(near[i]) == 5)
            return (slab + Atoms("Cl", [slab.positions[five] + [0, 0, 2.28]]),
                    [i for i in top if len(near[i]) == 6])
    raise AssertionError("no cut of rutile has five-fold and six-fold Ti on top")


def _cyclopentadienyl_zirconium():
    """O-Zr(C5H5)Cl2 on a silicon, and what its atoms are there for."""
    from ase import Atoms

    from srxnkit.graphs import AtomRole, StructureRoles
    turn = 2 * np.pi * np.arange(5) / 5
    ring = [np.c_[r * np.cos(turn), r * np.sin(turn), np.full(5, 2.2)] for r in (1.21, 2.29)]
    x = np.vstack([[[0, 0, -3.6], [0, 0, -1.95], [0, 0, 0]], *ring,
                   [[2.21, 0, -0.99], [-2.21, 0, -0.99]]])
    slab = Atoms("SiOZrC5H5Cl2", positions=x, cell=[14, 14, 20], pbc=(True, True, False))
    slab.center()
    return slab, StructureRoles.from_atoms({
        AtomRole.SUBSTRATE: [0, 1], AtomRole.PRECURSOR: [2], AtomRole.LIGAND: range(3, 15)})


def test_water_takes_off_a_ligand_that_fills_the_last_site():
    """Six neighbors with the chloride, eight with the ring: neither holds water off."""
    pytest.importorskip("ase")
    from ase.build import molecule

    from srxnkit.networks import coreactant_network
    slab, six_fold = _chloride_on_titania()
    n = len(slab)
    net = coreactant_network(slab, molecule("H2O"), center="Ti", max_depth=2, reach_A=4.0)
    assert any(s.gas_dict.get("ClH") for s in net.states.values())
    assert not any(j >= n for s in net.states.values() for i in six_fold for j in s.neighbors[i])

    slab, roles = _cyclopentadienyl_zirconium()
    net = coreactant_network(slab, molecule("H2O"), center="Zr", max_depth=2, roles=roles)
    assert {"ClH", "C5H6"} <= {gas for s in net.states.values() for gas in s.gas_dict}


def test_atoms_that_turn_about_one_bond_are_not_held_against_a_place():
    """Two silanols 5 A apart may turn toward a metal; two oxygens of the lattice may not."""
    pytest.importorskip("ase")
    from ase import Atoms

    from srxnkit.networks.from_structures import _Placeable
    x = [[0, 0, 0], [5, 0, 0], [-1, 0, -1.3], [1, 0, -1.3], [4, 0, -1.3], [6, 0, -1.3]]
    slab = Atoms("O2Si4", positions=x)
    for bonds, fits in (([(0, 2), (1, 4)], True), ([(0, 2), (0, 3), (1, 4), (1, 5)], False)):
        root = _slab_of(slab.get_chemical_symbols(), bonds)
        bridging = root.edit(add_atoms={6: "Al"}, form=[(6, 0), (6, 1)])
        assert _Placeable(slab, root, range(6))(bridging) is fits


@pytest.mark.parametrize("oxidant", ["O3", "N2O"])
def test_from_structures_to_structures(oxidant):
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import fcc111, molecule
    from ase.constraints import FixAtoms

    from srxnkit.geometry import network_structures
    from srxnkit.networks import coreactant_network
    slab = fcc111("Al", size=(2, 2, 2), vacuum=8.0)
    c = slab.positions[-1] + [0, 0, 1.97]
    slab += Atoms("CH3", positions=[c, c + [1.03, 0, 0.36], c + [-0.51, 0.89, 0.36],
                                    c + [-0.51, -0.89, 0.36]])
    slab.set_constraint(FixAtoms(range(8)))
    gas = molecule(oxidant)
    net = coreactant_network(slab, gas, max_depth=2, max_doses=2)
    built = network_structures(net, slab, {gas.get_chemical_formula("hill"): gas})
    assert len(built) == len(net.states) > 3
    assert not any(s["mismatched"] for s in built.values())
