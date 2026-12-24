"""The network of a half-reaction from structures: TiCl4 on a hydroxylated slab.

Geometry only -- bond graphs and layer operations; no calculator is called.
Four hydroxyls on the top Pt atoms of a 2x2 Pt(111) cell (one orbit) and one
on the bottom, which must not react.
"""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111

from srxnkit.evidence.verdicts import Severity
from srxnkit.geometry import (
    coadsorbed_network,
    gas_phase_network,
    half_reaction_network,
)
from srxnkit.geometry.structure_networks import BOND_CHANGE


def hydroxylated(bottom=True):
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    x = slab.get_positions()
    for i in [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1]:
        slab += Atoms("OH", positions=[x[i] + [0, 0, 2.0], x[i] + [0, 0, 2.97]])
    if bottom:
        low = int(np.argmin(x[:, 2]))
        slab += Atoms("OH", positions=[x[low] - [0, 0, 2.0], x[low] - [0, 0, 2.97]])
    return slab


def titanium_tetrachloride():
    d = 2.17 / np.sqrt(3)
    return Atoms("TiCl4", positions=[[0, 0, 0], [d, d, d], [-d, -d, d],
                                     [-d, d, -d], [d, -d, -d]])


def test_ticl4_network_from_structures():
    slab = hydroxylated(bottom=False)
    sym = half_reaction_network(slab, titanium_tetrachloride(), max_depth=2)
    plain = half_reaction_network(slab, titanium_tetrachloride(), max_depth=2,
                                  symmetry=False)
    assert sym.verdicts[0].id == "law.atom_balance"
    assert sym.verdicts[0].severity == Severity.PASS
    assert len(sym.states) < len(plain.states)
    adducts = [e for e in sym.edges
               if e.family == "molecular_adsorption" and e.source == sym.root]
    assert len(adducts) == 1 and adducts[0].paths == 4     # four equivalent OH
    # one HCl released: ||-O-TiCl3 from the adduct, and ||-O-TiCl2 with a Cl
    # on a Pt (under the hydroxyl, or one further) from dissociative adsorption
    first = sym.find(lambda st: st.gas_dict == {"Cl4Ti": -1, "ClH": 1})
    shells = []
    for k in first:
        st = sym.states[k]
        (ti,) = [i for i, s in st.atoms if s == "Ti"]
        shells.append(sorted(st.symbols[j] for j in st.neighbors[ti]))
    assert sorted(shells) == [["Cl", "Cl", "Cl", "O"]] + [["Cl", "Cl", "O"]] * 2


def test_the_bottom_side_does_not_react():
    slab = hydroxylated(bottom=True)
    net = half_reaction_network(slab, titanium_tetrachloride(), max_depth=1)
    bottom_o = len(slab) - 2
    for st in net.states.values():
        ti = [i for i, s in st.atoms if s == "Ti"]
        assert all(bottom_o not in st.neighbors[i] for i in ti)


def test_the_coreactant_half_from_structures():
    from srxnkit.geometry import coreactant_network
    from srxnkit.geometry.structure_networks import surface_ligands
    slab = fcc111("Al", size=(2, 2, 2), vacuum=8.0)
    x = slab.get_positions()
    for i in [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1]:
        c = x[i] + [0, 0, 1.97]
        slab += Atoms("CH3", positions=[c, c + [1.03, 0, 0.36], c + [-0.51, 0.89, 0.36],
                                        c + [-0.51, -0.89, 0.36]])
    water = Atoms("H2O", positions=[[0.76, 0.59, 0], [-0.76, 0.59, 0], [0, 0, 0]])
    ligands = surface_ligands(slab, "Al")
    assert len(ligands) == 4 and all(len(p) == 1 and len(p[0]) == 4
                                     for p in ligands.values())
    net = coreactant_network(slab, water, max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    (adduct,) = [e for e in net.edges if e.source == net.root]
    assert adduct.family == "molecular_adsorption" and adduct.paths == 4
    # the methyl of the Al the water sits on (either proton: 2 paths) and of
    # one of its three neighbors (3 x 2)
    exchanges = sorted(e.paths for e in net.edges if e.family == "ligand_exchange")
    assert exchanges == [2, 6]
    assert all(net.states[e.target].gas_dict == {"H2O": -1, "CH4": 1}
               for e in net.edges if e.family == "ligand_exchange")


def dimethyl_ether():
    return Atoms("OCCHHHHHH", positions=[
        [0, 0, 0], [1.17, 0.79, 0], [-1.17, 0.79, 0],
        [1.17, 1.45, 0.89], [1.17, 1.45, -0.89], [2.06, 0.15, 0],
        [-1.17, 1.45, 0.89], [-1.17, 1.45, -0.89], [-2.06, 0.15, 0]])


def test_an_organic_molecule_physisorbs_then_cleaves():
    """No metal center: a hydrogen bond on a hydroxyl's H (one orbit of
    four), then Pt-O-CH3 + CH3OH across it -- no O-O bond, no H2."""
    slab = hydroxylated(bottom=False)
    net = half_reaction_network(slab, dimethyl_ether(), max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    fams = {e.family for e in net.edges}
    assert fams <= {"hydrogen_bond_adsorption", "contact_exchange", "hydrogen_transfer"}
    assert {"hydrogen_bond_adsorption", "contact_exchange"} <= fams
    phys = [e for e in net.edges if e.source == net.root
            and e.family == "hydrogen_bond_adsorption"]
    assert len(phys) == 1 and phys[0].paths == 4
    gas = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert gas == {"CH4O"}


@pytest.mark.slow
def test_reach_in_space_through_proximity():
    """reach 1 from Ti: only its own O.  With reach_A the neighboring
    hydroxyls (2.77 A apart on Pt(111)) are one step away, so a second HCl
    can leave."""
    from srxnkit.geometry.structure_networks import proximity_pairs
    slab = hydroxylated(bottom=False)
    o = [i for i, s in enumerate(slab.get_chemical_symbols()) if s == "O"]
    assert len(proximity_pairs(slab, o, 3.0)) == 6       # 2x2 cell: all pairs
    two = lambda net: [k for k, st in net.states.items() if st.gas_dict.get("ClH") == 2]
    bonds_only = half_reaction_network(slab, titanium_tetrachloride(), max_depth=3, reach=2)
    spatial = half_reaction_network(slab, titanium_tetrachloride(), max_depth=3, reach=2,
                                    reach_A=3.0)
    assert not two(bonds_only) and two(spatial)


def test_gas_phase_network_from_structures():
    """Ethanol alone: water and ethylene (the C-O bond leaves, not C-C);
    with dimethyl ether beside it, no metal: nothing bimolecular happens and
    the ether is untouched."""
    from srxnkit.geometry.structure_networks import gas_phase_network
    from srxnkit.networks import molecules_of
    ethanol = Atoms("CCOHHHHHH", positions=[
        [0, 0, 0], [1.52, 0, 0], [2.0, 1.35, 0], [2.95, 1.35, 0],
        [-0.36, 1.03, 0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
        [1.88, -0.51, 0.89], [1.88, -0.51, -0.89]])
    net = gas_phase_network(ethanol, max_depth=2)
    assert net.verdicts[0].severity == Severity.PASS
    assert {molecules_of(st) for st in net.states.values()} == {("C2H6O",),
                                                                ("C2H4", "H2O")}
    both = gas_phase_network(ethanol, dimethyl_ether(), max_depth=2)
    assert {molecules_of(st) for st in both.states.values()} == {
        ("C2H6O", "C2H6O"), ("C2H4", "C2H6O", "H2O")}


@pytest.mark.slow
def test_coadsorbed_network_precursor_and_inhibitor_on_slab():
    """TiCl4 + dimethyl ether on hydroxylated Pt(111): co-adsorption,
    Langmuir-Hinshelwood ether cleavage (CH3Cl) across proximity + H-bond
    contact, methanol release, intact slab framework, and zero radicals."""
    from srxnkit.geometry import coadsorbed_network
    slab = hydroxylated(bottom=False)
    net = coadsorbed_network(
        slab, [titanium_tetrachloride(), dimethyl_ether()],
        max_depth=3, reach=5, reach_A=3.0, max_states=1500,
    )
    assert net.verdicts[0].id == "law.atom_balance"
    assert net.verdicts[0].severity == Severity.PASS
    # Every slab framework-framework bond remains intact across all states
    root = net.states[net.root]
    fw = net.framework
    fw_bonds = {(i, j) for i, j in root.bonds if i in fw and j in fw}
    assert all(fw_bonds <= st.bonds for st in net.states.values())
    # Co-adsorbed states with both TiCl4 and DME exist
    coads = net.find(lambda st: st.gas_dict.get("Cl4Ti") == -1
                     and st.gas_dict.get("C2H6O") == -1)
    assert coads
    released = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert "ClH" in released          # ligand exchange
    assert "CH4O" in released         # organic contact exchange (methanol)
    assert "CH3Cl" in released        # Langmuir-Hinshelwood Ti-Cl + Me-OMe
    assert not (released & {"Cl", "CH3", "C3H10O"})   # no radicals or fused gas


def test_coadsorbed_network_on_surface_decomposition():
    """Ethanol adsorbed by H-bond on hydroxylated Pt(111) undergoes both
    surface condensation (H2O) and on-surface 1,2-elimination (C2H4 + H2O)."""
    from srxnkit.geometry import coadsorbed_network
    slab = hydroxylated(bottom=False)
    ethanol = Atoms("CCOHHHHHH", positions=[
        [0, 0, 0], [1.52, 0, 0], [2.0, 1.35, 0], [2.95, 1.35, 0],
        [-0.36, 1.03, 0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
        [1.88, -0.51, 0.89], [1.88, -0.51, -0.89]])
    net = coadsorbed_network(slab, [ethanol], max_depth=2, reach=3, reach_A=3.0)
    assert net.verdicts[0].severity == Severity.PASS
    released = {f for st in net.states.values() for f, n in st.gas if n > 0}
    assert "C2H4" in released and "H2O" in released


@pytest.mark.slow
def test_the_builders_take_bond_changes_in_place_of_templates():
    slab, precursor = hydroxylated(bottom=False), titanium_tetrachloride()
    templates = half_reaction_network(slab, precursor, max_depth=1)
    free = half_reaction_network(slab, precursor, max_depth=1, families=BOND_CHANGE)
    assert set(templates.states) <= set(free.states)
    assert {edge.family for edge in free.edges} == {"bond_change"}
    limited = coadsorbed_network(slab, [precursor], max_depth=1, families=BOND_CHANGE,
                                 max_doses={"Cl4Ti": 0})
    assert all(state.gas_dict.get("Cl4Ti", 0) == 0 for state in limited.states.values())

    water = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    def joined(**changed):
        net = gas_phase_network(precursor, water, max_depth=1, families=BOND_CHANGE,
                                **changed)
        return [s for s in net.states.values() if len(s.components()) == 1]
    assert joined() and not joined(bimolecular=False)
