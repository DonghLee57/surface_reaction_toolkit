"""Ligand-exchange structures, built before any relaxation: ligands, product, band end."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms

from srxnkit.geometry.exchange import (
    LIFT_A,
    band_end_structure,
    covalent_distance,
    ligands,
    molecule_center,
    product_structure,
)


def _tma():
    """Al(CH3)3, planar AlC3 with tetrahedral methyls."""
    pos, sym = [[0.0, 0.0, 0.0]], ["Al"]
    for k in range(3):
        a = 2 * np.pi * k / 3
        u = np.array([np.cos(a), np.sin(a), 0.0])
        c = 1.96 * u
        pos.append(c)
        sym.append("C")
        for j in range(3):
            b = 2 * np.pi * j / 3
            perp = np.array([-u[1], u[0], 0.0]) * np.cos(b) + np.array([0, 0, 1.0]) * np.sin(b)
            pos.append(c + 0.36 * u + 1.03 * perp)
            sym.append("H")
    return Atoms(sym, positions=pos)


def test_the_ligands_of_tma_are_three_methyls_around_aluminum():
    tma = _tma()
    center = molecule_center(tma)
    assert tma[center].symbol == "Al"
    found = ligands(tma.get_positions(), tma.get_chemical_symbols(), center)
    assert [lg.formula for lg in found] == ["CH3"] * 3
    assert all(tma[lg.binding].symbol == "C" for lg in found)
    assert sorted(i for lg in found for i in lg.atoms) == list(range(1, 13))
    shifted = ligands(tma.get_positions(), tma.get_chemical_symbols(), center, offset=10)
    assert shifted[0].atoms == [i + 10 for i in found[0].atoms]


def _on_hydroxyl():
    """TMA's aluminum 1.9 A beside an O-H bound to a fixed atom."""
    tma = _tma()
    tma.translate([1.5, 0.0, 3.0])
    base = Atoms("AlOH", positions=[[0, 0, 0], [0, 0, 1.8], [0, 0, 2.77]])
    return base + tma, 3                                 # center index


def test_the_product_loses_the_ligand_and_the_hydrogen_and_binds_the_parent():
    atoms, center = _on_hydroxyl()
    lg = ligands(atoms.get_positions()[3:], atoms.get_chemical_symbols()[3:],
                 0, offset=3)[0]
    molecule = list(range(3, len(atoms)))
    product, kept = product_structure(atoms, center, lg, 1, 2, molecule)
    assert len(product) == len(atoms) - 5
    assert product.get_chemical_formula() == "C2H6Al2O"
    new_center = kept.index(center)
    d = product.get_distance(new_center, kept.index(1))
    assert d <= 1.2 * covalent_distance("Al", "O")       # bound, so not moved


def test_the_band_end_keeps_the_atoms_and_lifts_the_byproduct():
    atoms, center = _on_hydroxyl()
    lg = ligands(atoms.get_positions()[3:], atoms.get_chemical_symbols()[3:],
                 0, offset=3)[0]
    end = band_end_structure(atoms, center, lg, 1, 2, list(range(3, len(atoms))))
    assert end.get_chemical_symbols() == atoms.get_chemical_symbols()
    c, h = lg.binding, 2
    assert end.get_distance(c, h) == pytest.approx(covalent_distance("C", "H"))
    rise = end.get_positions()[lg.atoms, 2] - atoms.get_positions()[lg.atoms, 2]
    assert np.all(rise == pytest.approx(LIFT_A))
    assert end.get_distance(center, 1) <= 1.2 * covalent_distance("Al", "O")


def test_a_metal_too_far_from_the_parent_is_moved_onto_it():
    atoms, center = _on_hydroxyl()
    p = atoms.get_positions()
    p[3:] += [2.0, 0.0, 1.0]                             # 3.5 A off the parent
    atoms.set_positions(p)
    lg = ligands(atoms.get_positions()[3:], atoms.get_chemical_symbols()[3:],
                 0, offset=3)[0]
    product, kept = product_structure(atoms, center, lg, 1, 2,
                                      list(range(3, len(atoms))))
    d = product.get_distance(kept.index(center), kept.index(1))
    assert d == pytest.approx(covalent_distance("Al", "O"))


def test_the_center_of_a_silane_and_a_chloride():
    sih4 = Atoms("SiH4", positions=[[0, 0, 0], [0.86, 0.86, 0.86], [-0.86, -0.86, 0.86],
                                    [-0.86, 0.86, -0.86], [0.86, -0.86, -0.86]])
    assert sih4[molecule_center(sih4)].symbol == "Si"
    ticl4 = Atoms("TiCl4", positions=[[0, 0, 0], [1.27, 1.27, 1.27], [-1.27, -1.27, 1.27],
                                      [-1.27, 1.27, -1.27], [1.27, -1.27, -1.27]])
    assert ticl4[molecule_center(ticl4)].symbol == "Ti"
    assert molecule_center(ticl4, center=2) == 2


def test_an_exchange_across_a_cell_edge_is_the_one_inside_the_cell():
    """The hydroxyl and the molecule on two sides of a cell edge."""
    def built(shift):
        atoms, center = _on_hydroxyl()
        p = atoms.get_positions()
        p[3:] += [2.0, 0.0, 1.0]                         # too far: moved onto the O
        atoms.set_positions(p + [6.0, 6.0, 4.0])
        atoms.set_cell([14.0, 14.0, 20.0])
        atoms.set_pbc([True, True, False])
        atoms.translate([shift, 0.0, 0.0])
        atoms.wrap()
        lg = ligands(atoms.get_positions()[3:], atoms.get_chemical_symbols()[3:], 0,
                     offset=3, cell=atoms.cell, pbc=atoms.pbc)[0]
        molecule = list(range(3, len(atoms)))
        product, _ = product_structure(atoms, center, lg, 1, 2, molecule)
        end = band_end_structure(atoms, center, lg, 1, 2, molecule)
        # no atom crosses the cell between the band's two ends
        assert np.abs(end.positions - atoms.positions).max() < 7.0
        return [a.get_all_distances(mic=True, vector=True) for a in (product, end)]
    for inside, across in zip(built(0.0), built(6.5)):
        assert np.allclose(inside, across, atol=1e-8)
