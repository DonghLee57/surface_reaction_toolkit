"""Two metals within reach of each other: bonded, or only bridged."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).parents[1] / "surfaces"))
from surface_cases import COVALENT, GROUPS, METALS

from srxnkit.graphs.bonds import bond_pairs
from srxnkit.graphs.elements import is_metal
from srxnkit.surfaces import place_molecule, slab_sites


def _metal_bonds(atoms, count=None):
    symbols = atoms.get_chemical_symbols()
    pairs = bond_pairs(atoms.positions, symbols, atoms.cell[:], atoms.pbc)
    count = len(atoms) if count is None else count
    return {(i, j) for i, j in pairs
            if is_metal(symbols[i]) and is_metal(symbols[j]) and max(i, j) < count}


def _ring(n, r, z, turn=0.0):
    t = 2 * np.pi * np.arange(n) / n + turn
    return np.c_[r * np.cos(t), r * np.sin(t), np.full(n, z)]


def _bridged(metal, apart, bridge, bond, n):
    """Two metals ``apart`` with ``n`` bridges ``bond`` from each."""
    out = np.sqrt(bond**2 - apart**2 / 4)
    return Atoms([metal] * 2 + [bridge] * n,
                 np.r_[[[0, 0, apart / 2], [0, 0, -apart / 2]], _ring(n, out, 0.0)])


def _capped(metal, apart, ligand, bond, n, up):
    """Two metals with ``n`` ligands each, leaning ``up`` along the axis."""
    ring = _ring(n, np.sqrt(bond**2 - up**2), apart / 2 + up)
    return Atoms([metal] * 2 + [ligand] * 2 * n, np.r_[
        [[0, 0, apart / 2], [0, 0, -apart / 2]], ring, ring * [1, 1, -1]])


@pytest.mark.parametrize("name, dimer", [
    ("Zr2(mu-Cl)2", _bridged("Zr", 3.90, "Cl", 2.52, 2)),
    ("Al2(mu-OCH3)2", _bridged("Al", 2.86, "O", 1.85, 2)),
    ("Ti-O-Ti", _bridged("Ti", 3.57, "O", 1.95, 1)),
])
def test_metals_with_a_ligand_between_them_are_not_bonded(name, dimer):
    assert _metal_bonds(dimer) == set()
    assert _metal_bonds(dimer[[0, 1]]) == {(0, 1)}       # it is what is between
    # and every metal keeps its ligands
    assert len(bond_pairs(dimer.positions, dimer.get_chemical_symbols())) == 2 * (
        len(dimer) - 2)


@pytest.mark.parametrize("name, dimer", [
    ("Cu2", Atoms("Cu2", [[0, 0, 0], [0, 0, 2.22]])),
    ("Pt2", Atoms("Pt2", [[0, 0, 0], [0, 0, 2.33]])),
    ("Mn2(CO)10", _capped("Mn", 2.90, "C", 1.86, 4, 0.05)),
    ("Re2Cl8", _capped("Re", 2.24, "Cl", 2.29, 4, 0.54)),
    ("Fe2(CO)9", _bridged("Fe", 2.52, "C", 2.02, 3)),    # sees them at 77 degrees
])
def test_metals_with_nothing_between_them_are_bonded(name, dimer):
    assert _metal_bonds(dimer) == {(0, 1)}


@pytest.mark.parametrize("case", [c for c in COVALENT + GROUPS
                                  if "O" in c.name], ids=lambda c: c.name)
def test_an_oxide_has_no_metal_metal_bond(case):
    slab = case.build().repeat((2, 2, 1))
    assert _metal_bonds(slab) == set()


@pytest.mark.parametrize("case", METALS, ids=lambda c: c.name)
def test_a_metal_surface_keeps_its_bonds_under_adsorbates(case):
    """One atom, or one on every site of an orbit, on each bridge and hollow."""
    slab = case.build()
    if len(slab) < 24:
        slab = slab.repeat((2, 2, 1))
    bare, n = _metal_bonds(slab), len(slab)
    representatives, every = slab_sites(slab, kinds=("bridge", "hollow"))
    for site in representatives:
        on = [s for s in every if s.orbit == site.orbit]
        x = np.array([place_molecule(slab, Atoms("O"), s, height_A="bonded").positions[-1]
                      for s in on])
        for covered in (x[:1], x):
            atoms = slab + Atoms(f"O{len(covered)}", covered)
            assert _metal_bonds(atoms, n) == bare


def test_the_rule_is_one_of_the_crystal_not_of_its_cell():
    """Rock salt sees the nearest metals at 90 degrees; in a cell of two
    atoms, eight, or on long vectors."""
    for cell in (bulk("MgO", "rocksalt", a=4.21), bulk("MgO", "rocksalt", a=4.21, cubic=True),
                 bulk("MgO", "rocksalt", a=4.21).repeat((3, 2, 2))):
        assert _metal_bonds(cell) == set()
        skewed = cell.copy()
        skewed.set_cell(np.array([[1, 0, 0], [3, 1, 0], [0, -2, 1]]) @ cell.cell[:])
        skewed.wrap()
        assert _metal_bonds(skewed) == set()
        symbols = cell.get_chemical_symbols()
        assert len(bond_pairs(cell.positions, symbols, cell.cell[:], cell.pbc)) == len(
            bond_pairs(skewed.positions, symbols, skewed.cell[:], skewed.pbc))
