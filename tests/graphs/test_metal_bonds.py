"""Two metals within reach of each other: bonded, or only bridged."""

import sys
from pathlib import Path

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")
from ase import Atoms
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).parents[1] / "surfaces"))
from surface_cases import METALS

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


@every("case", METALS, ids=lambda c: c.name)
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
