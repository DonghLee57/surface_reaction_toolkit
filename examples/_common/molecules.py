"""Silanols and small molecules, from bond lengths and tetrahedral angles."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from srxnkit.numerics import rotation_about, rotation_onto
from srxnkit.surfaces import GCMCSpecies

UP = np.array([0.0, 0.0, 1.0])
LENGTH_A = {("C", "Si"): 1.87, ("N", "Si"): 1.74, ("C", "N"): 1.46, ("C", "H"): 1.09,
            ("H", "N"): 1.01, ("Al", "C"): 1.96, ("H", "O"): 0.97}
METHYL = ("C", ["H", "H", "H"])
SILYL = ("Si", [METHYL, METHYL, METHYL])


def grown(tree, at=(0.0, 0.0, 0.0), away=UP) -> list:
    """``[(element, position), ...]`` of ``(element, [branches])``, the branches in the
    tetrahedral directions around ``away``, staggered."""
    element, branches = tree if isinstance(tree, tuple) else (tree, [])
    out, turn = [(element, np.asarray(at, float))], rotation_onto(UP, np.asarray(away))
    for k, branch in enumerate(branches):
        along = turn @ rotation_about(UP, np.deg2rad(60 + 120 * k)) @ [8**0.5 / 3, 0, 1 / 3]
        length = LENGTH_A[tuple(sorted((element, branch[0])))]
        out += grown(branch, out[0][1] + length * along, along)
    return out


def as_atoms(tree) -> Atoms:
    symbols, x = zip(*grown(tree))
    return Atoms(symbols, x)


def trimethylsilyl() -> Atoms:
    """What both inhibitors leave on the oxygen of a silanol."""
    return as_atoms(SILYL)


def inhibitors() -> dict:
    """The whole molecules, the nitrogen that takes up the proton first, its free side
    down.  Two silyls on one nitrogen stand wide apart, at 128 degrees."""
    atoms = [("N", np.zeros(3))]
    for side in (-1, 1):
        out = np.array([side * np.sin(np.deg2rad(64)), 0.0, np.cos(np.deg2rad(64))])
        atoms += grown(SILYL, LENGTH_A["N", "Si"] * out, out)
    symbols, x = zip(*atoms, ("H", np.array([0.0, LENGTH_A["H", "N"], 0.0])))
    return {"DMATMS": as_atoms(("N", [SILYL, METHYL, METHYL])), "HMDS": Atoms(symbols, x)}


def precursors() -> dict:
    s = 2.17 / 3**0.5
    methyls = []
    for degrees in (0, 120, 240):
        out = rotation_about(UP, np.deg2rad(degrees)) @ np.array([1.0, 0, 0])
        methyls += grown(METHYL, 1.96 * out, out)
    symbols, x = zip(("Al", np.zeros(3)), *methyls)
    return {"TiCl4": Atoms("TiCl4", [[0, 0, 0], [s, s, s], [-s, -s, s], [-s, s, -s],
                                     [s, -s, -s]]), "Al(CH3)3": Atoms(symbols, x)}


def alumina_species() -> dict:
    """What a pulse of Al(CH3)3 leaves, on one hydroxyl or between two, and one of water
    where it takes the place of a methyl; with reaction energies so low that none leaves.
    The bridge comes about when a molecule on one hydroxyl meets a second, so only what
    it leaves has to find room, not a whole Al(CH3)3 above both."""
    metal, water = precursors()["Al(CH3)3"], as_atoms(("O", ["H", "H"]))
    up = (0, 0, 1)
    return {
        "Al(CH3)2": GCMCSpecies("Al(CH3)2", as_atoms(("Al", [METHYL, METHYL])), metal, -1.0),
        "AlCH3": GCMCSpecies("AlCH3", as_atoms(("Al", [METHYL])), None, -2.0, denticity=2,
                             axis=(8**0.5 / 3, 0, 1 / 3)),
        "OH": GCMCSpecies("OH", as_atoms(("O", ["H"])), water, -1.0, axis=up, intact_axis=up)}


def silanols(n: int, density_nm2: float = 4.1, disorder_A: float = 0.7,
             seed: int = 4) -> Atoms:
    """``n`` x ``n`` Si-O-H without order, in a cell that is not rectangular: each is
    moved from a regular place, sideways by up to ``disorder_A`` and less in height."""
    rng = np.random.default_rng(seed)
    side = (100.0 / density_nm2 / np.cos(np.deg2rad(10))) ** 0.5
    cell = np.array([[n * side, 0, 0], [n * side * np.sin(np.deg2rad(10)),
                                        n * side * np.cos(np.deg2rad(10)), 0], [0, 0, 28.0]])
    regular = np.array([[(i + 0.5) / n, (j + 0.5) / n, 0] for i in range(n) for j in range(n)])
    silicon = regular @ cell + [0, 0, 4.0]
    silicon += rng.uniform(-1, 1, silicon.shape) * [disorder_A, disorder_A, 0.3 * disorder_A]
    lean = np.column_stack([rng.normal(0, 0.12, (n * n, 2)), np.ones(n * n)])
    lean /= np.linalg.norm(lean, axis=1)[:, None]
    slab = Atoms(["Si"] * n**2 + ["O"] * n**2 + ["H"] * n**2,
                 np.vstack([silicon, silicon + [0, 0, 1.63], silicon + [0, 0, 1.63]
                            + 0.97 * lean]), cell=cell, pbc=(True, True, False))
    slab.set_constraint(FixAtoms(range(n * n)))
    return slab
