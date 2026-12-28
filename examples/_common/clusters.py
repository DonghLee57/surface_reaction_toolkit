"""Precursors on an oxygen of a silica cluster, built from their bonds alone."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from srxnkit.geometry import embed_graph
from srxnkit.graphs import AtomRole, StructureRoles, attach_roles
from srxnkit.graphs.bonds import connected_pieces

METHYL = ("C", ["H", "H", "H"])
ETHYL = ("C", [METHYL, "H", "H"])
ISOPROPYL = ("C", [METHYL, METHYL, "H"])
#: (HO)3Si-, below the oxygen that holds the center
CLUSTER = ("Si", [("O", ["H"])] * 3)
#: (HO)2Al-, the same on alumina
ALUMINA = ("Al", [("O", ["H"])] * 2)


def grown(tree, symbols: list, bonds: list, parent: int | None = None) -> None:
    """The atoms and bonds of ``tree`` behind those there are."""
    element, children = tree if isinstance(tree, tuple) else (tree, [])
    me = len(symbols)
    symbols.append(element)
    if parent is not None:
        bonds.append((parent, me))
    for child in children:
        grown(child, symbols, bonds, me)


def free_molecule(tree) -> Atoms:
    """``tree`` alone, from its bonds."""
    symbols, bonds = [], []
    grown(tree, symbols, bonds)
    x = 2.0 * np.random.default_rng(1).normal(size=(len(symbols), 3))
    return Atoms(symbols, embed_graph(x, symbols, bonds, range(len(x)), known_bonds=(),
                                      restarts=20).positions)


def on_silica(tree, cluster=CLUSTER) -> Atoms:
    """``tree`` on the oxygen of the cluster, atom 0, from its bonds alone, with roles."""
    symbols, bonds = ["O"], []
    grown(cluster, symbols, bonds, 0)
    center = len(symbols)
    grown(tree, symbols, bonds, 0)
    x = 3.0 * np.random.default_rng(1).normal(size=(len(symbols), 3))
    x[:, 2] = np.where(np.arange(len(x)) < center, -1, 1) * (abs(x[:, 2]) + 3.0)
    x[0] = 0.0
    made = embed_graph(x, symbols, bonds, range(1, len(x)), known_bonds=(), restarts=20)
    atoms = Atoms(symbols, made.positions)
    atoms.set_constraint(FixAtoms(range(1, center)))
    ligands = connected_pieces(range(center + 1, len(x)), bonds)
    return attach_roles(atoms, StructureRoles.from_atoms(
        {AtomRole.SUBSTRATE: range(center), AtomRole.PRECURSOR: [center],
         AtomRole.LIGAND: range(center + 1, len(x))},
        groups={f"ligand{k + 1}": p for k, p in enumerate(ligands)}, frozen=range(1, center)))
