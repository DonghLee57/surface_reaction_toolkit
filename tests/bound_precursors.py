"""Precursors bound to an oxygen of a silica cluster, (HO)3Si-O-M, for the tests of
`reactions`, `networks` and `atoms`."""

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
SILANOL = ("Si", [("O", ["H"])] * 3)

TEMAZ = ("Zr", [("N", [ETHYL, METHYL])] * 3)
TMA = ("Al", [METHYL] * 2)
TITANIUM_ISOPROPOXIDE = ("Ti", [("O", [ISOPROPYL])] * 3)
N_CLUSTER = 8                       # O, Si and three O-H


def _grown(tree, symbols, bonds, parent=None) -> None:
    element, children = tree if isinstance(tree, tuple) else (tree, [])
    me = len(symbols)
    symbols.append(element)
    if parent is not None:
        bonds.append((parent, me))
    for child in children:
        _grown(child, symbols, bonds, me)


def bound(tree, *, inhibitor=False, roles=True) -> Atoms:
    """``tree`` on the oxygen, atom 0; the center is atom 8.  With ``inhibitor`` one
    hydroxyl of the cluster carries a methyl instead of its hydrogen."""
    cluster = ("Si", [("O", [METHYL]), *[("O", ["H"])] * 2]) if inhibitor else SILANOL
    symbols, bonds = ["O"], []
    _grown(cluster, symbols, bonds, 0)
    center = len(symbols)
    _grown(tree, symbols, bonds, 0)
    x = np.random.default_rng(1).normal(size=(len(symbols), 3))
    x[:, 2] = np.where(np.arange(len(symbols)) < center, -abs(x[:, 2]) - 1, abs(x[:, 2]) + 1)
    x[0] = 0.0
    made = embed_graph(3.0 * x, symbols, bonds, range(1, len(symbols)),
                       known_bonds=(), restarts=20)
    assert made.sound(), (tree[0], made.mismatched, made.closest_contact)
    atoms = Atoms(symbols, made.positions)
    atoms.set_constraint(FixAtoms([i for i in range(1, center) if symbols[i] != "C"]))
    if roles:
        ligands = connected_pieces(range(center + 1, len(symbols)), bonds)
        blocker = [2, *(i for i in range(3, center) if symbols[i] == "C")] if inhibitor else []
        blocker += [j for i, j in bonds if blocker and i == blocker[1] and j not in blocker]
        attach_roles(atoms, StructureRoles.from_atoms(
            {AtomRole.SUBSTRATE: sorted(set(range(center)) - set(blocker)),
             AtomRole.INHIBITOR: blocker, AtomRole.PRECURSOR: [center],
             AtomRole.LIGAND: [i for p in ligands for i in p]},
            groups={f"ligand{k + 1}": p for k, p in enumerate(ligands)}))
    return atoms
