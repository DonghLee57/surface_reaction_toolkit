"""Hydroxylated toy surfaces, and molecules made of tetrahedral branches."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from srxnkit.graphs import AtomRole, StructureRoles, attach_roles
from srxnkit.numerics import rotation_about, rotation_onto
from srxnkit.surfaces import find_groups
from srxnkit.surfaces.steric_fit import Body, Surroundings, anchors_of, random_turns

BOND = {"SiC": 1.87, "SiN": 1.74, "SiCl": 2.07, "SiH": 1.48, "NC": 1.46, "CC": 1.53,
        "CH": 1.09, "NH": 1.01, "AlC": 1.96, "TiCl": 2.17, "ZrN": 2.05}


def _length(a, b):
    return BOND.get(a + b) or BOND[b + a]


def branch(tree, at=(0.0, 0.0, 0.0), away=(0.0, 0.0, 1.0), spin_deg=60.0):
    """``(symbols, positions)`` of ``(element, [branches])``: the element at ``at``, its
    branches in the tetrahedral directions around ``away``, staggered."""
    element, children = tree if isinstance(tree, tuple) else (tree, [])
    symbols, x = [element], [np.asarray(at, float)]
    turn = rotation_onto(np.array([0.0, 0.0, 1.0]), np.asarray(away, float))
    for k, child in enumerate(children):
        spin = np.deg2rad(spin_deg + 120.0 * k)
        out = turn @ (rotation_about([0, 0, 1.0], spin) @ np.array([8**0.5 / 3, 0, 1 / 3]))
        head = child[0] if isinstance(child, tuple) else child
        more = branch(child, x[0] + _length(element, head) * out, out, spin_deg)
        symbols += more[0]
        x += more[1]
    return symbols, x


METHYL = ("C", ["H", "H", "H"])
SILYL = ("Si", [METHYL] * 3)
ISOPROPYL = ("C", [METHYL, METHYL, "H"])


def trimethylsilyl():
    """What each of the parents below leaves: silicon first, methyls up."""
    symbols, x = branch(SILYL)
    return Atoms(symbols, x)


def silyl_with(leaving):
    """Trimethylsilyl on ``"H"``, ``"Cl"``, or an amine ``[branch, branch]``, its nitrogen
    pyramidal, as when it takes up a proton; the atom silicon is to leave comes first."""
    if isinstance(leaving, str):
        symbols, x = branch(SILYL, (0, 0, _length("Si", leaving)))
        return Atoms([leaving, *symbols], [np.zeros(3), *x])
    return Atoms(*branch(("N", [SILYL, *leaving])))


def titanium_chloride():
    s = BOND["TiCl"] / 3**0.5
    return Atoms("TiCl4", [[0, 0, 0], [s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]])


def hydroxyls(n=4, spacing_A=5.0, *, cell=None, jitter_A=0.0, seed=0):
    """``n`` x ``n`` Si-O-H, the lowest layer held; moved sideways at random by up to
    ``jitter_A``, in ``cell`` (3x3) when given."""
    if cell is None:
        cell = np.diag([n * spacing_A, n * spacing_A, 30.0])
    fractions = np.array([[(i + 0.5) / n, (j + 0.5) / n, 0] for i in range(n)
                          for j in range(n)])
    x = fractions @ np.asarray(cell, float) + [0, 0, 5.0]
    x[:, :2] += np.random.default_rng(seed).uniform(-jitter_A, jitter_A, (n * n, 2))
    slab = Atoms(["Si"] * n**2 + ["O"] * n**2 + ["H"] * n**2,
                 np.vstack([x, x + [0, 0, 1.63], x + [0, 0, 2.6]]), cell=cell,
                 pbc=(True, True, False))
    slab.set_constraint(FixAtoms(range(n * n)))
    return slab


def covered(slab, sites, fragment=None, *, scale=0.8, seed=0):
    """``slab`` with ``fragment`` (trimethylsilyl) for the H of each hydroxyl of ``sites``,
    by number, where one of 24 orientations has room beside those before; with roles."""
    body, rng = Body.of(trimethylsilyl() if fragment is None else fragment), \
        np.random.default_rng(seed)
    parents = [g.parent for g in find_groups(slab, "O-H", side="both", operations=())]
    atoms, pieces = slab.copy(), 0
    for site in sites:
        group = next(g for g in find_groups(atoms, "O-H", side="both", operations=())
                     if g.parent == parents[site])
        anchor, = anchors_of(atoms, [group])
        x, there = atoms.get_positions(), np.ones(len(atoms), bool)
        there[list(anchor.leaving)] = False
        center = x[anchor.parent] + anchor.offset(atoms, body.symbols[body.binding[0]])
        poses = body.x @ (anchor.axis @ random_turns(rng, 24, 60.0)).transpose(0, 2, 1)
        clear = Surroundings(atoms.get_chemical_symbols(), atoms.cell[:], atoms.pbc).fits(
            body, poses, center, x, there, Surroundings.bonds_from(atoms, [anchor]), scale)
        if clear.any():
            atoms = atoms[there]
            atoms += Atoms(body.symbols, center + poses[clear.argmax()])
            pieces += 1
    n = len(body.symbols)
    first = len(atoms) - n * pieces
    groups = {f"inhibitor-{k + 1}": range(first + n * k, first + n * (k + 1))
              for k in range(pieces)}
    free = [(g.parent, g.terminal)
            for g in find_groups(atoms, "O-H", side="both", operations=())]
    groups |= {f"hydroxyl-{k + 1}": pair for k, pair in enumerate(free)}
    reactive = {i for pair in free for i in pair}
    attach_roles(atoms, StructureRoles.from_atoms(
        {AtomRole.SUBSTRATE: set(range(first)) - reactive, AtomRole.REACTIVE_GROUP: reactive,
         AtomRole.INHIBITOR: range(first, len(atoms))}, groups=groups))
    return atoms
