"""Pairs of structures whose ligands cross their metal when interpolated.

The molecules in ``structures/`` were built from their bond graphs alone
(:func:`srxnkit.geometry.embed_graph` from random positions) and relaxed with
an interatomic potential.  The second end of each case is made here from the
first, so what the right path is, is known: where the molecule only turned,
no ligand moves relative to the metal at all.

``shuffled`` renumbers the second end within the bond graph -- which of the
equal ligands is first, which hydrogen of a methyl -- as it comes out when the
two ends are built or relaxed separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.contacts import contact_distance
from srxnkit.numerics import rotation_about

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Case:
    """``bonds`` in the numbering of ``initial``, ``bonds_final`` in that of
    ``final``; ``renumber`` -- whether the numbering of the final end is an
    accident, or says which ligand goes where (which hydrogen of a methyl is
    which never means anything)."""

    name: str
    question: str
    initial: Atoms
    final: Atoms
    bonds: frozenset
    bonds_final: frozenset
    renumber: bool = True
    held: tuple = ()
    keep: tuple = field(default=())


def molecule(name):
    """The structure and its graph.  The carbon between the two nitrogens of
    an amidinate is near its metal but not bound to it."""
    atoms = read(HERE / "structures" / f"{name}.xyz")
    symbols = atoms.get_chemical_symbols()
    bonds = {(min(b), max(b)) for b in molecule_bonds(atoms)}
    if name == "co_amidinate_2":
        bonds = {b for b in bonds if {symbols[i] for i in b} != {"Co", "C"}}
    return atoms, frozenset(bonds)


def turned(atoms, axis, degrees, center=0):
    out = atoms.copy()
    r = rotation_about(axis, np.deg2rad(degrees))
    c = atoms.positions[center]
    out.positions = (atoms.positions - c) @ r.T + c
    return out


def shuffled(atoms, bonds, seed, fixed=(0,)):
    """``(atoms, bonds)`` with the atoms of each element, ``fixed`` apart,
    called by each other's numbers at random."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(atoms))
    symbols = np.array(atoms.get_chemical_symbols())
    for element in sorted(set(symbols)):
        some = [i for i in np.flatnonzero(symbols == element) if i not in fixed]
        order[some] = rng.permutation(some)
    back = np.argsort(order)
    return atoms[order], frozenset((min(p, q), max(p, q)) for p, q in
                                   ((int(back[i]), int(back[j])) for i, j in bonds))


def ligand_of(atoms, bonds, donor, metal=0):
    """The atoms reached from ``donor`` without passing ``metal``."""
    out, stack = {donor}, [donor]
    while stack:
        i = stack.pop()
        for b in bonds:
            if i in b:
                j = b[0] if b[1] == i else b[1]
                if j != metal and j not in out:
                    out.add(j)
                    stack.append(j)
    return sorted(out)


def _turned_case(name, axis, degrees, question, seed=1):
    atoms, bonds = molecule(name)
    final, bonds_final = shuffled(turned(atoms, axis, degrees), bonds, seed)
    return Case(f"{name}, turned", question, atoms, final, bonds, bonds_final)


def exchanged():
    atoms, bonds = molecule("ti_nme2_4")
    donors = [b[1] for b in sorted(bonds) if b[0] == 0]
    one, two = (ligand_of(atoms, bonds, d) for d in donors[:2])
    final = atoms.copy()
    final.positions[one], final.positions[two] = (
        atoms.positions[two].copy(), atoms.positions[one].copy())
    return Case("ti_nme2_4, two ligands exchanged",
                "asked for: two amides trade places, without meeting",
                atoms, final, bonds, bonds, renumber=False)


def mirrored():
    atoms, bonds = molecule("al_acac_3")
    final = atoms.copy()
    final.positions[:, 2] = 2 * atoms.positions[0, 2] - atoms.positions[:, 2]
    final, bonds_final = shuffled(final, bonds, 3)
    return Case("al_acac_3, to its mirror image",
                "three chelates twist past each other, no Al-O bond opened",
                atoms, final, bonds, bonds_final)


def amide_released(far_side=True):
    """Ti(NMe2)4 beside a silanol -> Ti(NMe2)3-O-Si and HNMe2, which ends on
    the far side of the titanium: its straight way is through it."""
    from srxnkit.geometry import reaction_pairs
    ti, bonds = molecule("ti_nme2_4")
    # Si(OH)4 stands for the surface; all of it but one OH is held
    corners = np.array([[0, 0, 1.0], [0.943, 0, -0.333], [-0.471, 0.816, -0.333],
                        [-0.471, -0.816, -0.333]])
    x, symbols = [np.zeros(3)], ["Si"]
    silica = []
    for k, c in enumerate(corners):
        side = np.cross(c, corners[(k + 1) % 4])
        x += [1.63 * c, 1.63 * c + 0.3 * c + 0.92 * side / np.linalg.norm(side)]
        symbols += ["O", "H"]
        silica += [(0, 2 * k + 1), (2 * k + 1, 2 * k + 2)]
    n = len(x)
    both = Atoms(symbols, np.array(x)) + ti
    both.positions[n:] += np.array([0, 0, 7.0]) - ti.positions[0]
    graph = set(silica) | {(i + n, j + n) for i, j in bonds}
    donor = min(j for i, j in graph if i == n)
    broken, formed = [(1, 2), (n, donor)], [(1, n), (2, donor)]
    held = tuple(i for i in range(n) if i not in (1, 2))
    pair = reaction_pairs(both.positions, both.get_chemical_symbols(), graph, broken,
                          formed, held, starts=12)[0]
    after = frozenset((graph - set(broken)) | set(formed))
    initial, final = both.copy(), both.copy()
    initial.positions, final.positions = pair.reactant.positions, pair.product.positions
    amine = ligand_of(both, after, donor, metal=n)
    out = final.positions[n] - final.positions[1]
    x = final.positions
    x[amine] -= x[amine].mean(axis=0) - x[n]
    # out along the Ti-O axis until it touches nothing
    rest = [i for i in range(len(both)) if i not in amine]
    s = both.get_chemical_symbols()
    floor = np.array([[contact_distance(s[i], s[j]) for j in rest] for i in amine])
    for _ in range(100):
        x[amine] += 0.1 * out / np.linalg.norm(out)
        if (np.linalg.norm(x[rest] - x[amine][:, None], axis=-1) > floor).all():
            break
    fixed = tuple(range(n + 1)) + tuple(amine)
    final, bonds_final = shuffled(final, after, 5, fixed=fixed)
    return Case("ti_nme2_4 on a silanol, amine released",
                "the amide takes the proton and leaves past the titanium",
                initial, final, frozenset(graph), bonds_final, held=held,
                keep=(1, 2, *amine))


def cases():
    return [
        _turned_case("ti_nme2_4", (1, 1, 0), 100, "four equal amides"),
        _turned_case("mo_ntbu2_nme2_2", (1, 0, 1), 180, "two imides, two amides"),
        _turned_case("zr_cp_nme2_3", (0, 1, 1), 160, "a ring bound by five atoms"),
        _turned_case("co_amidinate_2", (1, 0, 0), 180, "two four-ring chelates"),
        _turned_case("al_acac_3", (0, 1, 0), 140, "three chelates, a chiral center"),
        exchanged(),
        mirrored(),
        amide_released(),
    ]
