"""Symmetry operations as data the other domains consume.

An operation is a Cartesian rotation ``R`` (3x3, proper or improper), a
Cartesian translation ``t`` and the permutation it induces on the atoms:
atom ``k`` at ``x_k`` goes to ``R x_k + t``, which is atom ``permutation[k]``
up to a lattice vector.  Everything downstream -- equivalent adsorption sites,
symmetry-distinct adsorbate configurations, the displacements a Hessian needs
-- uses only these three arrays, so whatever consumes symmetry takes
operations as input.  The groups themselves
are found by spglib (:mod:`.groups`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import reduced_lattice

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = [
    "SymmetryOperation",
    "atom_permutation",
    "from_atoms",
    "in_plane_lattice",
    "orbits",
    "stabilizer",
]


@dataclass(frozen=True, eq=False)
class SymmetryOperation:
    """A rotation and a translation, and where they take each atom."""

    rotation: np.ndarray          # (3, 3) Cartesian
    translation: np.ndarray       # (3,) Cartesian, A
    permutation: np.ndarray       # (N,) atom k -> atom permutation[k]

    def apply(self, positions: ArrayLike) -> np.ndarray:
        """``positions`` rotated, then translated."""
        return np.asarray(positions, float) @ self.rotation.T + self.translation

    @property
    def is_identity(self) -> bool:
        """Whether it neither turns the structure nor renumbers an atom."""
        return bool(np.allclose(self.rotation, np.eye(3))
                    and np.all(self.permutation == np.arange(self.permutation.size)))


def from_atoms(atoms: Atoms) -> tuple:
    """``(positions, cell, numbers)`` of an ASE ``Atoms``, or anything with
    those three accessors."""
    return (np.asarray(atoms.get_positions(), float),
            np.asarray(atoms.get_cell(), float),
            np.asarray(atoms.get_atomic_numbers(), int))


def atom_permutation(rotation: np.ndarray, translation: np.ndarray,
                     positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                     pbc: Sequence[bool] = (True, True, False),
                     tol_A: float = 0.05) -> np.ndarray | None:
    """The permutation an operation induces, or ``None`` if it is not one."""
    x = np.asarray(positions, float)
    y = x @ np.asarray(rotation, float).T + np.asarray(translation, float)
    # an atom that lands on another is a small vector off a lattice vector, and
    # for that rounding is enough; only a distance too long to matter comes out
    # longer than it is
    pbc = np.asarray(pbc, bool)
    c = reduced_lattice(cell, pbc)
    f = (y[:, None, :] - x[None, :, :]) @ np.linalg.inv(c)
    f[..., pbc] -= np.round(f[..., pbc])
    dist = np.linalg.norm(f @ c, axis=2)
    dist[np.asarray(numbers)[:, None] != np.asarray(numbers)[None, :]] = np.inf
    perm = dist.argmin(axis=1)
    if dist[np.arange(len(x)), perm].max() > tol_A or len(set(perm)) != len(x):
        return None
    return perm


def in_plane_lattice(cell: ArrayLike) -> np.ndarray:
    """The in-plane lattice of a slab cell as columns ``a1, a2`` (2x2); refuses a
    cell whose a1, a2 are not in the xy plane or whose a3 is not along z."""
    c = np.asarray(cell, float)
    if abs(c[0, 2]) > 1e-6 or abs(c[1, 2]) > 1e-6 or np.linalg.norm(c[2, :2]) > 1e-6:
        raise ValueError("a slab cell needs a1, a2 in the xy plane and a3 along z; "
                         "rotate the structure first")
    return np.array([c[0, :2], c[1, :2]]).T            # columns a1, a2


def orbits(operations: Iterable[SymmetryOperation], n: int) -> np.ndarray:
    """Orbit label of each of ``n`` objects under the permutations of
    ``operations`` (anything with a ``permutation``); labels are 0, 1, ...
    in order of first appearance."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for op in operations:
        for i, j in enumerate(op.permutation):
            a, b = find(i), find(int(j))
            if a != b:
                parent[max(a, b)] = min(a, b)
    roots = [find(i) for i in range(n)]
    relabel = {}
    return np.array([relabel.setdefault(r, len(relabel)) for r in roots])


def stabilizer(operations: Iterable[SymmetryOperation], index: int) -> list:
    """The operations that leave object ``index`` in place."""
    return [op for op in operations if int(op.permutation[index]) == index]
