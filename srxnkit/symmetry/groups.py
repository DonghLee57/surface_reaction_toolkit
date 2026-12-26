"""The symmetry groups of crystals and slabs, found by spglib.

spglib is the one symmetry engine of the library: every space group of a
three-dimensional crystal and every layer group of a slab comes from it, and
this module only turns its output into the operations the rest of the
library consumes (:class:`.operations.SymmetryOperation`: a Cartesian
rotation, a Cartesian translation and the atom permutation it induces) and
into the point group and primitive lattice a band-structure path needs
(:class:`CrystalSymmetry`).

Two groups, for the two kinds of structure:

* :func:`crystal_operations` -- a **3D periodic** crystal or a defect
  supercell: ``spglib.get_symmetry``.
* :func:`layer_group` -- a **slab**, periodic in-plane and finite along z:
  ``spglib.get_layergroup`` with z aperiodic.  It splits in two.
  :func:`layer_operations` keeps the normal (``z -> z``): only these map the
  surface being studied onto itself, since a mirror through the midplane is a
  symmetry of a symmetric slab but sends the top surface to the bottom.
  :func:`face_exchange_operations` sends one face onto the other: inversion
  through the slab center, a midplane mirror, a two-fold axis in the plane,
  a four-fold rotoinversion (a zincblende (001) slab, whose faces no
  inversion relates).

Operations are those of the cell as given, so a supercell carries the
translations of the lattice inside it as well.  The identity is first.

Tolerances are in Angstrom and absolute, as spglib's ``symprec`` is: a
structure relaxed with an MLIP is symmetric to the force tolerance it was
relaxed to, and a symmetry found at a tolerance looser than that
displacement is one the calculation does not have.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_cell, check_positions, check_settings
from .operations import (
    SymmetryOperation,
    atom_permutation,
    from_atoms,
    in_plane_lattice,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = [
    "CrystalSymmetry",
    "crystal_operations",
    "crystal_symmetry",
    "face_exchange_operations",
    "layer_group",
    "layer_operations",
    "surface_operations",
]


def _checked(cell, positions, numbers, tol_A):
    """What goes to spglib: coordinates that are not finite end the process
    there, with no exception to catch."""
    check_settings(positive=dict(tol_A=tol_A))
    numbers = np.asarray(numbers, int)
    c = check_cell(cell)
    return c, check_positions(positions, len(numbers)) @ np.linalg.inv(c), numbers


def _call(name: str, *args, **kwargs):
    """``spglib.<name>(...)`` with spglib's own error handling (an exception,
    not a ``None`` and a deprecation warning), switched on for this call only
    so that phonopy, pymatgen or anything else sharing the process keeps the
    behavior it expects.  A failure is a ``ValueError`` naming spglib's
    reason."""
    import spglib
    import spglib.error as errors
    old = errors.OLD_ERROR_HANDLING
    errors.OLD_ERROR_HANDLING = False
    try:
        return getattr(spglib, name)(*args, **kwargs)
    except errors.SpglibError as exc:
        raise ValueError(f"spglib {name}: {exc}") from exc
    finally:
        errors.OLD_ERROR_HANDLING = old


def _cartesian(cell, rotation_f, translation_f):
    """``x = c^T f`` (columns) gives ``R = c^T R_f c^-T`` and ``t = c^T t_f``."""
    c = np.asarray(cell, float)
    return c.T @ np.asarray(rotation_f, float) @ np.linalg.inv(c.T), c.T @ translation_f


def _space_group(cell, positions, numbers, tol_A: float):
    """``(rotations, translations)`` of a 3D crystal, fractional in ``cell``."""
    sym = _call("get_symmetry", _checked(cell, positions, numbers, tol_A), symprec=tol_A)
    return np.asarray(sym["rotations"]), np.asarray(sym["translations"], float)


def _layer_group(cell, positions, numbers, tol_A: float):
    """``(rotations, translations)`` of a slab, fractional in ``cell``."""
    in_plane_lattice(cell)
    data = _call("get_layergroup", _checked(cell, positions, numbers, tol_A),
                 aperiodic_dir=2, symprec=tol_A)
    return np.asarray(data.rotations), np.asarray(data.translations, float)


def crystal_operations(positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                       tol_A: float = 0.01) -> list:
    """Space-group operations of a 3D periodic structure."""
    x = np.asarray(positions, float)
    c = np.asarray(cell, float)
    ops = []
    for r_f, t_f in zip(*_space_group(c, x, numbers, tol_A)):
        rot, t = _cartesian(c, r_f, t_f)
        perm = atom_permutation(rot, t, x, c, numbers, pbc=(True, True, True),
                                tol_A=max(5 * tol_A, 0.02))
        if perm is not None:
            ops.append(SymmetryOperation(rot, t, perm))
    ops.sort(key=lambda o: not o.is_identity)
    return ops


def layer_group(positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                tol_A: float = 0.05) -> list:
    """Every operation of a slab, those that keep z and those that flip it.

    spglib's translation along the aperiodic axis is a fraction of the whole
    cell, vacuum included; it is moved by a whole cell vector where needed so
    that the slab maps onto itself and not onto its periodic image.
    """
    x = np.asarray(positions, float)
    c = check_cell(cell)
    inv = np.linalg.inv(c)
    numbers = np.asarray(numbers, int)
    ops = []
    for r_f, t_f in zip(*_layer_group(c, x, numbers, tol_A)):
        rot, t = _cartesian(c, r_f, t_f)
        anywhere = atom_permutation(rot, t, x, c, numbers, pbc=(True, True, True),
                                    tol_A=tol_A)
        if anywhere is None:
            continue
        shift = (x[anywhere[0]] - (rot @ x[0] + t)) @ inv
        t = t + round(float(shift[2])) * c[2]
        perm = atom_permutation(rot, t, x, c, numbers, pbc=(True, True, False),
                                tol_A=tol_A)
        if perm is not None:
            ops.append(SymmetryOperation(rot, t, perm))
    ops.sort(key=lambda o: not o.is_identity)
    return ops


def layer_operations(positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                     tol_A: float = 0.05) -> list:
    """Operations of a slab that keep the surface normal (``z -> z``)."""
    return [op for op in layer_group(positions, cell, numbers, tol_A)
            if op.rotation[2, 2] > 0.5]


def face_exchange_operations(positions: ArrayLike, cell: ArrayLike, numbers: ArrayLike,
                             tol_A: float = 0.05, first_only: bool = False) -> list:
    """Operations of a slab that send its top face onto its bottom face; the
    faces are equivalent exactly when there is one."""
    ops = [op for op in layer_group(positions, cell, numbers, tol_A)
           if op.rotation[2, 2] < -0.5]
    return ops[:1] if first_only else ops


def surface_operations(slab: Atoms, tol_A: float = 0.05) -> list:
    """:func:`layer_operations` of an ASE slab."""
    return layer_operations(*from_atoms(slab), tol_A=tol_A)


# --------------------------------------------------------------------------
# the point group and the primitive lattice


@dataclass
class CrystalSymmetry:
    """The primitive lattice and the point group of a structure.

    ``primitive`` -- rows, Cartesian (A), a reduced basis of the translation
    lattice (for a slab: the two in-plane vectors and the cell's third);
    ``rotations`` -- the point group, Cartesian 3x3 (for a slab including
    those that flip z); ``dimension`` -- 3 or 2; ``n_translations`` -- how many
    lattice points the given cell holds (1 for a primitive cell).
    """

    primitive: np.ndarray
    rotations: list
    dimension: int
    n_translations: int
    cell: np.ndarray


def hnf_basis(rows: ArrayLike) -> np.ndarray:
    """A basis of the integer lattice generated by ``rows`` (integer rows)."""
    m = [list(map(int, r)) for r in rows]
    n = len(m[0])
    basis, col = [], 0
    rows_ = [r[:] for r in m if any(r)]
    while rows_ and col < n:
        nz = [r for r in rows_ if r[col] != 0]
        if not nz:
            col += 1
            continue
        while len([r for r in rows_ if r[col] != 0]) > 1:
            nz = sorted([r for r in rows_ if r[col] != 0], key=lambda r: abs(r[col]))
            pivot = nz[0]
            for r in nz[1:]:
                q = r[col] // pivot[col]
                for k in range(n):
                    r[k] -= q * pivot[k]
            rows_ = [r for r in rows_ if any(r)]
        pivot = next(r for r in rows_ if r[col] != 0)
        basis.append(pivot[:])
        rows_ = [r for r in rows_ if r is not pivot]
        col += 1
    return np.array(basis, int)


def reduce_basis(basis: np.ndarray) -> np.ndarray:
    """A short, nearly orthogonal basis of the lattice spanned by ``basis``
    (rows): pairwise and triple Gauss reductions until nothing shortens."""
    import itertools
    b = np.array(basis, float)
    n = len(b)
    for _ in range(200):
        changed = False
        b = b[np.argsort(np.linalg.norm(b, axis=1))]
        for i, j in itertools.permutations(range(n), 2):
            mu = round(float(b[i] @ b[j] / (b[j] @ b[j])))
            if mu:
                new = b[i] - mu * b[j]
                if np.linalg.norm(new) < np.linalg.norm(b[i]) - 1e-9:
                    b[i], changed = new, True
        if n == 3:
            for i in range(3):
                j, k = [x for x in range(3) if x != i]
                for s, t in itertools.product((-1, 1), repeat=2):
                    new = b[i] + s * b[j] + t * b[k]
                    if np.linalg.norm(new) < np.linalg.norm(b[i]) - 1e-9:
                        b[i], changed = new, True
        if not changed:
            break
    if np.linalg.det(b[:3] if n == 3 else np.c_[b, [0, 0]][:, :2]) < 0:
        b[-1] = -b[-1]
    return b


def crystal_symmetry(cell: ArrayLike, positions: ArrayLike, numbers: ArrayLike,
                     pbc: Sequence[bool] = (True, True, True),
                     tol_A: float = 0.01) -> CrystalSymmetry:
    """Primitive lattice and point group of a bulk crystal (``pbc`` all true)
    or a slab (``pbc = (True, True, False)``, ``a1, a2`` in the xy plane).

    The operations are spglib's space group or layer group of the cell as
    given; those with the identity rotation are its pure translations, whose
    lattice (integer Hermite normal form, then a reduced basis) is the
    primitive one, and the distinct rotations are the point group.
    """
    cell = np.asarray(cell, float)
    pbc = tuple(bool(p) for p in pbc)
    if pbc == (True, True, True):
        dim = 3
        rotations_f, translations_f = _space_group(cell, positions, numbers, tol_A)
    elif pbc == (True, True, False):
        dim = 2
        if abs(cell[0, 2]) > 1e-6 or abs(cell[1, 2]) > 1e-6:
            raise ValueError("a slab needs a1 and a2 in the xy plane")
        rotations_f, translations_f = _layer_group(cell, positions, numbers, tol_A)
    else:
        raise ValueError("pbc must be (True, True, True) or (True, True, False)")

    identity = np.eye(3, dtype=int)
    trans = []
    for r_f, t_f in zip(rotations_f, translations_f):
        if not np.array_equal(r_f, identity):
            continue
        t = np.asarray(t_f, float)[:dim] % 1.0
        t[np.abs(t - 1.0) < 1e-6] = 0.0
        if np.linalg.norm(t @ cell[:dim, :dim] if dim == 2 else t @ cell) > tol_A:
            trans.append(t)
    denominators = 1
    for t in trans:
        for v in t:
            for q in range(1, 49):
                if abs(v * q - round(v * q)) < 1e-4:
                    denominators = math.lcm(denominators, q)
                    break
    gens = [list(denominators * np.eye(dim, dtype=int)[i]) for i in range(dim)]
    gens += [[int(round(v * denominators)) for v in t] for t in trans]
    hnf = hnf_basis(gens) / denominators
    prim = reduce_basis(hnf @ cell[:dim, :])
    if dim == 2:
        prim = np.vstack([prim, cell[2]])
        area = abs(np.linalg.det(cell[:2, :2])) / abs(np.linalg.det(prim[:2, :2]))
        n_translations = int(round(area))
    else:
        n_translations = int(round(abs(np.linalg.det(cell)) / abs(np.linalg.det(prim))))

    rotations = []
    for r_f in rotations_f:
        r, _ = _cartesian(cell, r_f, np.zeros(3))
        if not any(np.allclose(r, s, atol=1e-6) for s in rotations):
            rotations.append(r)
    return CrystalSymmetry(primitive=np.asarray(prim, float), rotations=rotations,
                           dimension=dim, n_translations=n_translations, cell=cell)
