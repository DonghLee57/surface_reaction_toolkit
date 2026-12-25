"""A direction to leave a minimum along, from the bonds a step makes and breaks.

A single-ended search -- ARTn's push, the dimer's first orientation -- starts
from one minimum and needs a direction.  A random one explores; a chemical
hypothesis aims: the pairs of atoms whose bond the step forms move toward each
other, the pairs whose bond it breaks move apart.  Summed and normalized, that
is the direction :func:`bond_change_direction` returns, per atom, in the shape
a single-ended search takes as its push.

``groups`` moves a whole fragment with one of its atoms -- a ligand with the
atom that bonds -- so the push translates the fragment instead of stretching
the bond inside it.

A bond is named by its two atoms, so the cell must be large enough that the
atoms of a step are different atoms.  In a cell so small that one atom
surrounds a site with several of its periodic images -- every hollow of a
2x2 fcc(100) cell has the same four neighbors -- a hop changes *which
image*, not which atom, and the bonds it forms and breaks are the same pairs.

It is a direction, not a path and not a saddle.  The search that follows
decides where the system goes; that it found the saddle of the hypothesized
step is checked afterwards, by descending from it to the two minima
(``verify``), not assumed.  For a 182-atom CpZr precursor on hydroxylated
SiO2, a dimer started along such a direction did not leave the reactant
basin: a large fragment translation is beyond what one push reaches, and a
double-ended path is the better start there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import ArrayLike

__all__ = ["bond_change_direction"]


def bond_change_direction(positions: ArrayLike, forming: Iterable[tuple] = (),
                          breaking: Iterable[tuple] = (), *,
                          cell: ArrayLike | None = None,
                          pbc: Sequence[bool] = (False, False, False),
                          groups: Mapping[int, Sequence[int]] | None = None) -> np.ndarray:
    """Unit direction ``(natoms, 3)`` that forms ``forming`` and breaks
    ``breaking``.

    Each pair ``(i, j)`` contributes its unit vector (nearest periodic image):
    ``i`` along it toward ``j`` and ``j`` back toward ``i`` for a bond formed,
    the reverse for one broken.  ``groups`` maps an atom to the indices that
    move with it (the atom itself included or not); an atom in no group moves
    alone.  Raises if no pair is given or the pushes cancel.
    """
    x = np.asarray(positions, float).reshape(-1, 3)
    n = len(x)
    groups = {int(k): sorted({int(k), *(int(i) for i in v)})
              for k, v in (groups or {}).items()}
    for members in groups.values():
        for i in members:
            if not 0 <= i < n:
                raise ValueError(f"group atom {i} is not in the structure")
    direction = np.zeros((n, 3))

    def push(i, j, sign):
        for k in (i, j):
            if not 0 <= k < n:
                raise ValueError(f"atom {k} is not in the structure")
        d = x[j] - x[i]
        if cell is not None:
            d = minimum_image(d[None, :], cell, pbc)[0]
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            raise ValueError(f"atoms {i} and {j} coincide")
        unit = d / length
        direction[groups.get(i, [i])] += sign * unit
        direction[groups.get(j, [j])] -= sign * unit

    pairs = [(tuple(p), 1.0) for p in forming] + [(tuple(p), -1.0) for p in breaking]
    if not pairs:
        raise ValueError("give at least one bond formed or broken")
    for (i, j), sign in pairs:
        push(int(i), int(j), sign)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError("the bond changes cancel: no net direction")
    return direction / norm
