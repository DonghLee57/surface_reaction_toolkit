"""Which atoms are near which, every periodic image counted."""

from __future__ import annotations

import numpy as np

from .checks import check_positions, check_settings
from .primitives import reduced_lattice

__all__ = ["neighbors_within", "spanning_cell"]


def spanning_cell(cell, pbc) -> np.ndarray:
    """``cell`` with each axis that is not periodic and has no length (a
    molecule's zero cell) replaced by a unit vector off the others, so that
    it can be inverted; a periodic axis is never changed."""
    cell = np.array(cell, float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("the cell must be three finite vectors")
    for k in range(3):
        if pbc[k] or np.linalg.norm(cell[k]) > 1e-8:
            continue
        others = cell[[m for m in range(3) if m != k]]
        _, _, vt = np.linalg.svd(np.vstack([others, np.zeros(3)]))
        cell[k] = vt[-1]
    if abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError("the cell's periodic axes do not span a lattice")
    return cell


def neighbors_within(positions, cutoff: float, *, cell=None, pbc=(False, False, False),
                     of=None) -> tuple:
    """``(i, j, shift)``: the pairs within ``cutoff``, of the atoms ``of``
    (indices; default: all) and any atom, each pair once.

    Atom ``j`` is at ``positions[j] + shift``, ``shift`` a lattice vector, as
    near ``positions[i]`` as ``cutoff`` or nearer.  Every periodic image
    counts: in a cell under twice the cutoff two atoms are a pair several
    times, and an atom is one with its own images.  That is what
    :func:`~.primitives.minimum_image`, the shortest image alone, leaves out.
    ``i`` is always in ``of``; of a pair with both atoms there, or of an atom
    and its image, one direction is given.  The cost follows the number of
    pairs, not its square of the atoms, and long vectors that span a small cell
    cost nothing more (:func:`~.primitives.reduced_lattice`).
    """
    from scipy.spatial import cKDTree
    check_settings(positive=dict(cutoff=cutoff))
    if not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    x = check_positions(positions, empty=True)
    pbc = np.broadcast_to(np.asarray(pbc, bool), 3)
    if pbc.any() and cell is None:
        raise ValueError("a periodic structure needs its cell")
    of = np.arange(len(x)) if of is None else np.array(sorted(set(of)), int)
    if len(of) and not 0 <= of[0] <= of[-1] < len(x):
        raise ValueError(f"the atoms to look around must be of the {len(x)} atoms given")
    if not len(of):
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    cell = reduced_lattice(spanning_cell(np.eye(3) if cell is None else cell, pbc), pbc)
    inverse = np.linalg.inv(cell)
    height = 1.0 / np.linalg.norm(inverse, axis=0)
    spread = np.ptp(x @ inverse, axis=0)
    counts = np.where(pbc, np.ceil(cutoff / height + spread).astype(int), 0)
    steps = np.array([np.array(k) - counts for k in np.ndindex(*(2 * counts + 1))])
    low, high = x[of].min(axis=0) - cutoff, x[of].max(axis=0) + cutoff
    images = (x[None] + (steps @ cell)[:, None]).reshape(-1, 3)
    inside = np.flatnonzero(((images >= low) & (images <= high)).all(axis=1))
    found = cKDTree(images[inside]).query_ball_point(x[of], cutoff)
    i = np.repeat(of, [len(f) for f in found])
    which = inside[np.concatenate(found).astype(int)]
    j, step = which % len(x), steps[which // len(x)]
    forward = np.array([tuple(s) > (0, 0, 0) for s in step], bool)
    looked = np.zeros(len(x), bool)
    looked[of] = True
    # an atom finds itself, unmoved, and that is no pair: not forward either
    once = np.where(looked[j], np.where(i == j, forward, i < j), True)
    return i[once], j[once], (step @ cell)[once]
