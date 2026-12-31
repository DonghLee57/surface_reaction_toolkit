"""Descriptors of a transition from its two ends, and a saddle put together from learned numbers.

None of them changes when the pair is turned, moved, or numbered in another way (the atoms of
both ends in one order).  They describe the atoms that move, those they touch, and how crowded the
middle of the straight way is, where an atom has to pass between others.

A saddle is described by two numbers: ``progress``, how far along the straight way it is, and
``lift_A``, how much farther from the surface the moving atoms are than on that way.
:func:`guessed_saddle` builds a structure from them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.data import covalent_radii

from ..numerics import minimum_image

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["DESCRIPTORS", "guessed_saddle", "saddle_place", "transition_descriptors"]

MOVED_A = 0.7
_TOUCHING = 1.25
_NEAR = 4
DESCRIPTORS = ("n_moving", "jump_A", "radius_moving", "radius_near_initial", "radius_near_final",
               "touching_initial", "touching_final", "touching_middle", "neighbors_near_initial",
               "neighbors_near_final", "closest_middle", "second_closest_middle",
               *(f"change_of_inverse_distance_{k + 1}" for k in range(_NEAR)))


def _way(initial: Atoms, final: Atoms) -> np.ndarray:
    if list(initial.numbers) != list(final.numbers):
        raise ValueError("the atoms of both ends are not in one order")
    return minimum_image(final.positions - initial.positions, initial.cell[:], initial.pbc)


def _moving(way: np.ndarray) -> np.ndarray:
    far = np.linalg.norm(way, axis=1)
    return np.flatnonzero(far > min(MOVED_A, 0.99 * far.max()))


def _ratios(atoms: Atoms, x: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Distances from ``chosen`` to every atom over the sum of radii; infinite to itself."""
    d = (x[chosen][:, None] - x[None]).reshape(-1, 3)
    d = np.linalg.norm(minimum_image(d, atoms.cell[:], atoms.pbc), axis=1)
    radii = covalent_radii[atoms.numbers]
    out = d.reshape(len(chosen), -1) / (radii[chosen][:, None] + radii[None])
    out[np.arange(len(chosen)), chosen] = np.inf
    return out


def transition_descriptors(initial: Atoms, final: Atoms) -> np.ndarray:
    """The numbers named in :data:`DESCRIPTORS`; the reaction energy is not among them."""
    way = _way(initial, final)
    moving, radii = _moving(way), covalent_radii[initial.numbers]
    out = {"n_moving": len(moving), "jump_A": np.linalg.norm(way[moving], axis=1).mean(),
           "radius_moving": radii[moving].mean()}
    everyone, inverse = np.arange(len(initial)), {}
    for name, part in (("initial", 0.0), ("middle", 0.5), ("final", 1.0)):
        x = initial.positions + part * way
        ratio = _ratios(initial, x, moving)
        touching = ratio < _TOUCHING
        out[f"touching_{name}"] = touching.sum(axis=1).mean()
        if name == "middle":
            closest = np.sort(ratio.ravel())
            out["closest_middle"], out["second_closest_middle"] = closest[:2]
            continue
        near = np.argsort(ratio, axis=1)[:, :_NEAR - 1]
        out[f"radius_near_{name}"] = radii[near].mean()
        all_touching = (_ratios(initial, x, everyone) < _TOUCHING).sum(axis=1)
        out[f"neighbors_near_{name}"] = all_touching[near].mean()
        inverse[name] = 1.0 / ratio
    change = np.sort((inverse["final"] - inverse["initial"]).ravel())
    # the strongest contacts that break and that form
    ends = np.concatenate([change[:_NEAR // 2], change[-(_NEAR // 2):]])
    out.update({f"change_of_inverse_distance_{k + 1}": v for k, v in enumerate(ends)})
    return np.array([float(out[name]) for name in DESCRIPTORS])


def saddle_place(initial: Atoms, saddle: Atoms, final: Atoms) -> tuple[float, float]:
    """``(progress, lift_A)`` of ``saddle`` between its two ends."""
    way = _way(initial, final)
    moving = _moving(way)
    off = _way(initial, saddle)[moving]
    flat, jump = off[:, :2], way[moving][:, :2]
    along = (flat * jump).sum() / max((jump * jump).sum(), 1e-12)
    if (jump * jump).sum() < 0.01:                     # straight up or down
        along = (off * way[moving]).sum() / (way[moving] ** 2).sum()
    progress = float(np.clip(along, 0.0, 1.0))
    return progress, float((off - progress * way[moving])[:, 2].mean())


def guessed_saddle(initial: Atoms, final: Atoms, progress: float = 0.5,
                   lift_A: float = 0.0) -> Atoms:
    """The structure at ``progress`` of the straight way, its moving atoms ``lift_A`` higher."""
    way = _way(initial, final)
    out = initial.copy()
    out.positions += float(np.clip(progress, 0.05, 0.95)) * way
    out.positions[_moving(way), 2] += lift_A
    return out
