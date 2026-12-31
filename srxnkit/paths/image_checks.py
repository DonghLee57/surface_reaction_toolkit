"""What images do to the atoms, whatever made them."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import bonded_neighbors, covalent_radius
from ..graphs.contacts import contact_distance
from ..graphs.elements import is_metal
from ..numerics import ordered_pairs
from ..numerics.accel import compiled, threads
from .ligand_ways import checked_ends

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["ImageReport", "image_report"]


@dataclass(frozen=True)
class ImageReport:
    """What images do to the atoms, between images as well as at them.

    ``finite`` -- no coordinate is NaN or infinite; the rest is ``nan`` when
    one is.  ``closest`` -- the nearest any two atoms come, bonded or not, over
    the sum of their covalent radii, and ``closest_pair``.

    ``through_metal`` -- the nearest an atom comes to a metal, over the sum
    of their covalent radii or their distance at an end, if less (1: no nearer
    than a bond), and ``through_pair``;
    ``contact`` -- the nearest any two atoms not bonded come, over the
    distance they should keep, and ``contact_pair``; ``stretch`` and
    ``squeeze`` -- the longest and shortest a kept bond gets, over the
    lengths it has at the ends, and ``stretch_bond``, ``squeeze_bond``;
    ``length`` -- the root mean square path of the mobile atoms, A."""

    through_metal: float
    through_pair: tuple
    contact: float
    contact_pair: tuple
    stretch: float
    stretch_bond: tuple
    squeeze: float
    squeeze_bond: tuple
    length: float
    closest: float
    closest_pair: tuple
    finite: bool = True

    def sound(self) -> bool:
        """No atom inside a metal, no two atoms through each other, no bond
        torn or crushed."""
        return (self.finite and self.through_metal > 0.85 and self.contact > 0.6
                and self.stretch < 1.25 and self.squeeze > 0.75)


def _nearest_along(d, step) -> tuple[np.ndarray, np.ndarray]:
    """How near each pair comes on the straight lines from ``d[k]`` to ``d[k] +
    step[k]``, and its distance at every ``k``."""
    if compiled() is not None:
        return compiled().nearest_along(d, step, threads())
    s = np.clip(-(d[:-1] * step).sum(-1) / np.maximum((step**2).sum(-1), 1e-12), 0, 1)
    nearest = np.linalg.norm(d[:-1] + s[..., None] * step, axis=-1).min(axis=0)
    return nearest, np.linalg.norm(d, axis=-1)


def image_report(images: np.ndarray, symbols: Sequence[str], bonds: Iterable,
                 bonds_final: Iterable | None = None, *, held: Iterable = (),
                 cell: ArrayLike | None = None,
                 pbc: Sequence[bool] = (False, False, False)) -> ImageReport:
    """Measure ``images``, ``(images, atoms, 3)``, ends included.  Between two
    images every atom is taken to move in a straight line, so that a crossing
    is seen even when no image falls on it."""
    x = np.asarray(images, float)
    if not np.isfinite(x).all():
        nan = float("nan")
        return ImageReport(nan, (), nan, (), nan, (), nan, (), nan, nan, (), False)
    _, _, mobile, image = checked_ends(x[0], x[-1], symbols, held, cell, pbc)
    first = ordered_pairs(bonds)
    last = first if bonds_final is None else ordered_pairs(bonds_final)
    shared, either = first & last, first | last
    moving = set(mobile)
    i, j = np.triu_indices(len(symbols), 1)
    some = np.array([p in moving or q in moving for p, q in zip(i.tolist(), j.tolist())],
                    bool)
    i, j = i[some], j[some]
    d = image(x[:, j] - x[:, i])
    step = image(d[1:] - d[:-1])
    nearest, r = _nearest_along(d, step)
    pairs = list(zip(i.tolist(), j.tolist()))
    metal = np.array([is_metal(symbols[p]) != is_metal(symbols[q]) for p, q in pairs])
    radius = np.array([covalent_radius(s) for s in symbols])
    kept = np.array([p in shared for p in pairs])
    # neighbors but one are held apart by their angle, not by contact
    near = bonded_neighbors(range(len(symbols)), either)
    loose = np.array([p not in either and not (near[p[0]] & near[p[1]]) for p in pairs])
    floor = np.array([contact_distance(symbols[p], symbols[q]) for p, q in pairs])
    floor = np.minimum(floor, np.minimum(r[0], r[-1]))

    def least(value, where):
        if not where.any():
            return float("inf"), ()
        k = int(np.flatnonzero(where)[np.argmin(value[where])])
        return float(value[k]), pairs[k]

    bond = np.minimum(radius[i] + radius[j], np.minimum(r[0], r[-1]))
    through = least(nearest / bond, metal)
    closest = least(nearest / (radius[i] + radius[j]), np.ones(len(pairs), bool))
    contact = least(nearest / floor, loose)
    longest = least(-r.max(axis=0) / np.maximum(r[0], r[-1]), kept)
    shortest = least(nearest / np.minimum(r[0], r[-1]), kept)
    path = np.linalg.norm(image(np.diff(x[:, mobile], axis=0)), axis=-1).sum(axis=0)
    return ImageReport(through[0], through[1], contact[0], contact[1],
                       -longest[0] if longest[1] else 1.0, longest[1],
                       shortest[0] if shortest[1] else 1.0, shortest[1],
                       float(np.sqrt((path**2).mean())) if len(path) else 0.0, *closest)
