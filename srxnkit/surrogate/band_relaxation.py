"""A nudged elastic band relaxed on a surrogate, as far as the surrogate is known.

Algorithm:
    The band forces, the climbing image and FIRE are those of
    :mod:`srxnkit.paths.neb`; the energies and forces are the surrogate's, all images
    at once.  An image may move while it stays within ``reach_A`` of a structure that
    was evaluated, or gets no farther from the nearest one than it was at the start:
    the first images stand far from all data and may come back, not go out.  When a step
    would take an image farther, the band stops before it and names the image, for that
    is where the next evaluation says most.  The uncertainty is no substitute for this
    limit: a length scale that is too long makes the surrogate sure of what it has
    never seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..paths.neb import NEBSettings, band_forces
from ..saddles.objective import RigidProjector, max_atom_norm
from ..saddles.optimize import Fire

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .regression import SurrogateSurface

__all__ = ["SurrogateBand", "distances_to_known", "relax_band"]


@dataclass
class SurrogateBand:
    """A band on the surrogate: ``images`` with the ends, their energies (eV) and
    forces (eV/A), the ``tangents`` of the movable images, the climbing image (``None``
    before it switched on), the largest band force left, the steps made, and the image
    that reached the limit of what is known (``None`` if none did)."""

    images: list
    energies_eV: np.ndarray
    forces: np.ndarray
    tangents: list
    climbing_index: int | None
    fmax: float
    steps: int
    stopped_by: int | None

    @property
    def peak(self) -> int:
        """The highest movable image."""
        return 1 + int(np.argmax(self.energies_eV[1:-1]))


def distances_to_known(x: np.ndarray, known: np.ndarray) -> np.ndarray:
    """For each of ``(I, D)`` structures the largest move of an atom, A, from the
    nearest of ``(M, D)`` known ones."""
    gap = np.atleast_2d(x)[:, None, :] - np.atleast_2d(known)[None]
    moves = np.sqrt((gap.reshape(*gap.shape[:2], -1, 3) ** 2).sum(axis=3)).max(axis=2)
    return moves.min(axis=1)


def relax_band(surface: SurrogateSurface, images: Sequence[np.ndarray],
               settings: NEBSettings = NEBSettings(), *, reach_A: float = 0.5,
               fmax: float = 0.05, max_steps: int = 500,
               rigid: str = "none") -> SurrogateBand:
    """Relax ``images`` on ``surface``; the first and the last are held.

    Args:
        surface: a fitted surrogate.
        images: flat coordinates, A, the ends included.
        settings: spring, climbing and step cap, as for a band on the true surface.
        reach_A: how far from evaluated structures an image may go.
        fmax: the band force to stop at, eV/A.
        max_steps: the most steps.
        rigid: rigid motion to project out of the forces.
    """
    # the prior's forces come projected (``surrogate_saddle_search`` sees to it)
    projector = RigidProjector("none" if surface.coordinates.rigid_invariant else rigid)
    path = np.array([np.asarray(x, float).ravel() for x in images])
    known = np.array([o.x for o in surface.observations])
    allowed = np.maximum(distances_to_known(path, known), reach_A)
    fire = Fire(max_step=settings.max_step)
    climbing, stopped, step = None, None, 0
    energies, forces = _on(surface, path, projector)
    while True:
        effective, tangents = band_forces(path, energies, forces, settings.spring_eV_A2,
                                          climbing)
        worst = max(max_atom_norm(f) for f in effective)
        if settings.climb and climbing is None and worst < settings.climb_after_fmax:
            climbing = 1 + int(np.argmax(energies[1:-1]))
            fire.reset()
            continue
        if worst <= fmax or step >= max_steps:
            break
        moved = path.copy()
        moved[1:-1] = fire.step(path[1:-1].ravel(), np.concatenate(effective)).reshape(
            len(path) - 2, -1)
        over = distances_to_known(moved, known) - allowed
        if over.max() > 1.0e-9:
            stopped = int(np.argmax(over))
            break
        path, step = moved, step + 1
        energies, forces = _on(surface, path, projector)
        if climbing is not None:
            climbing = 1 + int(np.argmax(energies[1:-1]))
    return SurrogateBand(list(path), energies, forces, tangents, climbing, worst, step,
                         stopped)


def _on(surface, path, projector):
    energies, forces = surface.evaluate(path)
    if projector.kind != "none":
        forces = np.array([projector.project(f, x) for f, x in zip(forces, path)])
    return energies, forces
