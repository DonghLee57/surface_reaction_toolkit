"""Refusals of input no calculation can be made of.

A coordinate that is not a number passes through NumPy in silence, comes out
of a comparison as "no bond" or "converged", and takes the whole process down
inside a compiled library.  So the functions a caller hands coordinates, a
cell or settings to ask here first, and say what is wrong by name.
"""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import ArrayLike

__all__ = ["check_cell", "check_positions", "check_settings", "settings_from"]


def check_positions(positions: ArrayLike, n_atoms: int | None = None, *,
                    empty: bool = False, what: str = "the positions") -> np.ndarray:
    """``positions`` as a finite array ``(atoms, 3)``.  ``n_atoms`` -- how many
    the symbols or numbers beside them describe; ``empty`` -- whether no atom
    at all is a sensible question."""
    x = np.asarray(positions, float)
    if x.size == 0:
        x = x.reshape(0, 3)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"{what} must be (atoms, 3), not {x.shape}")
    if n_atoms is not None and len(x) != n_atoms:
        raise ValueError(f"{what} are of {len(x)} atoms, their elements of {n_atoms}: "
                         "one entry per atom")
    if not len(x) and not empty:
        raise ValueError(f"{what} hold no atom")
    if not np.isfinite(x).all():
        bad = np.flatnonzero(~np.isfinite(x).all(axis=1)).tolist()
        raise ValueError(f"{what} of atoms {bad[:6]} are not finite")
    return x


def check_cell(cell: ArrayLike, pbc: Sequence[bool] = (True, True, True)) -> np.ndarray:
    """``cell`` as a finite array whose periodic vectors span a lattice."""
    c = np.asarray(cell, float)
    if not np.isfinite(c).all():
        raise ValueError("the cell is not finite")
    along = c[np.asarray(pbc, bool)]
    length = np.linalg.norm(along, axis=1)
    if len(along) and (length.min() < 1e-9 or
                       np.linalg.svd(along / length[:, None], compute_uv=False)[-1] < 1e-6):
        raise ValueError("the periodic vectors of the cell do not span a lattice")
    return c


def check_settings(positive: dict | None = None, not_negative: dict | None = None) -> None:
    """Refuse a setting that is not a number, or on the wrong side of zero."""
    for name, value in (positive or {}).items():
        if not value > 0:
            raise ValueError(f"{name} must be positive, not {value!r}")
    for name, value in (not_negative or {}).items():
        if not value >= 0:
            raise ValueError(f"{name} must not be negative, not {value!r}")


def settings_from(kind: type, options: Any, given: dict) -> object:
    """The record of ``kind`` to use: ``options`` if there is one, or one of
    the keywords ``given``.  A keyword that is not at its default beside
    ``options`` is refused: which of the two was meant is not known."""
    if options is None:
        return kind(**given)
    if not isinstance(options, kind):
        raise TypeError(f"options must be a {kind.__name__}, not {type(options).__name__}")
    default = {f.name: f.default for f in fields(kind)}
    both = [n for n, v in given.items() if v is not default[n]
            and (type(v) is not type(default[n]) or v != default[n])]
    if both:
        raise ValueError(f"{', '.join(both)}: give it in options or as a keyword, not both")
    return options
