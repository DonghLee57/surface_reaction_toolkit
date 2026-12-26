"""Whether two bond graphs are the same: names of a graph that do not depend on
the order of its atoms.

Colors are refined by Weisfeiler and Lehman's method: every atom is colored by
its element, then again and again by its color and its neighbors'.  Two trees
with the same colors are the same; two graphs with rings need not be
(bicyclopentyl and decalin), so :func:`graph_name` sets every atom of such a
graph apart in turn and refines again.  That tells apart the graphs that
molecules have; it is not a proof for every graph.

Pure data: symbols by atom, neighbors by atom.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from operator import itemgetter
from typing import TYPE_CHECKING

import numpy as np

from .bonds import bonded_neighbors

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

__all__ = ["digest", "graph_name", "refined_colorings", "refined_colors"]

#: atoms times colorings from which it is quicker to refine all colorings at
#: once than one by one; the names are the same either way
REFINED_TOGETHER = 3000


def digest(text: str) -> str:
    """A 32-character name of ``text``."""
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


@lru_cache(maxsize=2**16)
def _refined(color: str, bonded: tuple, touching: tuple) -> str:
    """The next color of an atom.  Kept, because the states of a network and
    the symmetry images of one share nearly all of their neighborhoods."""
    return digest(color + "|" + ",".join(sorted(bonded))
                  + ("~" + ",".join(sorted(touching)) if touching else ""))


def refined_colors(colors: dict, neighbors: dict, contacts: dict | None = None) -> dict:
    """``colors`` (``{atom: text}``) refined until no class splits further.
    ``contacts`` are neighbors of a second kind, told from the first."""
    return _refine(colors, _lookup(colors, neighbors), _lookup(colors, contacts or {}))


def _lookup(atoms, neighbors) -> list:
    """For each of ``atoms`` what gets its neighbors' entries of a dictionary."""
    return [itemgetter(*near) if len(near) > 1
            else (lambda of, k=next(iter(near)): (of[k],)) if near else (lambda of: ())
            for near in (neighbors.get(i, ()) for i in atoms)]


def _refine(colors: dict, bonded: list, touching: list) -> dict:
    classes = len(set(colors.values()))
    for _ in range(max(1, len(colors))):
        colors = {i: _refined(color, near(colors), beside(colors))
                  for (i, color), near, beside in zip(colors.items(), bonded, touching)}
        now = len(set(colors.values()))
        if now == classes:
            break
        classes = now
    return colors


def refined_colorings(colorings: Sequence[Sequence[int]], neighbors: dict,
                      contacts: dict | None = None) -> list:
    """The colors :func:`refined_colors` ends with for each of ``colorings`` of
    one graph, sorted.  A coloring is a list of texts in the order of
    ``neighbors``.  The colorings a surface's symmetry makes of a state share
    nearly all of their neighborhoods, and each is named once."""
    contacts = contacts or {}
    atoms = list(neighbors)
    if len(colorings) * len(atoms) < REFINED_TOGETHER:
        look = _lookup(atoms, neighbors), _lookup(atoms, contacts)
        return [sorted(_refine(dict(zip(atoms, colors)), *look).values())
                for colors in colorings]
    row = {a: k for k, a in enumerate(atoms)}
    names, codes = np.unique(np.array(colorings, dtype=str), return_inverse=True)
    codes = codes.reshape(len(colorings), len(atoms))

    def table(of):
        """The rows of each atom's neighbors, filled up with an atom past the last."""
        most = max((len(of.get(a, ())) for a in atoms), default=0)
        return np.array([[row[b] for b in of.get(a, ())]
                         + [len(atoms)] * (most - len(of.get(a, ()))) for a in atoms],
                        int).reshape(len(atoms), most)

    kinds = [table(neighbors), table(contacts)]
    result = np.empty(codes.shape, dtype=object)
    going = np.arange(len(codes))
    classes = _classes(codes)
    for _ in range(max(1, len(atoms))):
        # codes are ranks of the names, so that sorting them sorts the names
        wide = np.column_stack([codes, np.full(len(codes), len(names))])
        columns = [codes.ravel()]
        for at in kinds:
            columns += list(np.sort(wide[:, at], axis=2).reshape(codes.size, -1).T)
        which = np.zeros(codes.size, int)
        for column in columns:             # one number for each distinct neighborhood
            _, which = np.unique(which * (len(names) + 1) + column, return_inverse=True)
        _, first = np.unique(which, return_index=True)
        split = 1 + kinds[0].shape[1]
        texts = []
        for k in first:
            own, *near = (int(c[k]) for c in columns)
            bonded = [names[c] for c in near[:split - 1] if c < len(names)]
            touching = [names[c] for c in near[split - 1:] if c < len(names)]
            texts.append(digest(names[own] + "|" + ",".join(bonded)
                                + ("~" + ",".join(touching) if touching else "")))
        names, rank = np.unique(np.array(texts, dtype=str), return_inverse=True)
        codes = rank[which].reshape(codes.shape)
        now = _classes(codes)
        done = now == classes
        result[going[done]] = names[np.sort(codes[done], axis=1)]
        going, codes, classes = going[~done], codes[~done], now[~done]
        if not len(going):
            break
    if len(going):
        result[going] = names[np.sort(codes, axis=1)]
    return result.tolist()


def _classes(codes) -> np.ndarray:
    """How many different values each row holds."""
    return 1 + (np.diff(np.sort(codes, axis=1), axis=1) != 0).sum(axis=1)


def graph_name(symbols: dict, bonds: Iterable[tuple]) -> str:
    """One name for a connected bond graph, however its atoms are numbered:
    equal for equal molecules, different for isomers."""
    order = {i: k for k, i in enumerate(sorted(symbols))}
    pairs = sorted(tuple(sorted((order[i], order[j]))) for i, j in bonds)
    return _graph_name(tuple(symbols[i] for i in order), tuple(pairs))


@lru_cache(maxsize=4096)
def _graph_name(symbols: tuple, bonds: tuple) -> str:
    neighbors = bonded_neighbors(range(len(symbols)), bonds)
    colors = refined_colors(dict(enumerate(symbols)), neighbors)
    names = sorted(colors.values())
    if len(bonds) >= len(symbols):                # there is a ring
        seen = {}
        for i, color in colors.items():
            apart = refined_colors({**colors, i: color + "*"}, neighbors)
            seen[i] = digest(";".join(sorted(apart.values())))
        names = sorted(seen.values())
    return digest(";".join(names))
