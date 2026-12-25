"""Reactant and product of one elementary step, built as a pair over a held
substrate.

A path between two structures starts well when they differ only by the step.
So neither end is built alone: in the reactant the atoms about to bond are
already in contact, in the product the atoms whose bond broke still are, and
each end is started from the other's positions.  The substrate has the same
positions in both.

Where a molecule meets the surface is not fixed by the graph, so several
orientations are tried and every sound pair that is distinct is returned, the
one whose ends are nearest each other first.  A pair with a contact too near is
refused, so a crowded surface may give none.

These are starts, not minima: nothing is relaxed.  The two relaxed complexes of
an edge of a computed network are :func:`srxnkit.networks.compute_gas.band_complexes`,
which builds one pair, pushes the products apart and lets the calculator decide.
Both build on :func:`~.embedding.embed_graph`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import connected_pieces
from ..graphs.contacts import contact_distance
from ..graphs.relabeling import unwrapped_piece
from ..numerics import kabsch_align, minimum_image, rotation_about, rotation_onto
from .embedding import Embedding, embed_graph

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["ReactionPair", "reaction_pairs"]


@dataclass(frozen=True)
class ReactionPair:
    """The two ends, atoms in one order; ``displacement`` -- the root mean
    square move of the mobile atoms between them, A; ``start`` -- which
    orientation it came from (0: the positions as given)."""

    reactant: Embedding
    product: Embedding
    displacement: float
    start: int


def reaction_pairs(positions: ArrayLike, symbols: Sequence[str], bonds: Iterable,
                   broken: Iterable, formed: Iterable, held: Iterable, *,
                   cell: ArrayLike | None = None,
                   pbc: Sequence[bool] = (False, False, False),
                   normal: ArrayLike = (0.0, 0.0, 1.0), starts: int = 12, seed: int = 0,
                   distinct_A: float = 0.5) -> list[ReactionPair]:
    """Ends of the step that breaks ``broken`` and forms ``formed``.

    ``positions`` -- the substrate where it is, and each molecule in its own
    relaxed shape, wherever it is; ``bonds`` -- the reactant's graph;
    ``held`` -- atoms that do not move.  Of the others, only the pieces the
    step touches do.  ``normal`` points out of the surface.  ``starts``
    orientations of the free pieces are tried (the given positions first),
    drawn from ``seed``.  Pairs whose ends are not sound are left out, so the
    list can be empty.
    """
    x = np.array(positions, float)
    n = len(x)
    pbc = np.asarray(pbc, bool)
    cell = np.eye(3) if cell is None else np.asarray(cell, float)
    bonds = {(min(b), max(b)) for b in bonds}
    broken = [(min(b), max(b)) for b in broken]
    formed = [(min(b), max(b)) for b in formed]
    if not set(broken) <= bonds or set(formed) & bonds:
        raise ValueError("a step breaks bonds the reactant has and forms others")
    held = set(held)
    if any(held.issuperset(b) for b in broken + formed):
        raise ValueError("a bond between two held atoms cannot change: let one move")
    after = (bonds - set(broken)) | set(formed)
    free = [i for i in range(n) if i not in held]
    touched = {i for b in broken + formed for i in b}
    moving = [m for m in connected_pieces(free, bonds) if touched & set(m)]
    mobile = [i for m in moving for i in m]
    loose = [m for m in moving if not any((i in held) != (j in held) and
                                          ({i, j} & set(m)) for i, j in bonds)]
    whole = x.copy()
    for m in moving:
        whole[m] = unwrapped_piece(x, m, bonds, lambda d: minimum_image(d, cell, pbc))
    x = whole

    def apart(pairs, graph):
        polar = {i for b in graph for i, j in (b, b[::-1])
                 if symbols[i] == "H" and symbols[j] in ("N", "O", "F")}
        return {(i, j): contact_distance(symbols[i], symbols[j], hydrogen_bond=(
            (i in polar and symbols[j] in ("N", "O", "F"))
            or (j in polar and symbols[i] in ("N", "O", "F")))) for i, j in pairs}

    def end(start, graph, near):
        return embed_graph(start, symbols, graph, mobile, cell=cell, pbc=pbc,
                           reference=x, known_bonds=bonds, contacts=near)

    def pair(start, k):
        about_to_bond, just_broken = apart(formed, bonds), apart(broken, after)
        met = end(start, bonds, about_to_bond)
        product = end(met.positions, after, just_broken)
        # each molecule in its own shape, laid over where the product left it
        back = product.positions.copy()
        for m in loose:
            back[m] = kabsch_align(back[m], x[m])
        reactant = end(back, bonds, about_to_bond)
        d = product.positions[mobile] - reactant.positions[mobile]
        return ReactionPair(reactant, product,
                            float(np.sqrt((d**2).sum(axis=1).mean())), k)

    rng = np.random.default_rng(seed)
    out: list[ReactionPair] = []
    for k in range(max(1, starts) if loose else 1):
        start = x if k == 0 else _oriented(x, loose, formed, normal, cell, pbc, rng)
        found = pair(start, k)
        if found.reactant.sound() and found.product.sound():
            out.append(found)
    out.sort(key=lambda p: p.displacement)
    kept: list[ReactionPair] = []
    for p in out:
        if all(_apart(p, q, mobile, cell, pbc) > distinct_A for q in kept):
            kept.append(p)
    return kept


def _apart(p, q, mobile, cell, pbc) -> float:
    d = minimum_image(p.product.positions[mobile] - q.product.positions[mobile],
                      cell, pbc)
    return float(np.sqrt((d**2).sum(axis=1).mean()))


def _oriented(x, loose, formed, normal, cell, pbc, rng):
    """The loose pieces over the atoms they are to bond to, the bonding side
    down, tilted and turned at random."""
    x = x.copy()
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    for piece in loose:
        inside = set(piece)
        ends = [(i, j) if i in inside else (j, i) for i, j in formed
                if (i in inside) != (j in inside)]
        if not ends:
            continue
        anchor = x[ends[0][1]]
        site = anchor + np.mean([minimum_image(x[j] - anchor, cell, pbc)
                                 for _, j in ends], axis=0)
        rows = np.array(piece)
        near = np.mean([x[i] for i, _ in ends], axis=0)
        body = x[rows] - near
        axis = body.mean(axis=0)
        if np.linalg.norm(axis) < 1e-6:
            axis = normal
        turn = rotation_about(normal, rng.uniform(0, 2 * np.pi)) @ rotation_onto(axis, normal)
        side = np.cross(normal, rng.normal(size=3))
        tilt = rotation_about(side, np.deg2rad(rng.uniform(0, 70)))
        body = body @ (tilt @ turn).T
        x[rows] = site + 2.5 * normal + body
    return x
