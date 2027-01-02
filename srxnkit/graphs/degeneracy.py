"""How many equivalent ways a step has, counted on the bond graph of its reactant."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations
from math import prod
from typing import TYPE_CHECKING

from ..numerics import ordered_pairs
from .bonds import bond_graph_isomorphisms, bonded_neighbors, molecule_bonds
from .identity import refined_colors

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["path_degeneracy"]


def path_degeneracy(reactant: Atoms, changed_bonds: Iterable) -> int:
    """The number of equivalent ways of a step: the distinct images of the bonds it breaks
    or makes under the automorphisms of the reactant's bond graph.

    ``changed_bonds`` -- pairs of atom numbers of the reactant.  Only the labels that a
    bond graph cannot tell apart are counted; which side of a molecule is free is not seen.
    """
    pairs = sorted(ordered_pairs(changed_bonds))
    if not pairs:
        raise ValueError("no changed bond")
    symbols = reactant.get_chemical_symbols()
    bonds = molecule_bonds(reactant)
    neighbors = bonded_neighbors(range(len(symbols)), bonds)

    def marked(chosen: list) -> list:
        return [sym + "".join(f"#{k}" for k, pair in enumerate(chosen) if i in pair)
                for i, sym in enumerate(symbols)]

    def exists(chosen: list) -> bool:
        """An automorphism that carries the first ``len(chosen)`` changed bonds onto ``chosen``."""
        maps = bond_graph_isomorphisms(marked(pairs[: len(chosen)]), bonds, marked(chosen), bonds)
        return next(maps, None) is not None

    def images_of_next(held: list) -> int:
        """The images of the bond after ``held`` under the automorphisms that keep those."""
        color = refined_colors(dict(enumerate(marked(held))), neighbors)
        i, j = pairs[len(held)]
        wanted, bonded = {color[i], color[j]}, (i, j) in bonds
        return sum({color[k], color[m]} == wanted and ((k, m) in bonds) == bonded
                   and exists([*held, (k, m)])
                   for k, m in (bonds if bonded else combinations(range(len(symbols)), 2)))

    def onto_themselves(chosen: list) -> int:
        """The orders of the changed bonds, begun with ``chosen``, that automorphisms give."""
        if len(chosen) == len(pairs):
            return 1
        return sum(onto_themselves([*chosen, pair]) for pair in pairs
                   if pair not in chosen
                   and ([*chosen, pair] == pairs[: len(chosen) + 1] or exists([*chosen, pair])))

    # the group has a factorial number of members (every methyl permutes) and the images are many: they are
    # counted, not listed.  In a given order they are the product of the images of each bond while the ones
    # before it are held (orbit and stabilizer), and each set of bonds comes in as many orders as the first
    ways = prod(images_of_next(pairs[:k]) for k in range(len(pairs))) // onto_themselves([])
    if ways > 1000:
        raise ValueError("more than 1000 equivalent ways: give the bonds that change")
    return ways
