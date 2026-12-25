"""Elementary steps on a metal surface: an adsorbate is held by the surface,
not by each metal atom it touches.

An oxygen in a hollow has three bonds to the metal and gives them up
together; counted one by one, a step that lifts it is out of reach of any
sensible limit on broken bonds, while sliding between sites is listed as
chemistry hundreds of times.  So the surface is contracted to a single atom of
unlimited valence, the steps are enumerated on that graph, and only then are
the sites chosen:

    contract_surface   the graph with the metal as one node
    surface_sites      the sites of a surface as sets of mutually bonded
                       atoms: atop, bridge, hollow
    surface_steps      the steps on the contracted graph
    place_step         one step in terms of the metal atoms again, once for
                       every choice of sites

Two structures that differ by the site of an adsorbate only have one
contracted graph, which is also how a relaxed structure is recognized: an
adsorbate that slid to another site is still the same state.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from itertools import combinations, product

from ..graphs.elements import STANDARD_VALENCE
from .bond_changes import BondEdit, enumerate_bond_edits

__all__ = ["contract_surface", "place_step", "surface_sites", "surface_steps"]


def _pair(i, j):
    return (i, j) if i < j else (j, i)


def contract_surface(symbols: Mapping, bonds: Iterable, surface: Iterable,
                     ) -> tuple[dict, frozenset, Hashable]:
    """``(symbols, bonds, node)`` with the ``surface`` atoms made one,
    ``node``, the lowest of them.  Atoms of the slab nothing is bonded to can
    be left out of ``symbols``; the bonds within the surface are dropped."""
    surface = set(surface)
    wrong = sorted({symbols[i] for i in surface if symbols[i] in STANDARD_VALENCE})
    if wrong or not surface:
        raise ValueError(f"only metal atoms are contracted, not {wrong or 'nothing'}: the "
                         "bonds of a covalent surface are counted one by one")
    node = min(surface)
    to = {i: node if i in surface else i for i in symbols}
    return ({i: s for i, s in symbols.items() if to[i] == i},
            frozenset(_pair(to[i], to[j]) for i, j in bonds if to[i] != to[j]), node)


def surface_sites(bonds: Iterable, top: Iterable, largest: int = 3) -> list[tuple]:
    """Sets of up to ``largest`` atoms of ``top`` bonded each to each: the atop,
    bridge and three-fold hollow sites (``largest=1, 2, 3``).  The four-fold
    hollow of a square surface has no such set, and is given by the caller."""
    top = sorted(set(top))
    linked = {_pair(i, j) for i, j in bonds}
    return [c for n in range(1, largest + 1) for c in combinations(top, n)
            if all(p in linked for p in combinations(c, 2))]


def surface_steps(symbols: Mapping, bonds: Iterable, surface: Iterable, *,
                  breaks: int = 2, forms: int = 2, **limits) -> list[BondEdit]:
    """The elementary steps of the adsorbates and molecules over a metal
    ``surface``, on the contracted graph.

    A bond between an atom and the surface counts once, whatever its site.
    ``limits`` go to :func:`~srxnkit.reactions.bond_changes.enumerate_bond_edits`.
    """
    s, b, node = contract_surface(symbols, bonds, surface)
    return list(enumerate_bond_edits(s, b, breaks=breaks, forms=forms,
                                     held={node} | set(limits.pop("held", ())), **limits))


def place_step(edit: BondEdit, bonds: Iterable, surface: Iterable,
               sites: Iterable) -> Iterator[BondEdit]:
    """``edit`` of the contracted graph with the metal atoms named: an atom that
    leaves the surface leaves every metal atom it is bonded to, and one that
    binds takes each of the ``sites`` in turn.  Two atoms do not take the same
    site, nor one an atom on the surface already fills."""
    surface = set(surface)
    node = min(surface)
    held_by: dict = {}
    for i, j in bonds:
        if (i in surface) != (j in surface):
            m, a = (i, j) if i in surface else (j, i)
            held_by.setdefault(a, set()).add(m)

    def other(pair):
        return pair[0] if pair[1] == node else pair[1]

    lifted = {other(p) for p in edit.broken if node in p}
    broken = [p for p in edit.broken if node not in p]
    broken += [_pair(a, m) for a in lifted for m in held_by[a]]
    formed = [p for p in edit.formed if node not in p]
    landing = [other(p) for p in edit.formed if node in p]
    taken = {tuple(sorted(m)) for a, m in held_by.items() if a not in lifted}
    free = [tuple(sorted(s)) for s in sites if tuple(sorted(s)) not in taken]
    for chosen in product(free, repeat=len(landing)):
        if len(set(chosen)) < len(chosen):
            continue
        new = [_pair(a, m) for a, site in zip(landing, chosen) for m in site]
        yield BondEdit(tuple(sorted(broken)), tuple(sorted(formed + new)),
                       multiplicity=edit.multiplicity)
