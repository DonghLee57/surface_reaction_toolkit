"""Bond graphs of structures: who is bonded to whom, as plain data.

Two atoms are bonded when they are closer than ``scale`` times the sum of
their covalent radii, measured to the nearest periodic image (H2 and F2 are longer
than that sum and have their own length, :data:`MOLECULE_BOND_A`); a carbon that
has its four bonds without a metal is not bonded to one, and two metals with a
bridging atom between them are not bonded to each other.  This module is
the one place that rule lives: :data:`BOND_SCALE`, the radii
(:func:`covalent_radius`, :func:`radii_of`), the bond length a new bond is
built at (:func:`covalent_distance`, :func:`bond_lengths` of many pairs), and the bonded pairs of a structure
(:func:`bond_pairs`) or of a molecule inside one (:func:`molecule_bonds`),
and whether two bond graphs are one molecule with atoms exchanged
(:func:`bond_graph_mapping`).  The walks over a graph are here too: who is
bonded to each atom (:func:`bonded_neighbors`), what an atom is connected to
(:func:`reached_atoms`), the connected pieces (:func:`connected_pieces`) and
the ligands of a center (:func:`ligands_around`) and the atoms one ligand holds
it by side by side (:func:`haptic_donors`).
Everything that judges or builds a bond -- dangling bonds, reactive groups,
placement, coverage, exchanges, reaction networks -- takes them from here.
The result is data -- symbols and sorted index pairs -- so that the
reaction-network enumeration of :mod:`srxnkit.networks` never sees a
structure, the same way it takes symmetry operations as permutations from
:mod:`srxnkit.symmetry`.

The nearest image gives one bond per pair: in a cell shorter than twice a bond
length along a periodic axis, an atom bonded to two images of another gets
one edge, which a graph of the cell cannot represent anyway.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_positions, check_settings, minimum_image, neighbors_within
from .elements import STANDARD_VALENCE, is_metal

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = [
    "BOND_SCALE",
    "MOLECULE_BOND_A",
    "SCREENING_ANGLE_DEG",
    "bond_graph_isomorphisms",
    "bond_graph_mapping",
    "bond_lengths",
    "bond_pairs",
    "bonded_neighbors",
    "bridge_bonds",
    "connected_pieces",
    "covalent_distance",
    "covalent_radius",
    "graph_data",
    "haptic_donors",
    "layer_permutations",
    "ligands_around",
    "molecule_bonds",
    "radii_of",
    "reached_atoms",
]

#: two atoms closer than this times the sum of their covalent radii are bonded
BOND_SCALE = 1.2

#: the bonds, A, that the covalent radii make too short by a fifth: H has its radius
#: from bonds to other elements, and the lone pairs of two F push each other away.  By
#: the radii alone H2 ends at 0.744 A, inside the scatter of what potentials give it
MOLECULE_BOND_A = {("F", "F"): 1.42, ("H", "H"): 0.74}

#: a non-metal bonded to two metals is between them when it sees them at this
#: angle or a wider one.  At 90 degrees it is on the sphere that has the two at
#: its poles.  Oxides, chlorides and alkoxides have 90 to 130, sulfides 82 and
#: up; a carbonyl that bridges a metal-metal bond has 78 (Fe2(CO)9)
SCREENING_ANGLE_DEG = 80.0


def covalent_radius(symbol: str, radii: dict | None = None) -> float:
    """The covalent radius of ``symbol`` in A; ``radii`` overrides by element."""
    if radii and symbol in radii:
        return float(radii[symbol])
    from ase.data import atomic_numbers, covalent_radii
    if symbol not in atomic_numbers:
        raise ValueError(f"no element {symbol!r}")
    return float(covalent_radii[atomic_numbers[symbol]])


def radii_of(symbols: Sequence[str], radii: dict | None = None) -> np.ndarray:
    """Covalent radii of ``symbols`` (element symbols or atomic numbers)."""
    from ase.data import chemical_symbols
    return np.array([covalent_radius(s if isinstance(s, str) else chemical_symbols[int(s)],
                                     radii) for s in symbols], float)


def covalent_distance(a: str, b: str, radii: dict | None = None) -> float:
    """The length a new bond between elements ``a`` and ``b`` is built at: the
    sum of their covalent radii, A, or that of their molecule
    (:data:`MOLECULE_BOND_A`) unless ``radii`` has the element."""
    own = MOLECULE_BOND_A.get((a, b))
    if own is not None and not (radii and a in radii):
        return own
    return covalent_radius(a, radii) + covalent_radius(b, radii)


def _lengths_by_element(symbols, radii):
    """``(kind of each atom, length by two kinds)``."""
    names = sorted(set(symbols))
    number = {s: k for k, s in enumerate(names)}
    table = np.array([[covalent_distance(a, b, radii) for b in names] for a in names], float)
    return (np.array([number[s] for s in symbols], int),
            table.reshape(len(names), len(names)))


def bond_lengths(symbols: Sequence[str], others: Sequence[str] | None = None,
                 radii: dict | None = None) -> np.ndarray:
    """:func:`covalent_distance` of each of ``symbols`` to each of ``others`` (themselves
    when not given), A."""
    symbols = list(symbols)
    others = symbols if others is None else list(others)
    kind, table = _lengths_by_element(symbols + others, radii)
    return table[np.ix_(kind[:len(symbols)], kind[len(symbols):])]


#: from here on a search of what is near is quicker than comparing all pairs
MANY_ATOMS = 64


def bond_pairs(positions: ArrayLike, symbols: Sequence[str],
               cell: ArrayLike | None = None,
               pbc: Sequence[bool] = (False, False, False), *,
               scale: float = BOND_SCALE, radii: dict | None = None) -> list:
    """Sorted ``(i, j)``, ``i < j``, of the bonded pairs.

    ``radii`` overrides covalent radii by element, in A (a bond rule for an
    element whose tabulated radius does not fit the chemistry at hand).

    A carbon with four neighbors that are not metals has neither an orbital
    nor a lone pair left: a metal within the distance (the methyl of an amide
    on zirconium, 3.1 A away) is a contact, not a bond.

    Metal radii are wide, and two metals that share a chloride or an oxide are
    within reach of each other without a bond: Zr-(Cl)2-Zr, 3.9 A, or the Ti of
    an oxide.  A non-metal bonded to both and between them
    (:data:`SCREENING_ANGLE_DEG`) screens the two.  They are bonded all the
    same when both are bonded, unscreened, to one more metal: the atoms of a
    metal surface under an adsorbate, which from close by look no different.
    What this cannot tell is a metal one atom thick and covered all over.
    """
    symbols = list(symbols)
    x = check_positions(positions, len(symbols), empty=True)
    check_settings(positive=dict(scale=scale))
    kind, length = _lengths_by_element(symbols, radii)
    pbc = np.asarray(pbc, bool)
    if pbc.any() and cell is None:
        raise ValueError("a periodic structure needs its cell")
    if len(x) > MANY_ATOMS:
        i, j, shift = neighbors_within(x, scale * length.max(), cell=cell, pbc=pbc)
        near = np.linalg.norm(x[j] - x[i] + shift, axis=1) < scale * length[kind[i], kind[j]]
        bonded = np.zeros((len(x), len(x)), bool)
        bonded[i[near], j[near]] = bonded[j[near], i[near]] = True
    else:
        # the shortest image, not the rounded one (they differ in a skewed cell)
        d = x[:, None, :] - x[None, :, :]
        dist = np.linalg.norm(minimum_image(d, cell, pbc) if pbc.any() else d, axis=2)
        bonded = dist < scale * length[np.ix_(kind, kind)]
    np.fill_diagonal(bonded, False)
    metal = np.array([is_metal(q) for q in symbols], bool)
    full = (np.array([q == "C" for q in symbols], bool)
            & (bonded[:, ~metal].sum(axis=1) >= STANDARD_VALENCE["C"]))
    bonded &= ~(full[:, None] & metal[None, :] | metal[:, None] & full[None, :])
    _unbond_screened(bonded, metal, x, cell if pbc.any() else None, pbc)
    i, j = np.nonzero(np.triu(bonded, k=1))
    return sorted(zip(i.tolist(), j.tolist()))


def _unbond_screened(bonded, metal, x, cell, pbc) -> None:
    """Take out of ``bonded``, in place, the metals that a non-metal between
    them screens and no third metal holds together."""
    m, others = np.flatnonzero(metal), np.flatnonzero(~metal)
    if len(m) < 2 or not len(others):
        return
    to_others = bonded[np.ix_(m, others)]
    bridged = np.triu(bonded[np.ix_(m, m)], k=1) & (
        to_others.astype(np.float32) @ to_others.T.astype(np.float32) > 0)
    pairs = np.argwhere(bridged)
    if not len(pairs):
        return
    pair, k = np.nonzero(to_others[pairs[:, 0]] & to_others[pairs[:, 1]])

    def image(d):
        return d if cell is None else minimum_image(d, cell, pbc)

    a, b = m[pairs[pair, 0]], m[pairs[pair, 1]]
    half = image(x[b] - x[a]) / 2.0
    # from the middle, so that both metals are seen from one image of the atom
    w = image(x[others[k]] - x[a] - half)
    first, second = w + half, w - half
    cosine = (first * second).sum(axis=1) / (np.linalg.norm(first, axis=1)
                                             * np.linalg.norm(second, axis=1))
    between = cosine <= np.cos(np.radians(SCREENING_ANGLE_DEG))
    screened = np.zeros((len(m), len(m)), bool)
    p, q = pairs[pair[between]].T
    screened[p, q] = screened[q, p] = True
    free = (bonded[np.ix_(m, m)] & ~screened).astype(np.float32)
    held = free @ free > 0                       # by a third metal, bonded to both
    drop = screened & ~held
    rows = np.ix_(m, m)
    bonded[rows] = bonded[rows] & ~drop


def _periodic_axes(atoms) -> np.ndarray:
    """The axes along which ``atoms`` is periodic and has a cell vector: a
    gas molecule centered in a box of zero cell is not periodic, whatever its
    ``pbc`` says."""
    cell = np.asarray(atoms.get_cell(), float)
    return np.asarray(atoms.get_pbc(), bool) & (np.linalg.norm(cell, axis=1) > 1e-9)


def molecule_bonds(atoms: Atoms, indices: Iterable[int] | None = None, *,
                   scale: float = BOND_SCALE, radii: dict | None = None) -> set:
    """The bonded pairs among ``indices`` of ``atoms`` (all atoms when not
    given), numbered by position in ``indices``, nearest periodic image along
    the axes where ``atoms`` is periodic.

    A molecule on a slab may lie across the cell boundary, its atoms on both
    sides; measured without the periodic images it would read as broken.
    """
    index = list(range(len(atoms))) if indices is None else [int(i) for i in indices]
    symbols = atoms.get_chemical_symbols()
    x = np.asarray(atoms.get_positions(), float)[index]
    pbc = _periodic_axes(atoms)
    return set(bond_pairs(x, [symbols[i] for i in index], atoms.get_cell(), pbc,
                          scale=scale, radii=radii))


def bonded_neighbors(members: Iterable[int], bonds: Iterable[tuple]) -> dict:
    """``{atom: set of the atoms bonded to it}`` for every one of ``members``;
    a bond to an atom that is not one of them is a ``KeyError``."""
    neighbors = {i: set() for i in members}
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
    return neighbors


def reached_atoms(start: int, neighbors: Mapping[int, Iterable[int]],
                  blocked: Iterable[int] = ()) -> set:
    """The atoms connected to ``start``, itself included, over ``neighbors``
    (:func:`bonded_neighbors`) without entering a ``blocked`` one."""
    reached, stack = {start}, [start]
    while stack:
        for m in neighbors[stack.pop()]:
            if m not in reached and m not in blocked:
                reached.add(m)
                stack.append(m)
    return reached


def connected_pieces(members: Iterable[int], bonds: Iterable[tuple]) -> list:
    """The connected pieces of ``members`` over ``bonds`` (pairs of the same
    indices), each sorted, in the order of their first atoms; bonds to atoms
    outside ``members`` are ignored."""
    members = sorted(int(i) for i in members)
    inside = set(members)
    neighbors = bonded_neighbors(
        members, ((i, j) for i, j in bonds if i in inside and j in inside))
    seen, out = set(), []
    for start in members:
        if start not in seen:
            piece = reached_atoms(start, neighbors)
            seen |= piece
            out.append(sorted(piece))
    return out


def bridge_bonds(members: Iterable[int], bonds: Iterable[tuple]) -> set:
    """The bonds among ``members`` whose removal disconnects them (Tarjan)."""
    neighbors = bonded_neighbors(members, bonds)
    order, low, out, clock = {}, {}, set(), 0
    for root, near in neighbors.items():
        if root in order:
            continue
        order[root] = low[root] = clock
        clock += 1
        stack = [(root, -1, iter(near))]
        while stack:
            node, parent, it = stack[-1]
            child = next(it, None)
            if child is None:
                stack.pop()
                if parent >= 0:
                    low[parent] = min(low[parent], low[node])
                    if low[node] > order[parent]:
                        out.add(tuple(sorted((parent, node))))
            elif child == parent:
                continue
            elif child in order:
                low[node] = min(low[node], order[child])
            else:
                order[child] = low[child] = clock
                clock += 1
                stack.append((child, node, iter(neighbors[child])))
    return out


def ligands_around(center: int, neighbors: Mapping[int, Iterable[int]]) -> list:
    """``(binding atom, atoms)`` of each piece left when ``center`` is taken
    out: a chelating ligand once, by the first of its binding atoms."""
    out, seen = [], set()
    for start in sorted(neighbors[center]):
        if start not in seen:
            piece = reached_atoms(start, neighbors, blocked={center})
            seen |= piece
            out.append((start, piece))
    return out


def haptic_donors(center: int, atom: int, symbols: Mapping[int, str],
                  neighbors: Mapping[int, Iterable[int]]) -> frozenset:
    """The atoms through which the pi system of a ligand holds the metal
    ``center``, ``atom`` among them: five for a cyclopentadienyl, three for an
    allyl, two for an alkene, one for a sigma or dative bond.

    They are the atoms bonded to ``center`` that are reached from ``atom``
    through each other, each short of its valence without its metals.  A
    chelate's donors are apart, or saturated, and are bonds of their own.
    """
    def unsaturated(i):
        limit = STANDARD_VALENCE.get(symbols[i])
        return limit is not None and limit > sum(
            not is_metal(symbols[j]) for j in neighbors[i])

    if not is_metal(symbols[center]) or not unsaturated(atom):
        return frozenset((atom,))
    held = {i: neighbors[i] for i in neighbors[center] if unsaturated(i)}
    return frozenset(reached_atoms(atom, {i: nb & held.keys() for i, nb in held.items()}))


def _refined_colors(start_a, neighbors_a, start_b, neighbors_b):
    """Color refinement (one-dimensional Weisfeiler-Lehman) of both graphs at
    once, so a color means the same in each: an atom's starting color (its
    element, or itself for an atom that keeps its label), then its color and
    the multiset of its neighbors' colors, until no class splits."""
    palette: dict = {}

    def recolor(keys):
        return [palette.setdefault(k, len(palette)) for k in keys]

    a, b = recolor(list(start_a)), recolor(list(start_b))
    classes = len(set(a) | set(b))
    while True:
        palette = {}
        a = recolor([(a[i], tuple(sorted(a[j] for j in neighbors_a[i])))
                     for i in range(len(a))])
        b = recolor([(b[i], tuple(sorted(b[j] for j in neighbors_b[i])))
                     for i in range(len(b))])
        count = len(set(a) | set(b))
        if count == classes:
            return a, b
        classes = count


def bond_graph_isomorphisms(symbols: Sequence, bonds: Iterable[tuple],
                            other_symbols: Sequence, other_bonds: Iterable[tuple], *,
                            fixed: Iterable[int] = ()) -> Iterator:
    """Every map ``m`` that carries the first bond graph onto the second
    (atom ``i`` plays atom ``m[i]``: same element, every bond and every
    non-bond kept), as a generator, each atom tried on itself first.

    For one graph given twice these are its automorphisms: the label
    exchanges that leave the molecule the same molecule -- the hydrogens of a
    methyl among themselves, two equivalent ligands as wholes.  Nothing else
    can be exchanged without breaking a bond, which is what makes them the
    admissible relabelings of a band's endpoint.  Their number is the product
    of the factorials of the equivalent sets, so a caller stops the generator
    when it has seen enough.  ``fixed`` atoms map onto themselves.

    Exact: color refinement narrows each atom's candidates, and a search over
    them keeps only maps that preserve every bond and every non-bond.
    """
    symbols, other_symbols = list(symbols), list(other_symbols)
    n = len(symbols)
    if n != len(other_symbols) or sorted(symbols) != sorted(other_symbols):
        return
    first = {tuple(sorted((int(i), int(j)))) for i, j in bonds}
    second = {tuple(sorted((int(i), int(j)))) for i, j in other_bonds}
    if len(first) != len(second):
        return
    fixed = {int(i) for i in fixed}
    if any(not 0 <= i < n or symbols[i] != other_symbols[i] for i in fixed):
        return
    na, nb = bonded_neighbors(range(n), first), bonded_neighbors(range(n), second)
    ca, cb = _refined_colors(
        [("fixed", i) if i in fixed else s for i, s in enumerate(symbols)], na,
        [("fixed", i) if i in fixed else s for i, s in enumerate(other_symbols)], nb)
    if sorted(ca) != sorted(cb):
        return
    by_color: dict = {}
    for j, c in enumerate(cb):
        by_color.setdefault(c, []).append(j)
    # most constrained atoms first, then grow along bonds so that each new
    # atom has mapped neighbors to check against
    order, seen = [], set()
    for start in sorted(range(n), key=lambda i: (len(by_color[ca[i]]), i)):
        if start in seen:
            continue
        queue = [start]
        seen.add(start)
        while queue:
            i = queue.pop(0)
            order.append(i)
            for j in sorted(na[i], key=lambda k: (len(by_color[ca[k]]), k)):
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
    mapping = [-1] * n
    used = [False] * n

    def fits(i, j):
        return all(mapping[k] < 0 or (k in na[i]) == (mapping[k] in nb[j])
                   for k in range(n))

    def place(depth):
        if depth == n:
            yield list(mapping)
            return
        i = order[depth]
        # the atom itself first: unexchanged atoms stay unexchanged
        for j in sorted(by_color[ca[i]], key=lambda j: j != i):
            if not used[j] and fits(i, j):
                mapping[i], used[j] = j, True
                yield from place(depth + 1)
                mapping[i], used[j] = -1, False

    yield from place(0)


def bond_graph_mapping(symbols: Sequence, bonds: Iterable[tuple],
                       other_symbols: Sequence, other_bonds: Iterable[tuple], *,
                       fixed: Iterable[int] = ()) -> list | None:
    """The atoms of the second bond graph that play the parts of the first's:
    ``m`` with atom ``i`` bonded as atom ``m[i]`` of the other and of the same
    element, or ``None`` when the graphs are not the same molecule(s).

    Labels are atom indices, and a structure keeps them through a reaction:
    the product an equivalent hydrogen makes, or an alkyl group that has moved
    to the other oxygen of an ester, has the bonds of a known state with atoms
    exchanged. Comparing bonded pairs as labeled sets calls those states
    something else; this mapping names them. The identity is returned whenever
    it is one, and otherwise each atom is tried on itself first, so ``m[i] !=
    i`` lists the atoms exchanged (a symmetric group can come out exchanged
    within itself as well).

    ``fixed`` atoms keep their labels: each maps onto itself. A slab's frozen
    layers are such atoms; with them pinned, an adsorbate on an equivalent
    site of the surface is not the same state, since the surface would have
    to be relabeled to make it one.

    The first of :func:`bond_graph_isomorphisms`, which lists them all.
    """
    first = {tuple(sorted((int(i), int(j)))) for i, j in bonds}
    second = {tuple(sorted((int(i), int(j)))) for i, j in other_bonds}
    if first == second and list(symbols) == list(other_symbols):
        return list(range(len(list(symbols))))
    return next(bond_graph_isomorphisms(symbols, bonds, other_symbols, other_bonds,
                                        fixed=fixed), None)


def graph_data(atoms: Atoms, *, scale: float = BOND_SCALE, radii: dict | None = None,
               offset: int = 0) -> dict:
    """``{"symbols": {id: symbol}, "bonds": [(id, id), ...]}`` of an ASE
    ``Atoms``, the atom ids shifted by ``offset`` -- what
    :class:`srxnkit.networks` state is built
    from."""
    symbols = atoms.get_chemical_symbols()
    pairs = bond_pairs(atoms.get_positions(), symbols, atoms.get_cell(),
                       atoms.get_pbc(), scale=scale, radii=radii)
    return {"symbols": {offset + k: s for k, s in enumerate(symbols)},
            "bonds": [(offset + i, offset + j) for i, j in pairs]}


def layer_permutations(atoms: Atoms, tol_A: float = 0.05) -> list:
    """The atom permutations of the slab's layer operations
    (:func:`srxnkit.symmetry.layer_operations`), identity first: all the network
    enumeration needs to tell symmetry-equivalent states from distinct ones."""
    from ..symmetry import from_atoms, layer_operations
    x, cell, numbers = from_atoms(atoms)
    return [np.asarray(op.permutation, int)
            for op in layer_operations(x, cell, numbers, tol_A=tol_A)]
