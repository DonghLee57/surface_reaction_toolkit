"""Elementary steps enumerated without reaction templates.

A step breaks at most ``breaks`` bonds and forms at most ``forms``; which
bonds is not told by a rule per reaction but follows from valence.  The idea
of a step as a bond-electron change is Ugi's, its use to enumerate products
Zimmerman's (J. Comput. Chem. 34, 1385 (2013)) and Zhao and Savoie's (Nat.
Comput. Sci. 1, 479 (2021)).  What is done here, and why:

* **Sigma bonds are counted, pi bonds are solved for.**  A state is its
  connectivity; the electrons an atom is short of are paired with a bonded
  neighbor's (:func:`unpaired_electrons`).  A cycloaddition is then two bonds
  formed and none broken, an insertion one broken and two formed, where
  counting bond orders needs three of each.
* **Valence directs the search.**  After the bonds are broken, only atoms with
  room for another bond are joined, instead of joining every pair and
  discarding what is not a molecule.
* **Interchangeable atoms are tried once.**  Atoms of one element hanging from
  the same atom (the hydrogens of a methyl) give the same step; one is
  enumerated and carries the number it stands for, so degeneracies stay exact.
* **A pi system on a metal is one bond.**  The five metal-carbon bonds of a
  cyclopentadienyl count as one when they break together, so that it can
  leave; one of them breaking alone is a step as well.  A slip between two
  ways of holding the metal (eta-5 to eta-1, :func:`~.states.slipped_donors`)
  is one change too, however many bonds it takes.
* **One step at a time.**  The changed bonds must hang together, through the
  atoms they share or through the pi system between them.  Two unrelated
  changes are two steps, and are found as such one after the other.

The connectivity knows nothing of charge separation, spin coupling or
oxidation states: a zwitterion is not generated, and a metal (any element
without a listed valence) takes any number of bonds unless ``max_bonds``
limits it.  Whether a step is fast is for a calculator to say.

Pure data in and out: symbols by atom id, bonds as id pairs.
:class:`BondChange` applies the enumeration to the states of a network.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, lru_cache
from itertools import combinations, permutations, product
from math import inf
from typing import TYPE_CHECKING

from ..graphs.bonds import bonded_neighbors, haptic_donors
from ..graphs.elements import STANDARD_VALENCE
from ..graphs.roles import StructureRoles
from .edit_symmetry import EditOrbits, state_operations
from .states import doses_taken, gas_species
from .valence import (
    check_divalent,
    paid_by_lone_pairs,
    shared_lone_pairs,
    slipped_donors,
)

if TYPE_CHECKING:
    from .states import MoveContext, NetworkState

__all__ = [
    "LONE_PAIRS",
    "BondChange",
    "BondEdit",
    "enumerate_bond_edits",
    "unpaired_electrons",
]

#: lone pairs a neutral atom can give to a metal
LONE_PAIRS = {"N": 1, "P": 1, "As": 1, "O": 2, "S": 2, "Se": 2,
              "F": 1, "Cl": 1, "Br": 1, "I": 1}


def _pair(i, j):
    return (i, j) if i < j else (j, i)


@dataclass(frozen=True)
class BondEdit:
    """Bonds broken and formed, and how many equivalent edits (exchanging
    interchangeable atoms) this one stands for."""

    broken: tuple
    formed: tuple
    multiplicity: int = 1

    @property
    def atoms(self) -> frozenset:
        """Every atom that a bond is broken or formed at."""
        return frozenset(i for b in self.broken + self.formed for i in b)


# ---------------------------------------------------------------------------
# electrons


def _shortfall(i, symbols, neighbors, valence) -> tuple[int, int]:
    """``(must, may)``: electrons atom ``i`` must pair with a neighbor's, and
    further ones it can.  On a metal they are the metal's to pair, and its bond
    there may be a dative one, which takes none of them (an alkene held by one
    end)."""
    s = symbols[i]
    if s not in valence:
        return 0, 0
    nb = neighbors[i]
    short = max(0, valence[s] - len(nb))
    if any(symbols[j] not in valence for j in nb):
        return 0, max(0, valence[s] - sum(symbols[j] in valence for j in nb))
    if s == "C" and len(nb) == 1 and symbols[next(iter(nb))] in ("N", "O"):
        short -= 2                # the lone pair of CO and of an isocyanide
    return short, 0


class _Shortfalls(dict):
    """:func:`_shortfall` of each atom of one graph, worked out when asked for."""

    def __init__(self, symbols, neighbors, valence):
        super().__init__()
        self.of = symbols, neighbors, valence
        self.seen: dict = {}

    def __missing__(self, i):
        self[i] = _shortfall(i, *self.of)
        return self[i]

    def changed(self, atoms, neighbors) -> dict:
        """Those of ``atoms`` in a graph that has other bonds there.  The
        steps of one state give an atom the same few surroundings."""
        out, (symbols, _, valence) = {}, self.of
        for i in atoms:
            key = i, frozenset(neighbors[i])
            if key not in self.seen:
                self.seen[key] = _shortfall(i, symbols, neighbors, valence)
            out[i] = self.seen[key]
        return out


def _pi_region(touched, graphs) -> set:
    """``touched``, and the atoms short of electrons reached from it through
    each other in any of ``graphs``, ``(atoms that are short, neighbors)``.  Two
    that may share the lone pair of an atom between them reach each other."""
    region = set(touched)
    left = [(i, neighbors[i].union(*across.get(i, ())))
            for short, neighbors, across in graphs for i in short]
    while True:
        far = []
        for i, near in left:
            if i not in region:
                if region.isdisjoint(near):
                    far.append((i, near))
                else:
                    region.add(i)
        if len(far) == len(left):
            return region
        left = far


def _unpaired(region, neighbors, short, shared=(), divalent=frozenset()) -> int:
    """The fewest unpaired electrons, over every choice of the atoms of
    ``divalent`` that keep a lone pair and of the groups in ``shared``."""
    able = [i for i in region if i in divalent and short[i][0] >= 2]
    shared = [(c, ends) for c, ends in shared if ends <= region]
    if not able and not shared:
        return _unpaired_beside({}, region, neighbors, short)
    lacks = {i: short[i][0] for i in region}
    return min(_unpaired_beside(paid, region, neighbors, short)
               for paid in paid_by_lone_pairs(lacks, able, shared))


def _unpaired_beside(paid, region, neighbors, short) -> int:
    must, room = {}, {}
    for i in region:
        a, b = short[i]
        a -= paid.get(i, 0)
        if a or b:
            must[i], room[i] = a, a + b
    total = sum(must.values())
    if not total:
        return 0
    at = {i: k for k, i in enumerate(sorted(room))}
    links = tuple(sorted((at[i], at[j]) for i in room for j in neighbors[i]
                         if i < j and j in room))
    if not links:
        return total
    return total - _most_paired(tuple(must[i] for i in at), tuple(room[i] for i in at), links)


@lru_cache(maxsize=65536)
def _most_paired(must: tuple, room: tuple, links: tuple) -> int:
    """How many of the electrons ``must`` pairs find a partner over ``links``, an atom
    using at most ``room`` of its own.  The steps of a state ask the same few again."""
    import networkx as nx
    g = nx.Graph()
    for i, j in links:
        both = room[i] > 2 and room[j] > 2       # no bond beyond a triple one
        for a, b in product(range(room[i]), range(room[j])):
            if both and (a > 1 or b > 1):
                continue
            w = (a < must[i]) + (b < must[j])
            if w:
                g.add_edge((i, a), (j, b), weight=w)
    return sum(g[u][v]["weight"] for u, v in nx.max_weight_matching(g))


def unpaired_electrons(symbols: Mapping, bonds: Iterable,
                       valence: Mapping = STANDARD_VALENCE,
                       divalent: Iterable[str] = ()) -> int:
    """The fewest unpaired electrons the connectivity allows: 0 for a closed
    shell, 1 for a methyl radical.  An atom bonded to a metal has none, and one of
    an element in ``divalent`` may keep a lone pair (the Si of a silylene)."""
    divalent = check_divalent(divalent)
    neighbors = bonded_neighbors(symbols, bonds)
    short = _Shortfalls(symbols, neighbors, valence)
    shared = shared_lone_pairs(symbols, neighbors, {i: short[i][0] for i in symbols}, valence)
    return _unpaired(set(symbols), neighbors, short, shared,
                     {i for i in symbols if symbols[i] in divalent})


# ---------------------------------------------------------------------------
# enumeration


def _interchangeable(symbols, neighbors, active, held) -> dict:
    """``{atom: sorted class}`` of the atoms of one element that hang from the
    same atom by their only bond."""
    groups = defaultdict(list)
    for i in sorted(active - held):
        if len(neighbors[i]) == 1:
            (center,) = neighbors[i]
            if len(neighbors[center]) > 1:
                groups[(center, symbols[i])].append(i)
    return {i: g for g in groups.values() if len(g) > 1 for i in g}


def _images(broken, formed, classes) -> set:
    """Every edit that exchanging interchangeable atoms makes of this one."""
    used = defaultdict(list)
    for i in sorted({i for b in broken + formed for i in b}):
        if i in classes:
            used[tuple(classes[i])].append(i)
    out = set()
    for choice in product(*(permutations(c, len(u)) for c, u in used.items())):
        to = {a: b for u, c in zip(used.values(), choice) for a, b in zip(u, c)}
        out.add(tuple(tuple(sorted(_pair(to.get(i, i), to.get(j, j))
                                   for i, j in side)) for side in (broken, formed)))
    return out


def _connected(edges, links) -> bool:
    """Whether ``edges`` are one piece, given that ``links`` join atoms."""
    root = {}

    def find(i):
        root.setdefault(i, i)
        while root[i] != i:
            i = root[i]
        return i

    for i, j in [*edges, *links]:
        root[find(i)] = find(j)
    return len({find(i) for i, _ in edges}) == 1


def _ring_size(i, j, neighbors, limit) -> float:
    """Atoms in the smallest ring through the bond ``i-j``, up to ``limit``."""
    seen, shell, size = {i}, {i}, 1
    while shell and size < limit:
        shell = {m for k in shell for m in neighbors[k]
                 if m not in seen and not (k == i and m == j)}
        seen |= shell
        size += 1
        if j in shell:
            return size
    return inf


@dataclass(frozen=True)
class _Room:
    """Whether an atom can take one more bond: a non-metal its valence, a metal
    its lone pairs as well, and any atom what it had ``before``."""

    symbols: Mapping
    before: Mapping
    metal: frozenset
    valence: Mapping
    lone_pairs: Mapping
    max_bonds: Mapping

    def _covalent(self, nb) -> int:
        return sum(self.symbols[j] in self.valence for j in nb)

    def __call__(self, i, nb, to_metal: bool) -> bool:
        """Atom ``i`` with neighbors ``nb``, for a bond to a metal or not."""
        s = self.symbols[i]
        if i in self.metal:
            return len(nb) < self.max_bonds.get(s, inf)
        most = max(self.valence[s], self.max_bonds.get(s, 0))
        in_all = len(nb) < max(most, self.valence[s] + self.lone_pairs.get(s, 0),
                               len(self.before[i]))
        if to_metal:
            return in_all
        return self._covalent(nb) < max(most, self._covalent(self.before[i])) and in_all

    def with_formed(self, formed, nb):
        """The neighbors after the bonds ``formed``; ``None`` when there is no
        room for one of them."""
        after = dict(nb)
        for i, j in formed:          # there is room for one bond each
            if not ((after[i] is nb[i] or self(i, after[i], j in self.metal))
                    and (after[j] is nb[j] or self(j, after[j], i in self.metal))):
                return None
            after[i], after[j] = after[i] | {j}, after[j] | {i}
        return after


def _breakable_units(symbols, before, metal, cuttable) -> list:
    """What breaks as one: each bond of ``cuttable``, and each pi system with
    all of its bonds to a metal."""
    units = [(b,) for b in cuttable]
    for m in sorted(metal):
        for donors in sorted({haptic_donors(m, i, symbols, before) for i in before[m]},
                             key=sorted):
            held = tuple(sorted(_pair(m, i) for i in donors))
            if len(held) > 1 and all(b in cuttable for b in held):
                units.append(held)
    return units


def _joinable_pairs(joinable, nb, before, metal, room: _Room, near) -> list:
    """Pairs of ``joinable`` atoms not bonded ``before`` that both have room
    for a bond, given the neighbors ``nb``, and are ``near``."""
    to_nonmetal = {i for i in joinable if room(i, nb[i], False)}
    to_metal = {i for i in joinable if room(i, nb[i], True)}
    return [(i, j) for i, j in combinations(sorted(to_nonmetal | to_metal), 2)
            if i in (to_metal if j in metal else to_nonmetal)
            and j in (to_metal if i in metal else to_nonmetal)
            and j not in before[i] and near(i, j)]


def enumerate_bond_edits(symbols: Mapping, bonds: Iterable, *, breaks: int = 2,
                         forms: int = 2, active: Iterable | None = None,
                         held: Iterable = (), breakable: Callable | None = None,
                         formable: Callable | None = None,
                         valence: Mapping = STANDARD_VALENCE,
                         lone_pairs: Mapping = LONE_PAIRS,
                         max_bonds: Mapping | None = None, extra_unpaired: int = 0,
                         min_ring: int = 4,
                         divalent: Iterable[str] = (),
                         operations: Iterable[Sequence[int]] = ()) -> Iterator[BondEdit]:
    """The elementary steps of a structure's connectivity.

    ``active`` -- atoms whose bonds may change (``None``: all).  ``held`` --
    atoms told apart by where they are, such as a slab's: never taken as
    interchangeable.  ``breakable(i, j)`` and ``formable(i, j)`` -- which bonds
    may break and which atoms are near enough to bond; interchangeable atoms
    count as near when one of them is.  ``max_bonds`` -- limits by element
    above the valence (``{"Si": 5}`` admits five-coordinate silicon) or on a
    metal.  ``extra_unpaired`` -- unpaired electrons a step may add: 0 keeps
    closed shells closed, 2 admits homolysis.  ``min_ring`` -- the smallest
    ring of non-metals a new bond may close.  ``divalent`` -- elements that may
    keep a lone pair and two bonds: ``("Si",)`` for silylenes.  ``operations`` --
    permutations of the atoms that leave all of this as it is: of the edits they make of
    each other one is given, its ``multiplicity`` counting them all.
    """
    divalent = check_divalent(divalent)
    if breaks < 0 or forms < 0 or breaks + forms == 0:
        raise ValueError("a step breaks or forms at least one bond")
    symbols = dict(symbols)
    lone = {i for i, s in symbols.items() if s in divalent}
    bonds = {_pair(i, j) for i, j in bonds}
    active = set(symbols) if active is None else set(active)
    before = bonded_neighbors(symbols, bonds)
    short = _Shortfalls(symbols, before, valence)
    lacking = {i for i in symbols if short[i] != (0, 0)}
    shared = shared_lone_pairs(symbols, before, {i: short[i][0] for i in lacking}, valence)
    classes = _interchangeable(symbols, before, active, set(held))
    metal = {i for i in active if symbols[i] not in valence}
    room = _Room(symbols, before, frozenset(metal), valence, lone_pairs, dict(max_bonds or {}))

    @cache
    def near(i, j):
        return formable is None or any(
            formable(a, b) for a in classes.get(i, (i,)) for b in classes.get(j, (j,)))

    seen, orbits = set(), EditOrbits(operations, classes)

    def new_edit(broken, formed, count):
        """The step, which stands for ``count``, unless an equivalent one was seen."""
        images = _images(broken, formed, classes)
        first = min(images)
        if first in seen:
            return []
        seen.add(first)
        return [BondEdit(*first, multiplicity=count * len(images))]

    rank = {i: c.index(i) for i, c in classes.items()}
    cuttable = [(i, j) for i, j in sorted(bonds)
                if i in active and j in active
                and rank.get(i, 0) < breaks and rank.get(j, 0) < breaks
                and (breakable is None or breakable(i, j))]
    units = _breakable_units(symbols, before, metal, cuttable)
    joinable = sorted(i for i in active if rank.get(i, 0) < breaks + forms)
    for n in range(breaks + 1):
        for chosen in combinations(units, n):
            broken = tuple(sorted({b for unit in chosen for b in unit}))
            if len(broken) < sum(map(len, chosen)):
                continue                  # a bond and the pi system it is part of
            alike, keeping = orbits.of(broken)
            if not alike:
                continue
            nb = dict(before)
            for i, j in broken:
                nb[i], nb[j] = nb[i] - {j}, nb[j] - {i}
            # an atom left with nothing to share must be bonded again
            bare = ({i for b in broken for i in b if i not in metal and not nb[i]}
                    if extra_unpaired == 0 else set())
            if len(bare) > 2 * forms:
                continue
            pairs = _joinable_pairs(joinable, nb, before, metal, room, near)
            for m in range(0 if n else 1, forms + 1):
                for formed in combinations(pairs, m):
                    if bare - {i for b in formed for i in b}:
                        continue
                    alike_formed, _ = orbits.of(formed, keeping)
                    if not alike_formed:
                        continue
                    after = room.with_formed(formed, nb)
                    if after is not None and _one_closed_step(
                            broken, formed, before, after, short, lacking, shared, metal,
                            extra_unpaired, min_ring, lone):
                        yield from new_edit(broken, formed, alike * alike_formed)
    for broken, formed in _slips(symbols, before, metal, active, breakable,
                                 lambda i, j: room(i, before[i], j in metal) and near(i, j)):
        alike, keeping = orbits.of(broken)
        count = alike * orbits.of(formed, keeping)[0]
        if count:
            yield from new_edit(broken, formed, count)


def _slips(symbols, neighbors, metal, active, breakable, joinable) -> Iterator[tuple]:
    """``(broken, formed)`` of every slip of a pi system on a metal."""
    for m in sorted(metal):
        for held in sorted({haptic_donors(m, i, symbols, neighbors)
                            for i in neighbors[m] if symbols[i] == "C"}, key=sorted):
            for group in slipped_donors(m, min(held), symbols, neighbors):
                broken = tuple(sorted(_pair(m, i) for i in held - group))
                formed = tuple(sorted(_pair(m, i) for i in group - held))
                if (all(i in active for i in group ^ held)
                        and (breakable is None or all(breakable(*b) for b in broken))
                        and all(joinable(i, m) for i in group - held)):
                    yield broken, formed


def _across(shared) -> dict:
    """``{end: [ends of its groups]}`` of :func:`~.valence.shared_lone_pairs`."""
    out = defaultdict(list)
    for _, ends in shared:
        for i in ends:
            out[i].append(ends)
    return out


def _one_closed_step(broken, formed, before, after, short, lacking, shared, metal,
                     extra_unpaired, min_ring, divalent) -> bool:
    """The step leaves the electrons paired, hangs together, and closes no
    ring too small.  ``short`` -- the :class:`_Shortfalls` of ``before``,
    ``lacking`` its atoms that are short, ``shared`` its shared lone pairs."""
    touched = {i for b in broken + formed for i in b}
    new = short.changed(touched, after)
    lacking_after = (lacking - touched).union(i for i in touched if new[i] != (0, 0))
    symbols, _, valence = short.of
    shared_after = shared_lone_pairs(
        symbols, after, {i: (new[i] if i in new else short[i])[0] for i in lacking_after},
        valence)
    region = _pi_region(touched, ((lacking, before, _across(shared)),
                                  (lacking_after, after, _across(shared_after))))
    short_after = {i: new[i] if i in new else short[i] for i in region}
    if (_unpaired(region, after, short_after, shared_after, divalent)
            - _unpaired(region, before, short, shared, divalent)) > extra_unpaired:
        return False
    if len(broken) + len(formed) > 1:
        links = [(i, j) for nb, less in ((before, lacking & region),
                                         (after, lacking_after & region))
                 for i in less for j in nb[i] if j in less]
        links += [tuple(ends) for _, ends in [*shared, *shared_after] if len(ends) == 2]
        if not _connected(broken + formed, links):
            return False
    return all(i in metal or j in metal
               or _ring_size(i, j, after, min_ring) >= min_ring for i, j in formed)


# ---------------------------------------------------------------------------
# on the states of a network


@dataclass(frozen=True)
class BondChange:
    """Every elementary step of a network state, as a reaction family.

    ``molecules`` -- gas molecules that may take part: one is added to the
    state and at least one bond forms between it and the surface, so that a
    precursor can exchange a ligand on arrival, without an adduct first.
    ``reach`` -- steps through bonds, contacts and proximity pairs within
    which atoms of the state may bond (counted between the two atoms, so a
    ligand and the proton it takes are two farther apart than the metal and
    the oxygen that carry them), and within which the surface atoms one
    molecule bonds to must lie; atoms that reach each other in space
    (:class:`~.states.TouchingAtoms`) are within it too.  ``bimolecular`` -- atoms that no path of
    bonds and contacts joins may bond as well: the molecules of a gas, which
    meet.  ``framework_bonds`` -- bonds inside the
    surface framework that may break all the same (a strained siloxane
    bridge).  ``roles`` -- what the state's atoms are there for, when the state
    does not say: those of the substrate, inhibitors and spectators keep their
    bonds.  The other fields are those of :func:`enumerate_bond_edits`.
    """

    molecules: tuple = ()
    breaks: int = 2
    forms: int = 2
    reach: int = 4
    bimolecular: bool = False
    max_doses: int = 1
    framework_bonds: frozenset = frozenset()
    valence: Mapping = field(default_factory=lambda: STANDARD_VALENCE, hash=False)
    lone_pairs: Mapping = field(default_factory=lambda: LONE_PAIRS, hash=False)
    max_bonds: Mapping | None = field(default=None, hash=False)
    extra_unpaired: int = 0
    min_ring: int = 4
    divalent: frozenset = frozenset()
    name: str = "bond_change"
    roles: StructureRoles | None = None

    def moves(self, state: NetworkState, ctx: MoveContext) -> Iterator:
        """``(label, state)`` of every change of bonds that ``state`` allows."""
        yield from self._moves(state, ctx, {}, (), None)
        for molecule in self.molecules:
            if doses_taken(state, molecule) >= self.max_doses:
                continue
            ids = {k: state.next_id + n for n, k in enumerate(sorted(molecule.symbols))}
            yield from self._moves(
                state, ctx, {ids[k]: s for k, s in molecule.symbols.items()},
                tuple(_pair(ids[i], ids[j]) for i, j in molecule.bonds),
                gas_species(molecule.symbols, molecule.bonds))

    def _moves(self, state, ctx, added, added_bonds, taken):
        symbols = {**state.symbols, **added}
        opened = {_pair(i, j) for i, j in self.framework_bonds}
        steps: dict = {}

        def within(i, j):
            if i not in steps:
                steps[i] = ctx.distances(state, i, self.reach)
            return j in steps[i] or ctx.may_touch(state, i, j)

        piece = ({i: n for n, atoms in enumerate(state.components()) for i in atoms}
                 if self.bimolecular else {})

        def formable(i, j):
            return (i in added or j in added or within(i, j)
                    or piece.get(i) != piece.get(j))

        def breakable(i, j):
            return (i in added or j in added or ctx.may_break(i, j)
                    or _pair(i, j) in opened)

        closed = frozenset() if self.roles is None else self.roles.protected()
        touching = {i for c in state.contacts for i in c}
        active = {i for i in symbols if ctx.may_react(i) and i not in closed}
        for edit in enumerate_bond_edits(
                symbols, [*state.bonds, *added_bonds], breaks=self.breaks,
                forms=self.forms, active=active,
                held=ctx.framework | touching, breakable=breakable,
                formable=formable, valence=self.valence, lone_pairs=self.lone_pairs,
                max_bonds=self.max_bonds, extra_unpaired=self.extra_unpaired,
                min_ring=self.min_ring, divalent=self.divalent,
                operations=state_operations(state, ctx.operations, active, opened)):
            if added:
                if not any((i in added) != (j in added) for i, j in edit.formed):
                    continue
                surface = edit.atoms - set(added)
                if not all(within(i, j) for i, j in combinations(sorted(surface), 2)):
                    continue
            if state.contacts and _exchanges_alike(
                    edit, symbols, [*state.bonds, *added_bonds], ctx.framework):
                continue           # it would read as the contact breaking
            new = state.edit(
                add_atoms=added, break_=edit.broken,
                form=[b for b in added_bonds if b not in edit.broken] + [*edit.formed],
                untouch=[c for c in state.contacts if set(c) & edit.atoms],
                gas={taken: -1} if added else None)
            label = _label(edit, symbols) + (f" [{taken.formula}(g)]" if added else "")
            for _ in range(edit.multiplicity):       # each is a path of its own
                yield label, new


def _exchanges_alike(edit: BondEdit, symbols, bonds, framework) -> bool:
    """Whether the edit only trades atoms of one element for each other, the
    same molecules before and after."""
    def elements(side):
        return sorted(tuple(sorted((symbols[i], symbols[j]))) for i, j in side)

    if elements(edit.broken) != elements(edit.formed):
        return False
    import networkx as nx
    old = {b for b in bonds if not framework.issuperset(b)} | set(edit.broken)
    graphs = []
    for side in (old, (old - set(edit.broken)) | set(edit.formed)):
        g = nx.Graph(list(side))
        nx.set_node_attributes(
            g, {i: (symbols[i], i if i in framework else None) for i in g}, "atom")
        graphs.append(g)
    return nx.is_isomorphic(*graphs, node_match=lambda a, b: a == b)


def _label(edit: BondEdit, symbols) -> str:
    def names(side):
        return " + ".join(sorted("-".join(sorted((symbols[i], symbols[j])))
                                 for i, j in side)) or "none"
    return (f"b{len(edit.broken)}f{len(edit.formed)}: "
            f"{names(edit.broken)} -> {names(edit.formed)}")
