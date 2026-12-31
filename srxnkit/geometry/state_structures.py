"""Structures for the states of a reaction network, built from their graphs.

A network state is a bond graph; a calculator needs positions.  The structure
of a state is built from the relaxed structure of the state it was generated
from, by one rule for every reaction family -- there is no builder per
template, so a family added later needs none either:

1. atoms keep their parent's positions; atoms that came from the gas are the
   gas molecule's, translated so the atom bonded to the surface sits one
   covalent distance above its new partner;
2. a **graph embedding** (:func:`~srxnkit.geometry.embedding.embed_graph`)
   moves the atoms that are not framework: what the parent and the state
   share keeps its lengths and angles, new bonds get their covalent
   distance, every pair the state does not bond is kept beyond where
   :mod:`srxnkit.graphs.bonds` reads a bond and off its van der Waals
   contact, and an embedding stuck in a local minimum is restarted with the
   moving pieces turned -- so the guess has the target graph before the
   calculator sees it;
3. a piece released to the gas is either dropped (the network state) or kept
   and lifted off the surface (the end of a band, which must have the same
   atoms as its start).

Atom order is the order of the state's ids, so a structure and its state are
one object in two forms, and :func:`state_of` reads the graph back from
relaxed positions -- which is how a state that does not survive relaxation
(its graph is not a minimum of the calculator) is caught.

Metal-metal contacts between an adsorbate and the surface are not read as
bonds: covalent radii of transition metals are large (Ti 1.60 A), a metal
center 3.3 A above a surface Al would count as bonded to it, and no family
forms or breaks such a bond.  Metals are the elements without a Pauling
electronegativity in :data:`srxnkit.graphs.elements.ELECTRONEGATIVITY`, as everywhere in
the half-reaction code.

**Contacts** (hydrogen bonds of a physisorbed molecule) are embedded at
:data:`HYDROGEN_BOND_A` with the donor-H...acceptor line straight, and read
back by :func:`state_of`: a piece that no covalent bond holds on the surface
keeps its shortest hydrogen bond (H on N/O/F, acceptor N/O/F, at most
:data:`HYDROGEN_BOND_MAX_A`) as a contact instead of going to the gas.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bond_lengths,
    bond_pairs,
    covalent_distance,
    graph_data,
    radii_of,
)
from ..graphs.elements import HYDROGEN_BOND_A, HYDROGEN_BOND_ELEMENTS, is_metal
from ..graphs.roles import StructureRoles, attach_roles, molecule_roles
from ..numerics import minimum_image, parallel_tree
from ..reactions import GasSpecies, NetworkState, gas_species, named_ledger, release
from ..validation.verdicts import Severity, Verdict
from .embedding import embed_graph

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from ase import Atoms

__all__ = ["EMBEDDING_RESTARTS", "HYDROGEN_BOND_A", "HYDROGEN_BOND_MAX_A",
           "build_structure", "fixed_ids", "gas_change", "has_place", "held_ids", "ids_of",
           "molecule_of", "network_structures", "placement_verdict",
           "reads_metal_surface_bonds",
           "roles_of_state", "species_of", "state_of", "taken_molecule"]

#: the longest H...acceptor distance read back as a contact, A
HYDROGEN_BOND_MAX_A = 2.5

#: restarts of an embedding that is not sound (:func:`embed_graph`)
EMBEDDING_RESTARTS = 8
#: states from which on other processes are started: one took 30 to 200 ms, starting
#: processes a second
LEAST_STATES = 32


def ids_of(state: NetworkState) -> list:
    """The ids of the atoms of ``state``, in its order."""
    return [i for i, _ in state.atoms]


def state_of(atoms: Atoms, ids: Sequence[int], gas: Mapping | Iterable = (),
             framework: Iterable[int] | None = None, *, scale: float = BOND_SCALE,
             released: bool = True,
             allow_metal_surface_bonds: bool = False) -> NetworkState:
    """The network state of a structure whose atom ``k`` has id ``ids[k]``.

    With ``framework``: metal-metal contacts involving a non-framework atom
    are dropped unless ``allow_metal_surface_bonds=True`` (for bare metal
    substrates where an adsorbate metal binds directly to slab metal atoms),
    and (``released``) pieces off the surface go to the gas ledger as the
    network would put them.  ``gas`` is the exchange so far, a state's
    ``ledger``."""
    symbols = atoms.get_chemical_symbols()
    pairs = bond_pairs(atoms.get_positions(), symbols, atoms.get_cell(),
                       atoms.get_pbc(), scale=scale)
    if framework is not None and not allow_metal_surface_bonds:
        fw = frozenset(framework)
        pairs = [(a, b) for a, b in pairs
                 if not (is_metal(symbols[a]) and is_metal(symbols[b])
                         and not (ids[a] in fw and ids[b] in fw))]
    st = NetworkState.from_graph(
        {int(i): s for i, s in zip(ids, symbols)},
        [(ids[a], ids[b]) for a, b in pairs], dict(gas))
    if framework is not None:
        st = _with_contacts(st, atoms, ids, frozenset(framework))
    return release(st, framework) if (released and framework is not None) else st


def _with_contacts(st: NetworkState, atoms, ids, framework) -> NetworkState:
    """Give every piece off the surface its shortest hydrogen bond to the
    rest, when one is within :data:`HYDROGEN_BOND_MAX_A`."""
    pieces = [p for p in st.components() if not p & framework]
    if not pieces:
        return st
    index = {int(i): k for k, i in enumerate(ids)}
    x, cell, pbc = atoms.get_positions(), atoms.get_cell(), atoms.get_pbc()
    sym, nb = st.symbols, st.neighbors
    donor_h = {i for i, s in st.atoms
               if s == "H" and len(nb[i]) == 1
               and sym[next(iter(nb[i]))] in HYDROGEN_BOND_ELEMENTS}
    acceptors = {i for i, s in st.atoms if s in HYDROGEN_BOND_ELEMENTS}
    touch = []
    for piece in pieces:
        best = None
        for h in donor_h:
            for a in acceptors:
                if (h in piece) == (a in piece) or a in nb[h]:
                    continue
                d = minimum_image(x[index[a]] - x[index[h]], cell, pbc)
                r = float(np.linalg.norm(d))
                if r <= HYDROGEN_BOND_MAX_A and (best is None or r < best[0]):
                    best = (r, a, h)
        if best is not None:
            touch.append(best[1:])
    return st.edit(touch=touch) if touch else st


def state_of_graph_without_metal_contacts(state: NetworkState, framework: Iterable[int],
                                          *,
                                          allow_metal_surface_bonds: bool = False) -> frozenset:
    """The state's bonds without metal-metal contacts that involve a
    non-framework atom -- what :func:`state_of` can read back."""
    if allow_metal_surface_bonds:
        return state.bonds
    sym = state.symbols
    return frozenset((i, j) for i, j in state.bonds
                     if not (is_metal(sym[i]) and is_metal(sym[j])
                             and not (i in framework and j in framework)))


def _embedded(positions, symbols, bonds, mobile, cell, pbc, contacts,
              yielding=(), roles=None) -> np.ndarray:
    """Positions with the graph ``bonds`` (:func:`embed_graph`); ``contacts``
    -- ``(acceptor, H)`` index pairs held at :data:`HYDROGEN_BOND_A`, the H's
    donor on the far side of the H; ``yielding`` -- substrate atoms that move
    as well when the bonds cannot be had with them where they are."""
    r = radii_of(symbols)
    donors: dict = {}
    for i, j in bonds:
        donors.setdefault(i, []).append(j)
        donors.setdefault(j, []).append(i)
    held = {}
    for a, h in contacts:
        if symbols[a] == "H":
            a, h = h, a
        held[a, h] = HYDROGEN_BOND_A
        for dn in donors.get(h, ()):
            held[a, dn] = HYDROGEN_BOND_A + r[h] + r[dn]
    def embedded(moving):
        return embed_graph(positions, symbols, bonds, moving, cell=cell, pbc=pbc,
                           contacts=held, restarts=EMBEDDING_RESTARTS,
                           roles=roles)

    got = embedded(mobile)
    if yielding and (got.missing or got.extra):
        freed = embedded(sorted({*mobile, *yielding}))
        if len(freed.missing + freed.extra) < len(got.missing + got.extra):
            got = freed
    return got.positions


def _free_direction(x, a, neighbors, normal, cell, pbc) -> np.ndarray:
    """The unit vector from atom ``a`` on the ``normal`` side farthest in
    angle from its bonds: where a new partner fits."""
    bonds = [minimum_image(x[j] - x[a], cell, np.asarray(pbc, bool)) for j in neighbors]
    bonds = [b / np.linalg.norm(b) for b in bonds if np.linalg.norm(b) > 1e-9]
    best, best_cos = np.array([0.0, 0.0, normal]), np.inf
    for theta in np.linspace(0.0, np.deg2rad(80.0), 9):
        for phi in np.linspace(0.0, 2 * np.pi, 12, endpoint=False):
            u = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                          normal * np.cos(theta)])
            worst = max((float(u @ b) for b in bonds), default=-1.0)
            if worst < best_cos - 1e-9:
                best, best_cos = u, worst
    return best


def _yielding(parent_state, target, framework, fixed_ids) -> list:
    """The non-metal framework atoms, not fixed, on a surface atom with a new
    partner: they make room for it when they have to."""
    fixed = set(fixed_ids)
    return sorted({j for i in framework & set(ids_of(target))
                   if target.neighbors[i] - parent_state.neighbors[i]
                   for j in target.neighbors[i]
                   if j in framework and j not in fixed
                   and not is_metal(target.symbols[j])})


def held_ids(parent_state: NetworkState, target: NetworkState, framework: Iterable[int],
             fixed_ids: Iterable[int] = ()) -> frozenset:
    """The ids of ``target`` that :func:`build_structure` does not move."""
    still = (frozenset(framework) | set(fixed_ids)) & set(ids_of(target))
    return still - set(_yielding(parent_state, target, framework, fixed_ids))


#: directions tried around a held atom for a place (:func:`has_place`)
_DIRECTIONS = 2000


def has_place(x: np.ndarray, symbols: Sequence[str], atom: int, partners: Sequence[int],
              others: Sequence[int], cell: np.ndarray, pbc: np.ndarray) -> bool:
    """Whether any point is within a bond of every one of ``partners`` and
    beyond one of every one of ``others``, atoms that do not move, for
    ``atom``: necessary for its bonds, whatever finds the place.  All are rows of the
    positions ``x``, whose elements are ``symbols``; where ``atom`` is does not matter."""
    k = np.arange(_DIRECTIONS) + 0.5                      # even over the sphere
    polar, turn = np.arccos(1 - 2 * k / _DIRECTIONS), np.pi * (1 + 5**0.5) * k
    sphere = np.column_stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar),
                              np.cos(polar)])
    reach = BOND_SCALE * bond_lengths(symbols, [symbols[atom]])[:, 0]
    points = np.concatenate([x[partners[0]] + s * reach[partners[0]] * sphere
                             for s in (0.7, 0.8, 0.9, 0.99)])

    def distance(some):
        return np.linalg.norm(minimum_image(points[:, None] - x[some][None], cell, pbc),
                              axis=-1)
    free = np.all(distance(partners) < reach[partners], axis=1)
    if len(others):
        free &= np.all(distance(others) > reach[others], axis=1)
    return bool(free.any())


def placement_verdict(atoms: Atoms, ids: Sequence[int], target: NetworkState,
                      framework: Iterable[int], held: Iterable[int], *,
                      allow_metal_surface_bonds: bool = False) -> Verdict:
    """``network.placement``: whether ``atoms`` (rows ``ids``) have the bonds
    of ``target``, and if not which are wrong and why.

    ``held`` -- the ids that did not move when the structure was built.  An
    atom that cannot have its bonds wherever it is put, because of the held
    ones, is named: only letting some of those move helps, not another start.
    """
    framework, held = frozenset(framework), frozenset(held)
    got = state_of(atoms, ids, target.ledger, framework, released=False,
                   allow_metal_surface_bonds=allow_metal_surface_bonds).bonds
    want = state_of_graph_without_metal_contacts(
        target, framework, allow_metal_surface_bonds=allow_metal_surface_bonds)
    if got == want:
        return Verdict("network.placement", Severity.PASS,
                       "the structure has the bonds of its state", 0.0, "0 wrong bonds",
                       blind_to="strain and contacts that are not bonds")
    index = {i: k for k, i in enumerate(ids)}
    x, symbols = atoms.get_positions(), atoms.get_chemical_symbols()
    cell, pbc = atoms.cell[:], np.asarray(atoms.get_pbc(), bool)

    def named(i):
        return f"{symbols[index[i]]}{i}"

    def listed(bonds):
        return ", ".join(
            f"{named(i)}-{named(j)} "
            f"({np.linalg.norm(minimum_image(x[index[j]] - x[index[i]], cell, pbc)):.2f} A)"
            for i, j in sorted(bonds))
    wrong = {i for b in got ^ want for i in b}
    nowhere = []
    for i in sorted(wrong - held):
        partners = {b for pair in want if i in pair for b in pair if b != i} & held
        if not partners:
            continue
        others = [j for j in sorted(held - partners) if allow_metal_surface_bonds
                  or not (is_metal(target.symbols[i]) and is_metal(target.symbols[j]))]
        if not has_place(x, symbols, index[i], [index[j] for j in sorted(partners)],
                          [index[j] for j in others], cell, pbc):
            nowhere.append(named(i))
    detail = [f"missing: {listed(want - got)}" if want - got else "",
              f"not in the state: {listed(got - want)}" if got - want else "",
              f"held: {', '.join(map(named, sorted(wrong & held)))}" if wrong & held else "",
              f"no place among the held atoms for: {', '.join(nowhere)}" if nowhere else ""]
    return Verdict(
        "network.placement", Severity.FAIL, "the structure has the bonds of its state",
        float(len(got ^ want)), "0 wrong bonds", "; ".join(d for d in detail if d),
        interpretation=(
            "The held atoms leave no point where these atoms would have their bonds and "
            "no others: the state does not exist beside them.  Let the surface atoms "
            "named move (not metals: they make room by themselves when not fixed), or "
            "leave the state out." if nowhere else
            "There is a place for each atom taken alone, but the embedding did not find "
            "one for all of them: a crowded site.  A relaxation from here starts from "
            "another graph."),
        blind_to="" if nowhere else "whether the atoms fit together, not one by one")


def build_structure(parent: Atoms, parent_state: NetworkState, target: NetworkState,
                    framework: Iterable[int], *, molecule: Atoms | None = None,
                    normal: float = 1.0, lift_A: float = 0.0,
                    fixed_ids: Iterable[int] = (),
                    allow_metal_surface_bonds: bool = False) -> tuple:
    """The structure of ``target`` from the relaxed ``parent`` (atoms in the
    order of ``parent_state``'s ids).

    ``molecule`` -- the gas molecule (ASE ``Atoms``) whose atom ``k`` is the
    target's id ``parent_state.next_id + k``, when the move took one from the
    gas.  ``lift_A > 0`` keeps the pieces that reach no framework atom and
    lifts them that far along the normal (``+1`` top, ``-1`` bottom;
    :data:`~srxnkit.geometry.exchange.LIFT_A` is the usual choice); otherwise ``target`` must already be
    released.  ``fixed_ids`` are frozen
    (``FixAtoms``).  The rest of the framework stays where it is too, but for
    the non-metal atoms bonded to a surface atom that gets a new partner: they
    move when there is no room for it beside them.  Returns ``(atoms, ids, mismatched_bonds)``, the last the
    bonds the embedded guess has that the target has not, and back;
    :func:`placement_verdict` says which and why.  Roles of ``target`` go with the
    atoms (:func:`~srxnkit.graphs.roles.read_roles`).
    """
    from ase import Atoms
    from ase.constraints import FixAtoms
    framework = frozenset(framework)
    p_ids = ids_of(parent_state)
    x_parent = {i: parent.get_positions()[k] for k, i in enumerate(p_ids)}
    ids = ids_of(target)
    base = parent_state.next_id
    added = [i for i in ids if i not in x_parent]
    x = {i: x_parent[i] for i in ids if i in x_parent}
    if added:
        if molecule is None:
            raise ValueError("the move took a molecule from the gas: give it")
        xm = molecule.get_positions()
        bonded = next(((m, a) for m in added for a in target.neighbors[m]
                       if a in x_parent), None)
        touch = next(((m, a) for m in added for a in target.contact_neighbors[m]
                      if a in x_parent), None)
        if bonded is None and touch is not None:
            m, a = touch
            u = _free_direction(x_parent, a, parent_state.neighbors[a], normal,
                                parent.get_cell(), parent.get_pbc())
            if target.symbols[a] == "H":       # the surface H points to it
                (dn,) = parent_state.neighbors[a]
                u = minimum_image(x_parent[a] - x_parent[dn], parent.get_cell(),
                             np.asarray(parent.get_pbc(), bool))
                u = u / np.linalg.norm(u)
            shift = x_parent[a] + u * HYDROGEN_BOND_A - xm[m - base]
        elif bonded is None:
            top = max(v[2] for v in x.values())
            shift = np.array([0.0, 0.0, top + 3.0 * normal]) - xm.mean(axis=0)
        else:
            m, a = bonded
            d = covalent_distance(target.symbols[m], target.symbols[a])
            u = _free_direction(x_parent, a, parent_state.neighbors[a], normal,
                                parent.get_cell(), parent.get_pbc())
            shift = x_parent[a] + u * d - xm[m - base]
        for i in added:
            x[i] = xm[i - base] + shift
    symbols = [target.symbols[i] for i in ids]
    index = {i: k for k, i in enumerate(ids)}
    pos = np.array([x[i] for i in ids])
    bonds = [(index[i], index[j]) for i, j in target.bonds]
    mobile = [index[i] for i in ids if i not in framework and i not in set(fixed_ids)]
    cell, pbc = parent.get_cell(), parent.get_pbc()
    contacts = [(index[i], index[j]) for i, j in target.contacts]
    yielding = [index[j] for j in _yielding(parent_state, target, framework, fixed_ids)]
    roles = roles_of_state(target)
    if roles is not None:
        roles = roles.renumbered(index)
    pos = _embedded(pos, symbols, bonds, mobile, cell, pbc, contacts, yielding,
                    roles)
    if lift_A > 0.0:
        for piece in target.components():
            if piece & framework:
                continue
            rows = [index[i] for i in piece]
            pos[rows] += np.array([0.0, 0.0, normal * lift_A])
        pos = _embedded(pos, symbols, bonds, mobile, cell, pbc, contacts, yielding,
                    roles)
    atoms = Atoms(symbols, positions=pos, cell=cell, pbc=pbc)
    attach_roles(atoms, roles)
    frozen = [index[i] for i in fixed_ids if i in index]
    if frozen:
        atoms.set_constraint(FixAtoms(indices=frozen))
    got = state_of(atoms, ids, target.ledger, framework, released=False,
                   allow_metal_surface_bonds=allow_metal_surface_bonds)
    want = state_of_graph_without_metal_contacts(
        target, framework, allow_metal_surface_bonds=allow_metal_surface_bonds)
    mismatch = len(got.bonds ^ want)
    return atoms, ids, mismatch


def roles_of_state(state: NetworkState) -> StructureRoles | None:
    """The roles of every atom of ``state`` by id: those it has, and for a
    molecule that came from the gas its own
    (:func:`~srxnkit.graphs.roles.molecule_roles`); ``None`` when it has none."""
    if state.roles is None:
        return None
    ids = set(ids_of(state))
    roles = state.roles.renumbered({i: i for i in state.roles.by_atom if i in ids})
    new = {i: s for i, s in state.atoms if i not in roles.by_atom}
    if not new:
        return roles
    return roles.joined(molecule_roles(
        new, [b for b in state.bonds if b[0] in new and b[1] in new]))


def fixed_ids(atoms: Atoms) -> set:
    """The atoms ``FixAtoms`` holds: indices, which are ids for a root slab."""
    from ase.constraints import FixAtoms
    out = set()
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            out |= {int(i) for i in c.index}
    return out


def gas_change(before: NetworkState, after: NetworkState) -> dict:
    """``{name: change}`` of the gas from ``before`` to ``after``: a name is a
    formula, or tells isomers of it apart (:func:`~srxnkit.reactions.named_ledger`)."""
    return named_ledger(_change(before, after))


def _change(before: NetworkState, after: NetworkState) -> dict:
    d = Counter(after.ledger)
    d.subtract(before.ledger)
    return {k: n for k, n in d.items() if n}


def molecule_of(species: str | GasSpecies | None, molecules: dict) -> Atoms | None:
    """The structure of a gas ``species`` among ``molecules``
    (``{name: Atoms}``): the one with its bond graph, whatever its name, or
    else the one named by its formula; ``None`` without either."""
    if isinstance(species, GasSpecies):
        for atoms in molecules.values():
            if species_of(atoms) == species:
                return atoms
        return molecules.get(species.formula)
    return molecules.get(species)


def species_of(atoms: Atoms) -> GasSpecies:
    """The gas species of a molecule's structure."""
    graph = graph_data(atoms)
    return gas_species(graph["symbols"], graph["bonds"])


def taken_molecule(source: NetworkState, target: NetworkState) -> GasSpecies | None:
    """The gas species a move took, if any."""
    taken = [k for k, n in _change(source, target).items() if n < 0]
    if len(taken) > 1:
        raise ValueError(f"a move took several molecules: {taken}")
    return taken[0] if taken else None


def reads_metal_surface_bonds(network: Any) -> bool:
    """Whether ``network`` reads an adsorbate metal touching a framework
    metal as bonded (set by ``enumerate_network``)."""
    return getattr(network.context, "allow_metal_surface_bonds", False)


def network_structures(network: Any, slab: Atoms, molecules: dict, *,
                       normal: float | None = None, n_workers: int = 1) -> dict:
    """The starting structure of every state, nothing relaxed: each built from
    its parent's guess (:func:`build_structure`).

    ``slab`` is the root's structure (its atom ``k`` is id ``k``);
    ``molecules`` -- ``{formula: Atoms}`` of every molecule a move takes from
    the gas (:func:`molecule_of`).  ``normal`` -- 1.0 when the gas is above, -1.0
    below; by default as in ``network``.  Returns ``{key: dict(atoms, ids, mismatched,
    changed, placement)}``: ``mismatched`` the bonds the guess has that the
    state has not, and back, ``placement`` which they are and why
    (:func:`placement_verdict`);
    ``changed`` the ids that came from the gas or whose bonds differ from the
    root's -- the atoms the state is about.  ``n_workers`` processes build
    them, each state once its parent's is there, from :data:`LEAST_STATES` on;
    the result is the same.
    """
    normal = network.normal if normal is None else normal
    fixed = fixed_ids(slab)
    root = network.states[network.root]
    root_bonds = root.neighbors
    out = {network.root: dict(atoms=slab.copy(), ids=ids_of(root), mismatched=0,
                              changed=[], placement=placement_verdict(
                                  slab, ids_of(root), root, network.framework,
                                  network.framework,
                                  allow_metal_surface_bonds=reads_metal_surface_bonds(
                                      network)))}
    parents = {k: network.parents[k] for k in network.states if k != network.root}
    return parallel_tree(_built_state, parents, out, network, molecules, normal, fixed,
                         root_bonds, n_workers=n_workers, min_items=LEAST_STATES)


def _built_state(network, molecules, normal, fixed, root_bonds, key, parent) -> dict | None:
    """The entry of ``key`` in :func:`network_structures`, from its parent's."""
    moves = network.moves(network.parents[key], key)
    if not moves:
        return None
    _, _, _, after = moves[0]
    src = network.states[network.parents[key]]
    taken = taken_molecule(src, after)
    atoms, ids, mismatch = build_structure(
        parent["atoms"], src, after, network.framework,
        molecule=molecule_of(taken, molecules), normal=normal,
        fixed_ids=fixed, allow_metal_surface_bonds=reads_metal_surface_bonds(network))
    placement = placement_verdict(
        atoms, ids, after, network.framework,
        held_ids(src, after, network.framework, fixed),
        allow_metal_surface_bonds=reads_metal_surface_bonds(network))
    now = after.neighbors
    changed = [i for i in ids if i not in root_bonds or root_bonds[i] != now[i]]
    return dict(atoms=atoms, ids=ids, mismatched=mismatch, changed=changed,
                placement=placement)
