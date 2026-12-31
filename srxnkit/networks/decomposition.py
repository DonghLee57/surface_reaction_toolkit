"""What becomes of a precursor that is already on the surface, by heat alone.

:func:`decomposition_network` takes the slab with the precursor's center on it and lists the
ways its ligands fall apart, each edge named for its mechanism
(:func:`~srxnkit.reactions.decomposition_families`).  :func:`compare_with_bond_changes` holds
the first step against every change of bonds that valence allows, and says what the mechanisms
leave out.  :func:`step_ends` builds the two ends of a band for one edge.

Which atoms react comes from the roles kept with the slab: precursor and ligands, nothing
else.  Without roles it is the ``center`` and the pieces bonded to it that are not the surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..geometry.state_structures import (
    build_structure,
    fixed_ids,
    placement_verdict,
    reads_metal_surface_bonds,
)
from ..graphs.bonds import BOND_SCALE, connected_pieces, graph_data
from ..graphs.elements import is_metal
from ..graphs.relabeling import whole_piece
from ..graphs.roles import REACTIVE_ROLES, AtomRole, StructureRoles
from ..reactions import BondChange, NetworkState, decomposition_families
from ..validation.verdicts import Severity, Verdict
from .enumeration import NetworkEdge, ReactionNetwork, enumerate_network
from .families import BOND_CHANGE
from .from_structures import roles_and_symmetry

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms

__all__ = ["StepCoverage", "compare_with_bond_changes", "decomposition_network", "step_ends"]

#: bonds between two atoms that a step without a template may join
REACH = 5


def _by_roles(roles: StructureRoles, reactive_roles) -> set:
    """The precursor and its ligands, as far as they may react."""
    return set(roles.of(AtomRole.PRECURSOR, AtomRole.LIGAND)
               - roles.protected(reactive_roles) - roles.frozen)


def _by_center(slab: Atoms, root: NetworkState, centers: set) -> set:
    """``centers`` and the pieces they hold that are not the surface: without a metal or a
    held atom, and not running through the cell."""
    x, cell, pbc = slab.get_positions(), slab.get_cell()[:], slab.get_pbc()
    held, ligands, surface = fixed_ids(slab), set(), False
    for piece in connected_pieces([i for i in root.symbols if i not in centers], root.bonds):
        inside = set(piece)
        if not any(inside & root.neighbors[c] for c in centers):
            continue
        bonds = [b for b in root.bonds if inside.issuperset(b)]
        if (inside & held or any(is_metal(root.symbols[i]) for i in piece)
                or whole_piece(x, piece, bonds, cell, pbc) is None):
            surface = True
        else:
            ligands |= inside
    if not surface:
        raise ValueError("what holds the center does not look like a surface: give the roles "
                         "of the atoms, or hold the lowest ones with FixAtoms")
    return centers | ligands


def _chosen(root: NetworkState, center: int | str | Iterable | None) -> set:
    """The atoms ``center`` names: an index, several, or every atom of an element."""
    if center is None:
        return set()
    if isinstance(center, str):
        found = {i for i, s in root.atoms if s == center}
    else:
        found = {int(center)} if not hasattr(center, "__iter__") else {int(i) for i in center}
    if not found or not found <= root.symbols.keys():
        raise ValueError(f"center {center!r} is no atom of the slab")
    return found


def decomposition_network(slab: Atoms | None, *, center: int | str | Iterable | None = None,
                          families: Iterable | str | None = None,
                          include_radicals: bool = False, max_depth: int = 1,
                          symmetry: bool = True, max_states: int = 5000,
                          scale: float = BOND_SCALE,
                          reactive_roles: Iterable = REACTIVE_ROLES,
                          roles: StructureRoles | None = None) -> ReactionNetwork:
    """The ways the precursor on ``slab`` decomposes, to ``max_depth`` steps.

    ``center`` -- its central atom, by index, several of them, or an element; needed when the
    slab has no ``roles`` (:func:`~srxnkit.graphs.roles.read_roles`), and with them a choice
    among the precursors there.  ``families`` -- in place of those of
    :func:`~srxnkit.reactions.decomposition_families`; ``"bond_change"`` for steps without
    templates.  ``include_radicals`` adds homolysis, whose edges are ``open_shell``.
    States that differ by which of several like ligands or hydrogens reacted are one; the
    edge's ``paths`` counts them.  The other keywords are those of
    :func:`~.from_structures.half_reaction_network`.

    The edges' ``family`` is the mechanism.  The atoms that keep their bonds, all but the
    precursor and its ligands, are the network's ``framework``.
    """
    # a cluster has no cell to repeat, and is taken as it is
    roles, permutations = roles_and_symmetry(slab, roles, symmetry and all(slab.pbc[:2]))
    graph = graph_data(slab, scale=scale)
    root = NetworkState.from_graph(graph["symbols"], graph["bonds"], roles=roles)
    chosen = _chosen(root, center)
    if roles is None:
        if not chosen:
            raise ValueError("say which atom is the center: the slab has no roles")
        reactive = _by_center(slab, root, chosen)
    else:
        reactive = _by_roles(roles, reactive_roles)
        if chosen:
            if not chosen <= reactive:
                raise ValueError(f"center {center!r} is not of the precursor by its role")
            reactive = _joined_to(root, reactive, chosen)
    centers = chosen or {i for i in reactive if is_metal(root.symbols[i])
                         or (roles and roles.by_atom.get(i) is AtomRole.PRECURSOR)}
    if not centers or len(reactive) == len(centers):
        raise ValueError("no precursor with ligands on this slab")
    elements = tuple(sorted({root.symbols[i] for i in centers}))
    if families == BOND_CHANGE:
        families = [BondChange(reach=REACH, min_ring=3)]
    elif families is None:
        families = decomposition_families(elements, include_radicals=include_radicals)
    framework = set(root.symbols) - reactive
    kept = [p for p in permutations or []
            if {int(p[i]) for i in framework} == framework] or None
    return enumerate_network(root, families, framework=framework, permutations=kept,
                             reactive=reactive, max_depth=max_depth, max_states=max_states,
                             reactive_roles=reactive_roles,
                             closed_shell_release=not include_radicals)


def _joined_to(root: NetworkState, reactive: set, centers: set) -> set:
    """Of ``reactive``, the ``centers`` and what is joined to them within it."""
    pieces = connected_pieces(reactive, [b for b in root.bonds if reactive.issuperset(b)])
    return {i for p in pieces if centers & set(p) for i in p}


@dataclass(frozen=True)
class StepCoverage:
    """The first steps of a network beside those that valence allows, by the key of the state
    they lead to: ``shared``; ``only_families``, made by a template and by no change of up to
    two bonds; ``only_bond_changes``, which no template makes; and the ``verdict``."""

    shared: tuple
    only_families: tuple
    only_bond_changes: tuple
    labels: dict
    verdict: Verdict


def compare_with_bond_changes(network: ReactionNetwork, *, reach: int = REACH) -> StepCoverage:
    """The steps out of the network's root beside every one that breaks and forms at most two
    bonds and leaves closed shells (:class:`~srxnkit.reactions.BondChange`).  Radical steps
    are left out.  ``labels`` -- what each step not in the network breaks and forms."""
    ctx, root = network.context, network.states[network.root]
    found = {}
    for label, moved in ctx.moves(BondChange(reach=reach, min_ring=3), root):
        after = ctx.released(moved)
        if after is not None:
            found.setdefault(network.key(after), label)
    found.pop(network.root, None)
    ours = {e.target for e in network.edges if e.source == network.root and not e.open_shell}
    missing = tuple(sorted(ours - found.keys()))
    extra = tuple(sorted(found.keys() - ours))
    verdict = Verdict(
        "decomposition.closed_shell_steps", Severity.WARN if missing else Severity.PASS,
        "every step of a template is one that valence allows", float(len(missing)),
        "0 steps that no change of up to two bonds gives",
        "; ".join(network.describe(k) for k in missing),
        blind_to="steps that break or form three bonds; the mechanisms leave out "
                 f"{len(extra)} of {len(found)} steps that valence allows")
    return StepCoverage(tuple(sorted(ours & found.keys())), missing, extra,
                        {k: found[k] for k in extra}, verdict)


def step_ends(network: ReactionNetwork, slab: Atoms, edge: NetworkEdge, *,
              lift_A: float = 0.0, normal: float | None = None) -> tuple:
    """``(initial, final, placement)`` of an ``edge`` out of the network's root: ``slab``, and
    the same atoms after the step, a molecule that leaves beside the center.  Lifted
    ``lift_A`` off the surface it is farther from its reaction, and first images to there tear
    it out before it has formed.  ``normal`` is as in
    :func:`~srxnkit.geometry.network_structures`.  Nothing is relaxed.  ``placement`` is the verdict on the bonds of the final structure
    (:func:`~srxnkit.geometry.state_structures.placement_verdict`)."""
    if edge.source != network.root:
        raise ValueError("the edge does not start at the network's root")
    root, fixed = network.states[network.root], fixed_ids(slab)
    moves = [m for m in network.moves(edge.source, edge.target) if m[0] == edge.family]
    before = moves[0][2]
    metal = dict(allow_metal_surface_bonds=reads_metal_surface_bonds(network))
    final, ids, _ = build_structure(slab, root, before, network.framework, lift_A=lift_A,
                                    normal=network.normal if normal is None else normal,
                                    fixed_ids=fixed, **metal)
    placement = placement_verdict(final, ids, before, network.framework,
                                  network.framework | fixed, **metal)
    return slab.copy(), final, placement
