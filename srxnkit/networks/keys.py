"""Canonical keys of states: a state named once, whatever the order of its atoms
or the symmetry operation it is seen through."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..graphs.identity import digest, refined_colorings
from ..reactions.states import NetworkState
from ..validation.verdicts import Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

__all__ = ["canonical_key"]


# ---------------------------------------------------------------------------
# canonical keys


def _wl_keys(state: NetworkState, framework, perms) -> list:
    """The key of ``state`` seen through each of ``perms`` (``None``: as it is)."""
    symbols = state.symbols
    neighbors = {i: state.neighbors[i] for i in symbols}

    def colors(perm):
        n = len(perm) if perm is not None else 0
        return [f"{s}@{int(perm[i]) if i < n else i}" if i in framework else s
                for i, s in symbols.items()]

    refined = refined_colorings([colors(p) for p in perms], neighbors,
                                state.contact_neighbors)
    ledger = repr(state.gas) + (repr(state.species) if state.species else "")
    return [digest(";".join(names) + "#" + ledger) for names in refined]


def canonical_key(state: NetworkState, framework: Iterable[int],
                  permutations: Iterable[Sequence[int]] | None = None) -> str:
    """The state's key: Weisfeiler-Lehman colors with framework atoms
    labeled by site, minimized over the slab's atom ``permutations``
    (identity when none are given)."""
    framework = frozenset(framework)
    perms = permutations if permutations else [None]
    return min(_wl_keys(state, framework, perms))


def check_permutations(root: NetworkState, framework: Iterable[int],
                       permutations: Iterable[Sequence[int]]) -> None:
    """Refuse a permutation that does not carry ``root`` and its framework onto
    themselves: it would give two different states one key.
    """
    sym = root.symbols
    keys = _wl_keys(root, framework, [None, *permutations])
    for k, p in enumerate(permutations):
        n = len(p)
        image = {int(p[i]) if i < n else i for i in framework}
        if image != set(framework):
            raise ValueError(f"permutation {k} does not map the framework onto "
                             "itself: the framework is not symmetric, or the "
                             "permutations are not of this slab")
        if any(i < n and sym.get(int(p[i])) != s for i, s in root.atoms):
            raise ValueError(f"permutation {k} sends an atom onto another element")
        if keys[k + 1] != keys[0]:
            raise ValueError(f"permutation {k} does not leave the root's bond "
                             "graph invariant: not a symmetry of this state")


def _labeled_graph(state: NetworkState, framework, perm):
    import networkx as nx
    n = len(perm) if perm is not None else 0
    g = nx.Graph()
    for i, s in state.atoms:
        site = (int(perm[i]) if i < n else i) if i in framework else None
        g.add_node(i, label=(s, site))
    g.add_edges_from(state.bonds, kind="bond")
    g.add_edges_from(state.contacts, kind="contact")
    return g


def _isomorphic(a: NetworkState, b: NetworkState, framework, permutations) -> bool:
    """Exact: is ``a``, under some permutation of the slab, ``b`` -- framework
    atoms on the same sites, the rest by element, the same gas ledger?"""
    if (a.gas != b.gas or a.species != b.species or a.composition() != b.composition()
            or len(a.contacts) != len(b.contacts)):
        return False
    from networkx.algorithms.isomorphism import GraphMatcher
    gb = _labeled_graph(b, framework, None)
    for p in permutations or [None]:
        ga = _labeled_graph(a, framework, p)
        if GraphMatcher(ga, gb, node_match=lambda x, y: x["label"] == y["label"],
                        edge_match=lambda x, y: x["kind"] == y["kind"]
                        ).is_isomorphic():
            return True
    return False


def resolved_key(child: NetworkState, key: str, states: Mapping[str, NetworkState],
                 found: dict, framework: Iterable[int],
                 perms: Iterable[Sequence[int]] | None) -> tuple:
    """The key of ``child`` among ``key``, ``key~1``, ``key~2`` ...: the first
    variant whose representative it is isomorphic to, else a new variant;
    and whether that new variant is a collision."""
    variants = [k for k in list(states) + list(found)
                if k == key or k.startswith(key + "~")]
    for k in variants:
        rep = states.get(k) or found.get(k)
        if _isomorphic(child, rep, framework, perms):
            return k, 0
    if not variants:
        return key, 0
    return f"{key}~{len(variants)}", 1


def collision_verdict(collisions: int, n_states: int) -> Verdict:
    """How many states that share a key an exact test told apart."""
    if not collisions:
        return Verdict("network.key_collision", Severity.PASS,
                       f"every merge of {n_states} states confirmed by an exact "
                       "isomorphism test", 0.0, "no Weisfeiler-Lehman collisions")
    return Verdict(
        "network.key_collision", Severity.WARN,
        f"{collisions} Weisfeiler-Lehman collisions kept apart", float(collisions),
        "no Weisfeiler-Lehman collisions",
        interpretation="Two different graphs got the same color key; they were "
                       "kept as separate states. Symmetric adsorbate rings are the "
                       "usual cause; without verify_keys they would have merged.")
