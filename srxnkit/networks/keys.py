"""Canonical keys of states: a state named once, whatever the order of its atoms
or the symmetry operation it is seen through."""

from __future__ import annotations

import hashlib

from ..evidence.verdicts import Severity, Verdict
from .states import NetworkState

__all__ = ["canonical_key"]


# ---------------------------------------------------------------------------
# canonical keys


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def _wl_key(state: NetworkState, framework, perm) -> str:
    n = len(perm) if perm is not None else 0

    def site(i):
        return int(perm[i]) if i < n else i

    color = {i: (f"{s}@{site(i)}" if i in framework else s) for i, s in state.atoms}
    classes = len(set(color.values()))
    nb, cn = state.neighbors, state.contact_neighbors
    for _ in range(max(1, len(color))):
        color = {i: _digest(color[i] + "|" + ",".join(sorted(color[j] for j in nb[i]))
                             + ("~" + ",".join(sorted(color[j] for j in cn[i]))
                                if cn[i] else ""))
                  for i in color}
        k = len(set(color.values()))
        if k == classes:
            break
        classes = k
    return _digest(";".join(sorted(color.values())) + "#" + repr(state.gas))


def canonical_key(state: NetworkState, framework, permutations=None) -> str:
    """The state's key: Weisfeiler-Lehman colors with framework atoms
    labeled by site, minimized over the slab's atom ``permutations``
    (identity when none are given)."""
    framework = frozenset(framework)
    perms = permutations if permutations else [None]
    return min(_wl_key(state, framework, p) for p in perms)


def _check_permutations(root: NetworkState, framework, permutations):
    sym = root.symbols
    for k, p in enumerate(permutations):
        n = len(p)
        image = {int(p[i]) if i < n else i for i in framework}
        if image != set(framework):
            raise ValueError(f"permutation {k} does not map the framework onto "
                             "itself: the framework is not symmetric, or the "
                             "permutations are not of this slab")
        if any(i < n and sym.get(int(p[i])) != s for i, s in root.atoms):
            raise ValueError(f"permutation {k} sends an atom onto another element")
        if _wl_key(root, framework, p) != _wl_key(root, framework, None):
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
    if (a.gas != b.gas or a.composition() != b.composition()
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


def _resolve(child, key, states, found, framework, perms) -> tuple:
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


def _collision_verdict(collisions: int, n_states: int) -> Verdict:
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
