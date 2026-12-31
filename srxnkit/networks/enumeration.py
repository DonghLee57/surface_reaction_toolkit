"""The reaction network: its states and edges, their enumeration from a root by
the families, the atom balance, and pruning by energy."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import TYPE_CHECKING

from ..graphs.roles import REACTIVE_ROLES, StructureRoles
from ..numerics import settings_from
from ..reactions.edit_symmetry import operations_keeping_reach
from ..reactions.gas_families import gas_valid, radical_valid
from ..reactions.states import (
    DEFAULT_MAX_DEGREE,
    MoveContext,
    NetworkState,
    check_divalent,
    named_ledger,
)
from ..validation.verdicts import Severity, Verdict
from .keys import canonical_key, check_permutations, collision_verdict, resolved_key
from .network_settings import EnumerationSettings

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from ..reactions.states import Molecule, TouchingAtoms

__all__ = [
    "NetworkEdge",
    "ReactionNetwork",
    "atom_balance",
    "enumerate_gas_network",
    "enumerate_network",
    "prune",
]


# ---------------------------------------------------------------------------
# networks


@dataclass
class NetworkEdge:
    """One step of a network: which family made it, between which states."""

    source: str           # canonical key
    target: str
    family: str           # template name
    label: str
    paths: int            # equivalent moves from the source's representative
    depth: int            # depth of the source
    #: its family makes radicals: an energy needs a calculator with spin
    open_shell: bool = False


@dataclass
class ReactionNetwork:
    """States by canonical key, the edges between them, and the verdicts of
    the checks run on them."""

    root: str
    states: dict
    depth: dict
    edges: list
    framework: frozenset
    verdicts: list = field(default_factory=list)
    truncated: bool = False
    #: the state each state was first generated from (its ids follow that move)
    parents: dict = field(default_factory=dict)
    #: what regenerates a move: templates, context, permutations
    templates: list = field(default_factory=list, repr=False)
    context: object = field(default=None, repr=False)
    permutations: list = field(default_factory=list, repr=False)
    #: keys worked out so far, by state: the same moves are asked for again
    known_keys: dict = field(default_factory=dict, repr=False, compare=False)
    #: the way from the face that reacts to the gas, along z: 1.0 for the top, -1.0 for the bottom
    normal: float = 1.0

    @cached_property
    def names(self) -> dict:
        """``"*"`` for the root, ``"S1"``, ``"S2"`` ... in discovery order."""
        out, n = {}, 0
        for key in self.states:
            if key == self.root:
                out[key] = "*"
            else:
                n += 1
                out[key] = f"S{n}"
        return out

    def describe(self, key: str) -> str:
        """A state in a line: its name, what is adsorbed, and what the gas gained or
        lost.
        """
        st = self.states[key]
        gas = " ".join(f"{'+' if n > 0 else ''}{n} {f}(g)" for f, n in named_ledger(st.ledger).items())
        return f"{self.names[key]}: {st.adsorbate_formula(self.framework)}* {gas}".rstrip()

    def find(self, predicate: Callable) -> list:
        """The keys of the states of which ``predicate(state)`` is true."""
        return [k for k, s in self.states.items() if predicate(s)]

    def path(self, key: str) -> list:
        """Keys from the root's first child to ``key`` along the moves that
        first generated each state -- a shortest route in steps."""
        if key not in self.states:
            raise KeyError(key)
        out = []
        while key != self.root:
            out.append(key)
            key = self.parents[key]
        return out[::-1]

    def routes(self, target: str, max_steps: int) -> list:
        """Every route from the root to ``target`` in at most ``max_steps``
        moves that visits no state twice: lists of :class:`NetworkEdge`,
        shortest first. Two edges between the same states by different
        families or labels are two routes -- two mechanisms. One move is the
        direct step; a longer route passes through intermediates (a relay: a
        group parked on a third atom, or a proton handed on). Each route's
        states are ``[e.target for e in route]``; replay it with
        ``replay([e.target for e in route])`` for one set of atom ids."""
        if target not in self.states:
            raise KeyError(target)
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        out_edges: dict = {}
        for e in self.edges:
            out_edges.setdefault(e.source, []).append(e)
        found = []

        def walk(node, trail, seen):
            if node == target and trail:
                found.append(list(trail))
                return
            if len(trail) == max_steps:
                return
            for e in out_edges.get(node, []):
                if e.target not in seen:
                    walk(e.target, [*trail, e], seen | {e.target})
        walk(self.root, [], {self.root})
        return sorted(found, key=len)

    def replay(self, path: Sequence[str]) -> list:
        """The moves along ``path`` (keys from the root, :meth:`path`) on one
        set of atom ids: ``(family, label, before, moved, after)`` per step --
        the state before, the state just after the move with nothing yet
        released (what a drawing of the step shows), and the state after.
        Each step starts from the previous ``after``, not from the target's
        representative, so ids are consistent along the whole route."""
        cur, steps = self.states[self.root], []
        for target in path:
            for tmpl in self.templates:
                hit = None
                for label, moved in self.context.moves(tmpl, cur):
                    after = self.context.released(moved)
                    if after is not None and self.key(after) == target:
                        hit = (tmpl.name, label, cur, moved, after)
                        break
                if hit:
                    break
            else:
                raise ValueError(f"no move from {self.names.get(self.key(cur), '?')} "
                                 f"reaches {self.names.get(target, target)}")
            steps.append(hit)
            cur = hit[4]
        return steps

    def key(self, state: NetworkState) -> str:
        """The canonical key of ``state``, also of one that is not in the network."""
        if state not in self.known_keys:
            self.known_keys[state] = canonical_key(state, self.framework, self.permutations)
        return self.known_keys[state]

    def moves(self, source: str, target: str | None = None) -> list:
        """The moves out of the representative of ``source`` (onto ``target``
        when given), regenerated: ``(family, label, before, after)`` with
        ``before`` the state before any piece is released to the gas -- the
        same atoms as ``source`` plus what came from the gas, which is what
        the end of a band needs -- and ``after`` the network state.  ``after``
        has the source's ids, so it is the target's state *as reached from
        this source*, not necessarily its representative."""
        st, out = self.states[source], []
        for tmpl in self.templates:
            for label, before in self.context.moves(tmpl, st):
                after = self.context.released(before)
                if after is None:
                    continue
                if target is None or self.key(after) == target:
                    out.append((tmpl.name, label, before, after))
        return out

def atom_balance(states: Mapping[str, NetworkState],
                 reference: NetworkState) -> Verdict:
    """``law.atom_balance``: every state's atoms plus gas ledger equal the
    root's composition."""
    ref = reference.balance()
    off = {}
    for key, st in states.items():
        b = st.balance()
        if b != ref:
            diff = Counter(b)
            diff.subtract(ref)
            off[key[:8]] = {el: n for el, n in diff.items() if n}
    worst = float(max((abs(n) for d in off.values() for n in d.values()), default=0))
    expected = "atoms in the cell + atoms in the gas ledger = the root's atoms"
    if not off:
        return Verdict("law.atom_balance", Severity.PASS,
                       f"all {len(states)} states conserve atoms", worst, expected)
    return Verdict(
        "law.atom_balance", Severity.LAW,
        f"{len(off)} of {len(states)} states do not conserve atoms", worst,
        expected, f"element excess by state: {off}",
        interpretation="A reaction family created or lost atoms instead of "
                       "rewriting bonds and exchanging whole molecules with the "
                       "gas. The template is wrong, and every state generated "
                       "from an unbalanced one is unbalanced too.",
        blind_to="whether the bonds formed are chemically sensible: balance "
                 "holds for any rewiring")


def _mutual_pairs(pairs, root: NetworkState) -> dict:
    """``{atom: atoms near it}`` of the ``proximity`` pairs of ``root``."""
    near: dict = {}
    for i, j in pairs:
        i, j = int(i), int(j)
        if i == j or i not in root.symbols or j not in root.symbols:
            raise ValueError(f"proximity ({i}, {j}) is not between two root atoms")
        near.setdefault(i, set()).add(j)
        near.setdefault(j, set()).add(i)
    return {k: frozenset(v) for k, v in near.items()}


@dataclass
class _OneStep:
    """What one more step leads to: the states ``found`` by key, the state each
    was first reached from (``origin``), how often and as what every edge
    ``(source, target, family)`` occurs."""

    found: dict = field(default_factory=dict)
    origin: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    labels: dict = field(default_factory=dict)
    collisions: int = 0


def _one_step(frontier, states, templates, ctx, *, key_of, valid, verify) -> _OneStep:
    """Every move of ``templates`` from the states of ``frontier``."""
    out = _OneStep()
    for src in frontier:
        st = states[src]
        for tmpl in templates:
            last = ck = None
            for label, before in ctx.moves(tmpl, st):
                if before is last:           # one more path to the same state
                    if ck not in (None, src):
                        out.counts[(src, ck, tmpl.name)] += 1
                    continue
                last, ck = before, None
                child = ctx.released(before)
                if child is None or (valid is not None and not valid(child)):
                    continue
                ck, new_collision = verify(child, key_of(child), out.found)
                out.collisions += new_collision
                if ck == src:
                    continue
                out.counts[(src, ck, tmpl.name)] += 1
                out.labels.setdefault((src, ck, tmpl.name), label)
                if ck not in states and ck not in out.found:
                    out.found[ck] = child
                    out.origin[ck] = src
    return out


def _kept_states(found: dict, n_known: int, depth: int, *, beam, score,
                 max_states: int) -> tuple:
    """``(keys, verdicts)``: the states of ``found`` that ``beam`` and
    ``max_states`` leave, and a verdict for each that left some out."""
    new, verdicts = list(found), []
    if beam is not None and len(new) > beam:
        order = {k: n for n, k in enumerate(new)}
        ranked = sorted(new, key=lambda k: ((score(found[k]) if score else 0.0), order[k]))
        verdicts.append(Verdict(
            "network.beam", Severity.INFO,
            f"depth {depth}: kept {beam} of {len(new)} new states", float(len(new)),
            f"at most {beam} per depth",
            "dropped by score" if score else "dropped in discovery order",
            blind_to="channels through the dropped states"))
        new = ranked[:beam]
    room = max_states - n_known
    if len(new) > room:
        verdicts.append(Verdict(
            "network.size", Severity.WARN,
            f"stopped at {max_states} states, depth {depth}", float(n_known + len(new)),
            f"<= {max_states} states",
            interpretation="The families branch faster than the depth "
                           "allows; narrow the reactive atoms, lower the "
                           "depth, or give a beam with a cheap score."))
        new = new[:max(room, 0)]
    return new, verdicts


def enumerate_network(root: NetworkState, templates: Iterable | None, *,
                      framework: Iterable[int] | None,
                      permutations: Iterable[Sequence[int]] | None = None,
                      reactive: Iterable[int] | None = None, max_depth: int = 2,
                      beam: int | None = None, score: Callable | None = None,
                      max_states: int = 5000, max_degree: dict | None = None,
                      verify_keys: bool = False, proximity: Iterable[tuple] = (),
                      release: bool = True, closed_shell_release: bool = True,
                      allow_metal_surface_bonds: bool = False,
                      valid: Callable | None = None,
                      touching_atoms: TouchingAtoms | None = None,
                      exchanges: Mapping | None = None,
                      reactive_roles: Iterable = REACTIVE_ROLES,
                      roles: StructureRoles | None = None,
                      options: EnumerationSettings | None = None) -> ReactionNetwork:
    """Apply ``templates`` breadth first from ``root`` to ``max_depth``.

    ``framework`` -- ids of the atoms that hold the surface in place (the
    slab without its mobile terminal atoms): a piece not reaching them is gas,
    and they are labeled by site in the canonical key.  ``permutations`` --
    the slab's operations as atom permutations over the root's ids (ids
    beyond their length are left in place); each is checked to be a symmetry
    of the root.  ``reactive`` -- root ids allowed to take part in a move
    (``None``: all); atoms from the gas always may.
    ``proximity`` -- pairs of root ids that count as one step for every
    family's ``reach`` without being bonds (neighboring groups that are close
    in space but far through the slab).
    ``touching_atoms`` -- those that reach each other in space, which
    :class:`~srxnkit.reactions.BondChange` joins however far apart they are through
    bonds.  ``exchanges`` -- ``{atom of the slab: atoms it holds}``: each may trade its
    bond to one of them for one new bond, whatever its role.
    ``roles`` -- what the root's atoms are there for, by id (default: those the
    root has).  Atoms of a role not in ``reactive_roles`` (substrate, inhibitor,
    spectator) keep their bonds, hold their place like the framework, and are in
    the way of what is built beside them.

    The other keywords are those of
    :class:`~.network_settings.EnumerationSettings`, which says what each does; given as
    ``options``, they are not given here.
    """
    opt = settings_from(EnumerationSettings, options, dict(
        max_depth=max_depth, beam=beam, score=score, max_states=max_states,
        max_degree=max_degree, verify_keys=verify_keys, release=release,
        closed_shell_release=closed_shell_release,
        allow_metal_surface_bonds=allow_metal_surface_bonds, valid=valid,
        reactive_roles=reactive_roles))
    if roles is not None:
        root = replace(root, roles=roles)
    protected = (frozenset() if root.roles is None
                 else root.roles.protected(opt.reactive_roles))
    framework = frozenset(int(i) for i in framework) | protected
    near = _mutual_pairs(proximity, root)
    perms = [list(map(int, p)) for p in (permutations or [])]
    if perms:
        check_permutations(root, framework, perms)
        if root.roles is not None and not all(map(root.roles.kept_by, perms)):
            raise ValueError("a permutation takes an atom onto one of another role: "
                             "give only the operations that keep the roles")
    exchanges = {int(i): frozenset(held) for i, held in (exchanges or {}).items()}
    ctx = MoveContext(framework=framework,
                      root_ids=frozenset(i for i, _ in root.atoms),
                      reactive=None if reactive is None else frozenset(reactive),
                      max_degree=(DEFAULT_MAX_DEGREE if opt.max_degree is None
                                  else opt.max_degree),
                      proximity=near, release=opt.release,
                      closed_shell_release=opt.closed_shell_release,
                      allow_metal_surface_bonds=opt.allow_metal_surface_bonds,
                      protected=protected, touching=touching_atoms,
                      exchanges=exchanges, operations=operations_keeping_reach(
                          perms, near, touching_atoms, exchanges))

    known: dict = {}

    def key_of(st):
        if st not in known:
            known[st] = canonical_key(st, framework, perms)
        return known[st]

    def verify(child, key, found):
        return (resolved_key(child, key, states, found, framework, perms)
                if opt.verify_keys else (key, 0))

    k0 = key_of(root)
    states, depth, edges, parents = {k0: root}, {k0: 0}, [], {}
    verdicts, truncated, collisions = [], False, 0
    radical = {t.name for t in templates if getattr(t, "open_shell", False)}
    frontier = [k0]
    for d in range(opt.max_depth):
        step = _one_step(frontier, states, templates, ctx, key_of=key_of,
                         valid=opt.valid, verify=verify)
        collisions += step.collisions
        frontier, limits = _kept_states(step.found, len(states), d + 1, beam=opt.beam,
                                        score=opt.score, max_states=opt.max_states)
        verdicts += limits
        truncated |= bool(limits)
        for k in frontier:
            states[k], depth[k], parents[k] = step.found[k], d + 1, step.origin[k]
        for (src, ck, fam), n in step.counts.items():
            if ck in states:
                edges.append(NetworkEdge(src, ck, fam, step.labels[(src, ck, fam)], n,
                                         depth[src], fam in radical))
        if not frontier:
            break
    if opt.verify_keys:
        verdicts.append(collision_verdict(collisions, len(states)))
    verdicts.insert(0, atom_balance(states, root))
    return ReactionNetwork(k0, states, depth, edges, framework, verdicts, truncated,
                           parents=parents, templates=list(templates), context=ctx,
                           permutations=perms, known_keys=known)


def enumerate_gas_network(molecules: Iterable[Molecule], templates: Iterable, *,
                          max_depth: int = 2, beam: int | None = None,
                          score: Callable | None = None, max_states: int = 5000,
                          max_degree: dict | None = None, verify_keys: bool = False,
                          allow_radicals: bool = False,
                          divalent: Iterable[str] = ()) -> ReactionNetwork:
    """The gas-phase network of ``molecules`` (:class:`Molecule` objects or
    states) reacting with each other and alone: root = all of them side by
    side; no framework, nothing released, every state closed shell
    (:func:`gas_valid`), or monoradical-tolerant (:func:`radical_valid`) when
    ``allow_radicals=True``.  Each state's products are
    :func:`~srxnkit.reactions.molecules_of`.  ``divalent`` -- elements that may
    keep a lone pair and two bonds (``("Si",)``: silylenes, SiH2)."""
    divalent = check_divalent(divalent)
    symbols, bonds, base = {}, [], 0
    for mol in molecules:
        syms = mol.symbols
        ids = {k: base + n for n, k in enumerate(sorted(syms))}
        symbols.update({ids[k]: v for k, v in syms.items()})
        bonds += [(ids[i], ids[j]) for i, j in mol.bonds]
        base += len(ids)
    root = NetworkState.from_graph(symbols, bonds)
    validator = partial(radical_valid if allow_radicals else gas_valid, divalent=divalent)
    if not validator(root):
        msg = ("a reactant is not valid (closed shell or monoradical)"
               if allow_radicals else "a reactant is not closed shell")
        raise ValueError(f"{msg}: check its bond graph, or name in divalent the "
                         "element that keeps a lone pair (the Si of a silylene)")
    return enumerate_network(root, templates, framework=frozenset(),
                             max_depth=max_depth, beam=beam, score=score,
                             max_states=max_states, max_degree=max_degree,
                             verify_keys=verify_keys, release=False, valid=validator)


def prune(network: ReactionNetwork, energies: dict, *, max_step_eV: float,
          max_level_eV: float | None = None) -> ReactionNetwork:
    """The sub-network a band is worth running on.

    ``energies`` -- by state key, eV, of each state with its gas ledger at
    a common reference (relaxed energies plus the gas molecules' energies, or
    free energies at the process conditions; the caller's choice, and the same
    for all).  An edge is dropped when its reaction energy exceeds
    ``max_step_eV`` (the barrier is at least that, so the step is slow); a
    state when its level above the root exceeds ``max_level_eV``; then
    whatever the root no longer reaches.  A missing energy is an error.
    """
    if not math.isfinite(max_step_eV):
        raise ValueError("max_step_eV must be finite")
    missing = [network.names[k] for k in network.states if k not in energies]
    if missing:
        raise KeyError(f"no energy for states {missing}")
    e0 = energies[network.root]
    level_ok = {k: max_level_eV is None or energies[k] - e0 <= max_level_eV
                for k in network.states}
    kept_edges = [e for e in network.edges
                  if energies[e.target] - energies[e.source] <= max_step_eV
                  and level_ok[e.source] and level_ok[e.target]]
    reach, queue = {network.root}, deque([network.root])
    out = {}
    for e in kept_edges:
        out.setdefault(e.source, []).append(e.target)
    while queue:
        k = queue.popleft()
        for t in out.get(k, []):
            if t not in reach:
                reach.add(t)
                queue.append(t)
    states = {k: s for k, s in network.states.items() if k in reach}
    edges = [e for e in kept_edges if e.source in reach and e.target in reach]
    verdict = Verdict(
        "network.pruned", Severity.INFO,
        f"kept {len(states)} of {len(network.states)} states, "
        f"{len(edges)} of {len(network.edges)} edges",
        float(len(edges)), f"reaction energy <= {max_step_eV} eV per step"
        + ("" if max_level_eV is None else f", level <= {max_level_eV} eV"),
        blind_to="barriers: a step kept here can still be slow; only the band "
                 "decides")
    pruned = ReactionNetwork(network.root, states,
                             {k: network.depth[k] for k in states}, edges,
                             network.framework, list(network.verdicts) + [verdict],
                             network.truncated,
                             parents={k: v for k, v in network.parents.items()
                                      if k in states},
                             templates=network.templates, context=network.context,
                             permutations=network.permutations,
                             known_keys=network.known_keys, normal=network.normal)
    pruned.__dict__["names"] = {k: network.names[k] for k in states}   # keep names
    return pruned
