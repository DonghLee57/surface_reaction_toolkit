"""A generated reaction network computed: states relaxed, pruned, bands, ARTn.

    network (graphs)  ->  every state built and relaxed once  ->  levels
        ->  prune by reaction energy  ->  bands on the kept edges only
        ->  rates where the step exchanges nothing with the gas
        ->  ARTn around chosen states: what the families did not generate

The steps, in the order a CPU budget wants them:

1. :func:`realize_network` -- each state's structure from the relaxed
   structure of the state it was generated from
   (:func:`srxnkit.geometry.build_structure`), relaxed by the calculator.
   The relaxed graph is read back; a state whose graph does not survive (the
   precursor leaves, a bond the family made does not hold) is **not a
   minimum of this calculator** and gets an infinite level, which prunes
   every step into it.  The gas molecules of the ledgers are relaxed once,
   and a state's level is its energy plus the energies of what it released,
   minus what it took, minus the clean surface.
2. :func:`srxnkit.networks.prune` on those levels.
3. :func:`network_bands` -- per kept edge, the band from the source (with the
   incoming molecule in the gas above it, when the step takes one) to the
   source's atoms after the move with the by-product kept and lifted off; a
   climbing image refined to the saddle.  The barrier is never computed for
   an edge that was pruned.  Given a ``rate``, steps that exchange nothing
   with the gas get one -- a harmonic transition-state rate, say, from the
   relaxed endpoints and the saddle; a step that releases or takes a
   molecule needs that molecule's desorption, which is reported, not
   guessed.
4. :func:`artn_exploration` -- ARTn pushes on the adsorbate of a state, each
   saddle descended both ways; a minimum whose graph is not a state of the
   network is a reaction the families do not encode.

Needs ASE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..atoms import relax_to_minimum
from ..evidence.verdicts import GuardReport, Severity, Verdict
from ..geometry.exchange import LIFT_A
from ..geometry.network_states import (
    build_structure,
    fixed_ids,
    gas_change,
    ids_of,
    reads_metal_surface_bonds,
    state_of,
    taken_molecule,
)
from ..graphs.bonds import bond_pairs
from ..networks import NetworkState, prune
from ..saddles import FollowingSettings

__all__ = [
    "DEFAULT_ACTIVATED_FAMILIES",
    "RealizedState",
    "artn_exploration",
    "explore_network",
    "network_bands",
    "realize_network",
]

#: the reaction families whose steps :func:`network_bands` computes by
#: default: those with an activation barrier (adsorption into a precursor
#: state, a hydrogen bond and a dative bond have none to compute)
DEFAULT_ACTIVATED_FAMILIES = (
    "dissociative_adsorption",
    "ligand_exchange",
    "hydrogen_transfer",
    "ligand_protonation",
    "contact_exchange",
    "bond_metathesis",
    "addition_12",
    "elimination_12",
    "reductive_elimination",
    "oxidative_addition",
    "alpha_transfer",
)


@dataclass
class RealizedState:
    key: str
    atoms: object            # relaxed ASE Atoms, atoms in the order of ``ids``
    ids: list
    energy_eV: float
    survived: bool           # the relaxed graph is the state's graph
    relaxed_to: str | None   # the key it relaxed into, when not
    mismatch: int            # bonds the embedded guess got wrong


def _relax(atoms, calc, settings, tag):
    work = atoms.copy()
    run = relax_to_minimum(work, calc, settings=settings, verify=False, tag=tag)
    out = run["atoms"]
    out.calc = calc
    return out, float(run["energy_eV"]), run


def realize_network(network, slab, molecules: dict, calculator, *,
                    settings: FollowingSettings = FollowingSettings(),
                    normal: float = 1.0, tag: str = "network") -> dict:
    """Build and relax every state; levels relative to the clean surface.

    ``slab`` is the root's structure (its atom ``k`` is id ``k``) with its
    ``FixAtoms``; ``molecules`` -- ``{formula: Atoms}`` for every formula in
    a ledger (the precursor and each by-product).  Returns ``states``
    (:class:`RealizedState` by key), ``levels_eV``, ``gas_energies_eV`` and a
    :class:`~srxnkit.evidence.verdicts.GuardReport`.
    """
    report = GuardReport(f"{tag} states")
    formulas = {f for st in network.states.values() for f, _ in st.gas}
    missing = sorted(formulas - set(molecules))
    if missing:
        raise ValueError(f"no structure for the gas molecules {missing}: give "
                         "each by-product as {formula: Atoms}")
    gas_e = {}
    for f in sorted(formulas):
        _, e, run = _relax(molecules[f], calculator, settings, f"{tag} {f}(g)")
        report.absorb(run, f"{f}(g)")
        gas_e[f] = e
    fixed = fixed_ids(slab)
    root_atoms, e_root, run = _relax(slab, calculator, settings, f"{tag} clean")
    report.absorb(run, "clean")
    root = network.root
    root_ids = ids_of(network.states[root])
    clean_ok = network.key(state_of(
        root_atoms, root_ids, (), network.framework,
        allow_metal_surface_bonds=reads_metal_surface_bonds(network))) == root
    report.add(Verdict(
        "network.clean_surface", Severity.PASS if clean_ok else Severity.WARN,
        "the clean surface keeps its graph on relaxation", None,
        "the relaxed slab has the root's bonds",
        "" if clean_ok else "the slab relaxed to another graph",
        interpretation="Every level is relative to a surface this calculator "
                       "does not hold in the root's bonding (it reconstructs or "
                       "falls apart); fix the slab or its constraints first."))
    out = {root: RealizedState(root, root_atoms, ids_of(network.states[root]),
                               e_root, True, None, 0)}
    for key in network.states:
        if key == root:
            continue
        parent = network.parents[key]
        moves = network.moves(parent, key) if parent in out else []
        if not moves:
            report.add(Verdict(
                "network.regenerated", Severity.WARN,
                "every state is regenerated from its parent", None,
                "a move from the parent onto the state", f"{network.names[key]}: none",
                interpretation="The state's key was split by verify_keys, or its "
                               "parent was left out; it cannot be rebuilt and "
                               "is left out too."))
            continue
        _, _, _, after = moves[0]
        src = network.states[parent]
        taken = taken_molecule(src, after)
        atoms, ids, mismatch = build_structure(
            out[parent].atoms, src, after, network.framework,
            molecule=molecules.get(taken) if taken else None, normal=normal,
            fixed_ids=fixed,
            allow_metal_surface_bonds=reads_metal_surface_bonds(network))
        relaxed, e, run = _relax(atoms, calculator, settings,
                                 f"{tag} {network.names[key]}")
        report.absorb(run, network.names[key])
        got = network.key(state_of(
            relaxed, ids, after.gas, network.framework,
            allow_metal_surface_bonds=reads_metal_surface_bonds(network)))
        out[key] = RealizedState(key, relaxed, ids, e, got == key,
                                 None if got == key else got, mismatch)
    levels = {key: math.inf for key in network.states}      # left out: pruned
    for key, r in out.items():
        st = network.states[key]
        level = r.energy_eV + sum(n * gas_e[f] for f, n in st.gas) - e_root
        levels[key] = level if r.survived else math.inf
    wrong = [network.names[k] for k, r in out.items() if r.mismatch]
    report.add(Verdict(
        "network.embedding", Severity.WARN if wrong else Severity.PASS,
        "every embedded guess has its state's bonds", float(len(wrong)),
        "0 states with wrong bonds before relaxation",
        f"wrong: {wrong}" if wrong else "",
        interpretation="The graph embedding could not place the atoms with "
                       "exactly the target's bonds (a crowded site); the "
                       "relaxation started from a different graph."))
    away = {network.names[k]: (network.names.get(r.relaxed_to, "new graph")
                               if r.relaxed_to else None)
            for k, r in out.items() if not r.survived}
    report.add(Verdict(
        "network.relaxed_graph", Severity.INFO if away else Severity.PASS,
        f"{len(out) - len(away)} of {len(out)} states are minima of the calculator",
        float(len(away)), "the relaxed graph is the state's graph",
        f"relaxed away: {away}" if away else "",
        blind_to="whether a surviving graph is the lowest minimum with that graph"))
    return dict(states=out, levels_eV=levels, gas_energies_eV=gas_e, guards=report)


def _with_molecule(source: NetworkState, molecule, base: int) -> NetworkState:
    """The source plus the gas molecule as its own piece (ids from ``base``)."""
    pairs = bond_pairs(molecule.get_positions(), molecule.get_chemical_symbols())
    return source.edit(add_atoms={base + k: s for k, s in
                                  enumerate(molecule.get_chemical_symbols())},
                       form=[(base + i, base + j) for i, j in pairs])


def network_bands(network, realized: dict, molecules: dict, calculator, *,
                  edges=None, families=DEFAULT_ACTIVATED_FAMILIES,
                  neb_settings=None, refine: str | None = "dimer",
                  connect_intermediates: bool = False,
                  settings: FollowingSettings = FollowingSettings(),
                  rate=None,
                  normal: float = 1.0, lift_A: float = LIFT_A, lift_tries: int = 3,
                  tag: str = "network") -> dict:
    """Bands on ``edges`` (default: every edge of ``network``, which should be
    the pruned one) of the activated ``families``; an edge and its reverse
    are one band.  A by-product is lifted ``lift_A`` off the surface at the
    band's end, up to ``lift_tries`` times further when it re-adsorbs.
    ``connect_intermediates`` joins an edge whose band is not one elementary
    step through its intermediates
    (:func:`~srxnkit.atoms.barrier_between`);
    its barrier is then the chain's highest saddle and its record has the
    ``steps``.  ``rate`` is how a step's rate is computed from its relaxed endpoints and
    saddle: a function ``rate(initial, saddle, final, calculator, tag=...)``
    returning an artifact with a ``model`` and verdicts (a harmonic
    transition-state rate, its temperatures set by ``functools.partial``);
    ``None`` computes none.
    Returns ``bands`` by ``(source, target)`` and the guards.
    """
    from ..atoms import barrier_between
    from ..paths import NEBSettings
    neb_settings = neb_settings or NEBSettings()
    report = GuardReport(f"{tag} bands")
    fixed = _fixed_ids_of(realized[network.root])
    bands, done = {}, set()
    for e in edges if edges is not None else network.edges:
        pair = (e.source, e.target)
        if e.family not in families or pair in done or pair[::-1] in done:
            continue
        done.add(pair)
        src_r, tgt_r = realized.get(e.source), realized.get(e.target)
        if not (src_r and tgt_r and src_r.survived and tgt_r.survived):
            continue
        name = f"{network.names[e.source]}->{network.names[e.target]}"
        _, label, before, after = network.moves(e.source, e.target)[0]
        src = network.states[e.source]
        taken = taken_molecule(src, after)
        mol = molecules.get(taken) if taken else None
        if mol is not None:
            start_state = _with_molecule(src, mol, src.next_id)
            initial, _, _ = build_structure(
                src_r.atoms, src, start_state, network.framework,
                molecule=mol, normal=normal, lift_A=lift_A, fixed_ids=fixed,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            initial, e_init, run = _relax(initial, calculator, settings, f"{tag} {name} start")
            report.absorb(run, f"{name} start")
        else:
            initial, e_init = src_r.atoms.copy(), src_r.energy_eV
            initial.calc = calculator
        # the end: the by-product formed and lifted; lifted further when it
        # comes back to the surface on relaxation
        for attempt in range(lift_tries):
            final, ids, _ = build_structure(
                src_r.atoms, src, before, network.framework,
                molecule=mol, normal=normal, lift_A=lift_A * (attempt + 1),
                fixed_ids=fixed,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            final, e_final, run = _relax(final, calculator, settings,
                                         f"{tag} {name} end")
            end_state = state_of(
                final, ids, before.gas, network.framework,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            if network.key(end_state) == e.target:
                break
        report.absorb(run, f"{name} end")
        if network.key(end_state) != e.target:
            report.add(Verdict(
                "network.band_end", Severity.WARN,
                "the band's end relaxes to the edge's target", None,
                "target graph with the by-product off the surface",
                f"{name}: relaxed to another graph",
                interpretation="The by-product re-adsorbed or the product "
                               "rearranged once the lifted end was relaxed; "
                               "no band for this edge."))
            bands[pair] = dict(edge=name, family=e.family, computed=False)
            continue
        step = barrier_between(initial, final, calculator, settings=neb_settings,
                               refine=refine, connect=connect_intermediates,
                               tag=f"{tag} {name}")
        report.absorb(step["path"], name)
        if step["connected"]:
            report.absorb(step["chain"], f"{name} connected")
        ts, barrier, elementary = step["ts_atoms"], step["barrier_eV"], step["elementary"]
        record = dict(edge=name, family=e.family, label=label, computed=True,
                      barrier_eV=barrier, reaction_energy_eV=e_final - e_init,
                      elementary=elementary, converged=step["converged"],
                      gas_exchanged=gas_change(src, after), paths=e.paths)
        if rate is not None and not record["gas_exchanged"] and elementary:
            got = rate(initial, ts, final, calculator, tag=f"{tag} {name} rate")
            report.absorb(got, f"{name} rate")
            record["rate"] = got["model"]
        elif rate is not None and record["gas_exchanged"]:
            report.add(Verdict(
                "network.gas_step_rate", Severity.INFO,
                "rates of steps that exchange molecules with the gas", None,
                "Step.activated_desorption with the molecule's free energy",
                f"{name}: {record['gas_exchanged']}; barrier only",
                blind_to="the entropy the molecule gains or loses in the gas"))
        if step["chain"] is not None:
            record.update(connected=step["connected"], steps=step["steps"],
                          intermediates_below_endpoints=step["intermediates_below_endpoints"])
        bands[pair] = record
    return dict(bands=bands, guards=report)


def _fixed_ids_of(realized_state) -> set:
    from ase.constraints import FixAtoms
    out = set()
    for c in realized_state.atoms.constraints:
        if isinstance(c, FixAtoms):
            out |= {int(realized_state.ids[i]) for i in c.index}
    return out


def _artn_saddles(atoms, calculator, *, push, searches: int, settings,
                  displacement_A: float, relax_settings, tag: str,
                  seed_offset: int = 0) -> list:
    """ARTn ``searches`` times from ``atoms`` with pushes on ``push``; every
    converged saddle displaced along its mode both ways and relaxed.  One
    record per converged saddle: its ``seed``, ``energy_eV`` and ``ends``
    (``(relaxed atoms, energy)`` for the two descents)."""
    from ..atoms import find_saddle
    out = []
    for n in range(searches):
        seed = seed_offset + n
        art = find_saddle(atoms, calculator, method="artn", push_atoms=push,
                          settings=settings, verify=False, descend=False,
                          seed=seed, tag=f"{tag} artn {seed}")
        if not art["saddle"]["converged"]:
            continue
        saddle = art["atoms"]
        mode = np.asarray(art["saddle"]["mode"], float).reshape(-1, 3)
        active = np.asarray(art["active"], int)
        mode = mode / max(np.linalg.norm(mode, axis=1).max(), 1e-12)
        ends = []
        for sign in (1.0, -1.0):
            start = saddle.copy()
            x = start.get_positions()
            x[active] += sign * displacement_A * mode
            start.set_positions(x)
            relaxed, e, _ = _relax(start, calculator, relax_settings,
                                   f"{tag} artn {seed} {'+' if sign > 0 else '-'}")
            ends.append((relaxed, e))
        out.append(dict(seed=seed, energy_eV=art["saddle"].get("energy_eV"),
                        ends=ends))
    return out


def _artn_coverage(name: str, found: dict, converged: int, searches: int) -> Verdict:
    """``network.artn_coverage`` of the minima ARTn reached from ``name``:
    WARN when one is not a state of the network."""
    if not converged:
        return Verdict(
            "network.artn_coverage", Severity.INFO,
            f"no ARTn search from {name} reached a saddle", 0.0,
            "at least one converged saddle", f"{searches} searches",
            blind_to="everything: the families' coverage was not tested here")
    outside = [m["description"] for m in found.values() if not m["in_network"]]
    return Verdict(
        "network.artn_coverage", Severity.WARN if outside else Severity.PASS,
        f"minima found by ARTn from {name} that the families generate",
        float(len(outside)), "every ARTn minimum is a network state",
        f"not generated: {outside}" if outside
        else f"{len(found)} minima, all in the network",
        interpretation="A reaction the families do not encode connects this "
                       "state to another minimum: add a family, or accept the "
                       "event as outside the mechanism and say so.",
        blind_to="events ARTn did not find from these pushes")


def artn_exploration(network, realized: dict, key: str, calculator, *,
                     searches: int = 4, settings=None, displacement_A: float = 0.15,
                     relax_settings: FollowingSettings = FollowingSettings(),
                     tag: str = "network") -> dict:
    """ARTn from the relaxed state ``key``, pushes on its non-framework atoms;
    every saddle descended both ways and the minima named by their keys.

    Returns ``minima`` (``key``, ``in_network``, ``description`` per minimum
    reached) and a ``network.artn_coverage`` verdict: WARN when a minimum is
    not a state of the network -- a reaction no family encodes.
    """
    r = realized[key]
    st = network.states[key]
    push = [k for k, i in enumerate(r.ids) if i not in network.framework]
    report = GuardReport(f"{tag} ARTn from {network.names[key]}")
    saddles = _artn_saddles(r.atoms, calculator, push=push, searches=searches,
                            settings=settings, displacement_A=displacement_A,
                            relax_settings=relax_settings, tag=tag)
    found = {}
    for saddle in saddles:
        for relaxed, e in saddle["ends"]:
            got = state_of(
                relaxed, r.ids, st.gas, network.framework,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            k = network.key(got)
            if k == key or k in found:
                continue
            found[k] = dict(key=k, in_network=k in network.states, energy_eV=e,
                            description=(network.describe(k) if k in network.states
                                         else got.adsorbate_formula(network.framework)
                                         + "* (not generated)"),
                            atoms=relaxed)
    report.add(_artn_coverage(network.names[key], found, len(saddles), searches))
    if not saddles:
        return dict(minima=[], converged=0, guards=report)
    return dict(minima=list(found.values()), converged=len(saddles), guards=report)


def explore_network(network, slab, molecules: dict, calculator, *,
                    max_step_eV: float = 0.5, max_level_eV: float | None = None,
                    bands: bool = True, rate=None, artn_states=(),
                    artn_searches: int = 4, neb_settings=None, refine="dimer",
                    connect_intermediates: bool = False,
                    settings: FollowingSettings = FollowingSettings(),
                    tag: str = "network") -> dict:
    """All of it: realize, prune on the levels, bands on the kept edges, ARTn
    from ``artn_states`` (keys).  Returns every intermediate result and one
    guard report."""
    report = GuardReport(f"{tag} reaction network")
    report.extend(network.verdicts)
    real = realize_network(network, slab, molecules, calculator,
                           settings=settings, tag=tag)
    report.extend(real["guards"].verdicts)
    kept = prune(network, real["levels_eV"], max_step_eV=max_step_eV,
                 max_level_eV=max_level_eV)
    report.add(kept.verdicts[-1])
    out = dict(network=network, realized=real, pruned=kept, bands=None, artn=[],
               guards=report)
    if bands:
        b = network_bands(kept, real["states"], molecules, calculator,
                          neb_settings=neb_settings, refine=refine,
                          connect_intermediates=connect_intermediates,
                          settings=settings, rate=rate, tag=tag)
        report.extend(b["guards"].verdicts)
        out["bands"] = b["bands"]
    for key in artn_states:
        a = artn_exploration(network, real["states"], key, calculator,
                             searches=artn_searches, relax_settings=settings,
                             tag=tag)
        report.extend(a["guards"].verdicts)
        out["artn"].append(a)
    return out
