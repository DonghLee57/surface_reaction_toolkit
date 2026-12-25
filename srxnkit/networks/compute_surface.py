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
from collections import Counter

from ..geometry.exchange import LIFT_A
from ..geometry.state_structures import (
    build_structure,
    fixed_ids,
    gas_change,
    held_ids,
    ids_of,
    molecule_of,
    placement_verdict,
    reads_metal_surface_bonds,
    species_of,
    state_of,
    taken_molecule,
)
from ..graphs.bonds import bond_pairs
from ..numerics import settings_from
from ..reactions import NetworkState, species_names
from ..saddles import FollowingSettings
from ..validation.verdicts import GuardReport, Severity, Verdict
from .compute_shared import (
    BandEnds,
    RealizedState,
    artn_coverage,
    artn_saddles,
    edge_bands,
    explored,
    relaxed_copy,
)
from .network_settings import (
    DEFAULT_ACTIVATED_FAMILIES,
    SurfaceBandSettings,
    SurfaceExplorationSettings,
)

__all__ = [
    "DEFAULT_ACTIVATED_FAMILIES",
    "artn_exploration",
    "explore_network",
    "network_bands",
    "realize_network",
]


def realize_network(network, slab, molecules: dict, calculator, *,
                    settings: FollowingSettings = FollowingSettings(),
                    normal: float = 1.0, tag: str = "network") -> dict:
    """Build and relax every state; levels relative to the clean surface.

    ``slab`` is the root's structure (its atom ``k`` is id ``k``) with its
    ``FixAtoms``; ``molecules`` -- ``{formula: Atoms}`` for every molecule in
    a ledger (the precursor and each by-product); of two isomers each, under
    any name, found by its bonds.  Returns ``states``
    (:class:`RealizedState` by key), ``levels_eV``, ``gas_energies_eV`` and a
    :class:`~srxnkit.validation.verdicts.GuardReport`.
    """
    report = GuardReport(f"{tag} states")
    gas = _gas_molecules(network, molecules)
    names, gas_e = species_names(gas), {}
    for species, atoms in gas.items():
        name = names[species]
        _, e, run = relaxed_copy(atoms, calculator, settings, f"{tag} {name}(g)")
        report.absorb(run, f"{name}(g)")
        gas_e[name] = e
    other = [names[k] for k, atoms in gas.items()
             if not isinstance(k, str) and species_of(atoms) != k]
    report.add(Verdict(
        "network.gas_species", Severity.WARN if other else Severity.PASS,
        "every gas molecule given has the bonds of the one exchanged",
        float(len(other)), "0 with other bonds",
        f"other bonds: {other}" if other else "",
        interpretation="The structure given under this formula is an isomer of "
                       "the molecule the network exchanges, or its bonds are "
                       "read differently; levels with it are of that molecule."))
    fixed = fixed_ids(slab)
    root_atoms, e_root, run = relaxed_copy(slab, calculator, settings, f"{tag} clean")
    report.absorb(run, "clean")
    root = network.root
    root_ids = ids_of(network.states[root])
    clean_ok = network.key(state_of(
        root_atoms, root_ids, {}, network.framework,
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
    wrong = {}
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
            molecule=molecule_of(taken, molecules), normal=normal,
            fixed_ids=fixed,
            allow_metal_surface_bonds=reads_metal_surface_bonds(network))
        if mismatch:
            placed = placement_verdict(
                atoms, ids, after, network.framework,
                held_ids(src, after, network.framework, fixed),
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            wrong[key] = f"{network.names[key]} ({placed.detail})"
        at_rest, e, run = relaxed_copy(atoms, calculator, settings,
                                       f"{tag} {network.names[key]}")
        report.absorb(run, network.names[key])
        got = network.key(state_of(
            at_rest, ids, after.ledger, network.framework,
            allow_metal_surface_bonds=reads_metal_surface_bonds(network)))
        out[key] = RealizedState(key, at_rest, ids, e, got == key,
                                 None if got == key else got, mismatch)
    levels = {key: math.inf for key in network.states}      # left out: pruned
    for key, r in out.items():
        st = network.states[key]
        level = r.energy_eV + sum(n * gas_e[names[k]] for k, n in st.ledger.items()) - e_root
        levels[key] = level if r.survived else math.inf
    report.add(Verdict(
        "network.embedding", Severity.WARN if wrong else Severity.PASS,
        "every embedded guess has its state's bonds", float(len(wrong)),
        "0 states with wrong bonds before relaxation",
        "; ".join(wrong.values()),
        interpretation="The graph embedding could not place the atoms with "
                       "exactly the target's bonds (a crowded site); the "
                       "relaxation started from a different graph.  Where the "
                       "held atoms leave no place, only letting surface atoms "
                       "move helps."))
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


def _gas_molecules(network, molecules: dict) -> dict:
    """``{species: Atoms}`` of every gas species in the network's ledgers."""
    species = sorted({k for st in network.states.values() for k in st.ledger}, key=str)
    alike = Counter(getattr(k, "formula", k) for k in species)
    given = {species_of(atoms) for atoms in molecules.values()}
    out, missing = {}, []
    for k in species:
        formula = getattr(k, "formula", k)
        atoms = molecule_of(k, molecules)
        if atoms is None or (alike[formula] > 1 and k not in given):
            missing.append(formula)
        out[k] = atoms
    if missing:
        raise ValueError(f"no structure for the gas molecules {missing}: give "
                         "each by-product as {formula: Atoms}, each isomer under "
                         "a name of its own")
    return out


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
                  tag: str = "network",
                  options: SurfaceBandSettings | None = None) -> dict:
    """Bands on ``edges`` (default: every edge of ``network``, which should be
    the pruned one) of the activated ``families``; an edge and its reverse
    are one band.  ``normal`` is 1.0 for
    the top face, -1.0 for the bottom one.  The other keywords are those of
    :class:`~.network_settings.SurfaceBandSettings`, which says what each does; given as
    ``options``, they are not given here.
    Returns ``bands`` by ``(source, target)`` and the guards.
    """
    opt = settings_from(SurfaceBandSettings, options, dict(
        families=families, neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, settings=settings, rate=rate,
        lift_A=lift_A, lift_tries=lift_tries))
    root = realized[network.root]
    fixed = {int(root.ids[i]) for i in fixed_ids(root.atoms)}
    building = dict(normal=normal, fixed_ids=fixed,
                    allow_metal_surface_bonds=reads_metal_surface_bonds(network))

    def ends(edge, source, move, name, report):
        _, _, before, after = move
        src = network.states[edge.source]
        taken = taken_molecule(src, after)
        mol = molecule_of(taken, molecules)
        if mol is not None:
            initial, _, _ = build_structure(
                source.atoms, src, _with_molecule(src, mol, src.next_id),
                network.framework, molecule=mol, lift_A=opt.lift_A, **building)
            initial, e_init, run = relaxed_copy(initial, calculator, opt.settings,
                                                f"{tag} {name} start")
            report.absorb(run, f"{name} start")
        else:
            initial, e_init = source.atoms.copy(), source.energy_eV
            initial.calc = calculator
        # the end: the by-product formed and lifted; lifted further when it
        # comes back to the surface on relaxation
        for attempt in range(opt.lift_tries):
            final, ids, _ = build_structure(
                source.atoms, src, before, network.framework, molecule=mol,
                lift_A=opt.lift_A * (attempt + 1), **building)
            final, e_final, run = relaxed_copy(final, calculator, opt.settings,
                                                f"{tag} {name} end")
            reached = network.key(state_of(
                final, ids, before.ledger, network.framework,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network)))
            if reached == edge.target:
                break
        report.absorb(run, f"{name} end")
        if reached != edge.target:
            report.add(Verdict(
                "network.band_end", Severity.WARN,
                "the band's end relaxes to the edge's target", None,
                "target graph with the by-product off the surface",
                f"{name}: relaxed to another graph",
                interpretation="The by-product re-adsorbed or the product "
                               "rearranged once the lifted end was relaxed; "
                               "no band for this edge."))
            return {}
        exchanged = gas_change(src, after)
        return BandEnds(initial, final, e_init, e_final,
                        record=dict(gas_exchanged=exchanged),
                        no_rate=None if not exchanged else Verdict(
                            "network.gas_step_rate", Severity.INFO,
                            "rates of steps that exchange molecules with the gas", None,
                            "Step.activated_desorption with the molecule's free energy",
                            f"{name}: {exchanged}; barrier only",
                            blind_to="the entropy the molecule gains or loses in the gas"))

    return edge_bands(network, realized, ends, calculator, edges=edges,
                      families=opt.families, neb_settings=opt.neb_settings,
                      refine=opt.refine, connect_intermediates=opt.connect_intermediates,
                      rate=opt.rate, tag=tag)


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
    saddles = artn_saddles(r.atoms, calculator, push=push, searches=searches,
                            settings=settings, displacement_A=displacement_A,
                            relax_settings=relax_settings, tag=tag)
    found = {}
    for saddle in saddles:
        for reached, e in saddle["ends"]:
            got = state_of(
                reached, r.ids, st.ledger, network.framework,
                allow_metal_surface_bonds=reads_metal_surface_bonds(network))
            k = network.key(got)
            if k == key or k in found:
                continue
            found[k] = dict(key=k, in_network=k in network.states, energy_eV=e,
                            description=(network.describe(k) if k in network.states
                                         else got.adsorbate_formula(network.framework)
                                         + "* (not generated)"),
                            atoms=reached)
    report.add(artn_coverage(network.names[key], found, len(saddles), searches))
    if not saddles:
        return dict(minima=[], converged=0, guards=report)
    return dict(minima=list(found.values()), converged=len(saddles), guards=report)


def explore_network(network, slab, molecules: dict, calculator, *,
                    max_step_eV: float = 0.5, max_level_eV: float | None = None,
                    bands: bool = True, rate=None, artn_states=(),
                    artn_searches: int = 4, neb_settings=None, refine="dimer",
                    connect_intermediates: bool = False,
                    settings: FollowingSettings = FollowingSettings(),
                    tag: str = "network",
                    options: SurfaceExplorationSettings | None = None) -> dict:
    """All of it: realize, prune on the levels, bands on the kept edges, ARTn
    from ``artn_states`` (keys).  The other keywords are those of
    :class:`~.network_settings.SurfaceExplorationSettings`, which says what
    each does; given as ``options``, they are not given here.
    Returns every intermediate result and one guard report."""
    opt = settings_from(SurfaceExplorationSettings, options, dict(
        max_step_eV=max_step_eV, max_level_eV=max_level_eV, bands=bands, rate=rate,
        artn_searches=artn_searches, neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, settings=settings))
    def run_bands(kept, real):
        return network_bands(kept, real["states"], molecules, calculator,
                             neb_settings=opt.neb_settings, refine=opt.refine,
                             connect_intermediates=opt.connect_intermediates,
                             settings=opt.settings, rate=opt.rate, tag=tag)

    return explored(
        network,
        lambda: realize_network(network, slab, molecules, calculator,
                                settings=opt.settings, tag=tag),
        run_bands if opt.bands else None,
        lambda real, key: artn_exploration(
            network, real["states"], key, calculator, searches=opt.artn_searches,
            relax_settings=opt.settings, tag=tag),
        max_step_eV=opt.max_step_eV, max_level_eV=opt.max_level_eV,
        artn_states=artn_states, tag=tag)
