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
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..atoms.path_record import failed_checks
from ..geometry.exchange import LIFT_A
from ..geometry.state_structures import (
    build_structure,
    fixed_ids,
    gas_change,
    held_ids,
    ids_of,
    molecule_of,
    network_structures,
    placement_verdict,
    reads_metal_surface_bonds,
    species_of,
    state_of,
    taken_molecule,
)
from ..graphs.bonds import bond_pairs
from ..graphs.relabeling import whole_piece
from ..numerics import calculator_workers, parallel_tree, settings_from
from ..reactions import NetworkState, species_names
from ..saddles import FollowingSettings
from ..validation.role_checks import role_integrity
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import BandsArtifact, NetworkArtifact, RealizedNetworkArtifact
from .checkpoints import Checkpoints, RealizedState, failure_verdict, resume_verdict
from .compute_shared import (
    BandEnds,
    artn_coverage,
    artn_saddles,
    atom_subset,
    edge_bands,
    explored,
    own_calculator,
    relaxed_copy,
    spin_verdicts,
)
from .network_settings import (
    DEFAULT_ACTIVATED_FAMILIES,
    SurfaceBandSettings,
    SurfaceExplorationSettings,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..paths.neb import NEBSettings
    from ..saddles.artn import ARTnSettings
    from .enumeration import ReactionNetwork

__all__ = [
    "DEFAULT_ACTIVATED_FAMILIES",
    "artn_exploration",
    "explore_network",
    "network_bands",
    "realize_network",
]


def realize_network(network: ReactionNetwork, slab: Atoms, molecules: dict,
                    calculator: Calculator, *,
                    settings: FollowingSettings = FollowingSettings(),
                    normal: float | None = None, tag: str = "network",
                    n_workers: int = 1, workdir: str | Path | None = None,
                    resume: bool = False) -> RealizedNetworkArtifact:
    """Build and relax every state; levels relative to the clean surface.

    ``slab`` is the root's structure (its atom ``k`` is id ``k``) with its
    ``FixAtoms``; ``molecules`` -- ``{formula: Atoms}`` for every molecule in
    a ledger (the precursor and each by-product); of two isomers each, under
    any name, found by its bonds.  ``normal`` -- 1.0 when the gas is above the slab,
    -1.0 below; by default as in ``network``, which knows the side it was made for.  ``n_workers`` processes share out the
    states, each begun when its parent is relaxed
    (:mod:`srxnkit.numerics.parallel`); one does if the calculator cannot be
    copied to them (:func:`~srxnkit.numerics.calculator_workers`).  Each is kept in
    ``workdir`` when it is done, and read from there with ``resume``
    (:mod:`.checkpoints`).  A state whose calculation raises is left out, with those built
    from it, and ``network.computed`` says so; an error of the clean surface or of a gas
    molecule is raised, since every level needs them.  Returns ``states``
    (:class:`RealizedState` by key), ``levels_eV``, ``gas_energies_eV`` and a
    :class:`~srxnkit.validation.verdicts.GuardReport`.
    """
    normal = network.normal if normal is None else normal
    report = GuardReport(f"{tag} states")
    n_workers = calculator_workers(calculator, n_workers)
    own = own_calculator(calculator, n_workers)
    gas = _gas_molecules(network, molecules)
    names, gas_e = species_names(gas), {}
    saved, items = Checkpoints(workdir, resume), []

    def at_rest(group, name, atoms, label):
        def compute():
            relaxed, e, run = relaxed_copy(atoms, own, settings, f"{tag} {label}")
            relaxed.calc = None
            return dict(atoms=relaxed, energy_eV=e,
                        verdicts=GuardReport().absorb(run, label).verdicts)

        got = saved.computed(group, name, name, calculator, [atoms, settings], compute,
                             needed=True, structures=lambda r: {"structure": r["atoms"]})
        report.verdicts += got["verdicts"]
        items.append((label, got))
        return got["atoms"], got["energy_eV"]

    for species, atoms in gas.items():
        name = names[species]
        _, gas_e[name] = at_rest("gas", name, atoms, f"{name}(g)")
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
    root_atoms, e_root = at_rest("states", "clean", slab, "clean")
    root_atoms.calc = calculator
    root = network.root
    root_ids = ids_of(network.states[root])
    clean_ok = network.key(state_of(
        root_atoms, root_ids, {}, network.framework,
        allow_metal_surface_bonds=reads_metal_surface_bonds(network))) == root
    report.add(Verdict(
        "network.clean_surface", Severity.PASS if clean_ok else Severity.FAIL,
        "the clean surface keeps its graph on relaxation", None,
        "the relaxed slab has the root's bonds",
        "" if clean_ok else "the slab relaxed to another graph",
        interpretation="Every level is relative to a surface this calculator "
                       "does not hold in the root's bonding (it reconstructs or "
                       "falls apart); fix the slab or its constraints first."))
    out = {root: RealizedState(root, root_atoms, root_ids, e_root, True, None, 0)}
    clean = replace(out[root], atoms=root_atoms.copy())
    parents = {k: network.parents[k] for k in network.states if k != root}
    built = parallel_tree(_relaxed_state, parents, {root: dict(state=clean)}, network,
                          molecules, calculator, settings, normal, fixed, saved, tag,
                          n_workers=n_workers)
    wrong, reacted, errors = _collect_realized_states(
        network, parents, built, out, calculator, report, items)
    levels = {key: math.inf for key in network.states}      # left out: pruned
    for key, r in out.items():
        st = network.states[key]
        level = r.energy_eV + sum(n * gas_e[names[k]] for k, n in st.ledger.items()) - e_root
        levels[key] = level if r.survived else math.inf
    _add_surface_realize_verdicts(network, root, out, wrong, reacted, errors,
                                  len(parents), items, resume, calculator, report)
    return dict(states=out, levels_eV=levels, gas_energies_eV=gas_e, guards=report)


def _collect_realized_states(network, parents: dict, built: dict, out: dict,
                             calculator, report: GuardReport, items: list) -> tuple:
    """Gather parallel state-relaxation results into ``out`` and diagnostics."""
    wrong, reacted, errors = {}, {}, {}
    for key in parents:
        if key not in built:
            report.add(Verdict(
                "network.regenerated", Severity.WARN,
                "every state is regenerated from its parent", None,
                "a move from the parent onto the state", f"{network.names[key]}: none",
                interpretation="The state's key was split by verify_keys, or its "
                               "parent was left out; it cannot be rebuilt and "
                               "is left out too."))
            continue
        one = built[key]
        items.append((network.names[key], one))
        if "error" in one:
            errors[network.names[key]] = one["error"]
            continue
        out[key] = one["state"]
        out[key].atoms.calc = calculator
        report.verdicts += one["verdicts"]
        if one["misplaced"]:
            wrong[key] = one["misplaced"]
        if one["changed"]:
            reacted[key] = one["changed"]
    return wrong, reacted, errors


def _add_surface_realize_verdicts(network, root: str, out: dict, wrong: dict,
                                  reacted: dict, errors: dict, n_states: int,
                                  items: list, resume: bool, calculator,
                                  report: GuardReport) -> None:
    """Append embedding, role-integrity, relaxation, failure, and spin verdicts."""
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
    if network.states[root].roles is not None:
        report.add(Verdict(
            "network.role_integrity", Severity.WARN if reacted else Severity.PASS,
            "substrate, inhibitor and spectators keep their bonds on relaxation",
            float(len(reacted)), "0 states with a protected bond changed",
            "; ".join(reacted.values()),
            interpretation="A state in which what should take no part reacted is another "
                           "product, and is left out like any that does not survive."))
    away = {network.names[k]: (network.names.get(r.relaxed_to, "new graph")
                               if r.relaxed_to else None)
            for k, r in out.items() if not r.survived}
    report.add(Verdict(
        "network.relaxed_graph", Severity.INFO if away else Severity.PASS,
        f"{len(out) - len(away)} of {len(out)} states are minima of the calculator",
        float(len(away)), "the relaxed graph is the state's graph",
        f"relaxed away: {away}" if away else "",
        blind_to="whether a surviving graph is the lowest minimum with that graph"))
    report.add(failure_verdict(errors, n_states, "states"))
    if resume:
        report.add(resume_verdict(items, "molecules and states"))
    report.extend(spin_verdicts(network, calculator))


def _relaxed_state(network, molecules, calculator, settings, normal, fixed, saved, tag, key,
                   parent) -> dict | None:
    """The ``state`` of ``key`` from that of its parent, its ``verdicts``, the bonds built
    wrong (``misplaced``) and the protected bonds ``changed``, or the ``error`` that was
    raised; ``None`` when no move gives it."""
    origin = network.parents[key]
    if "error" in parent:
        return dict(error=f"not tried, {network.names[origin]} it is built from has an error")
    moves = network.moves(origin, key)
    if not moves:
        return None
    after = moves[0][3]
    taken = molecule_of(taken_molecule(network.states[origin], after), molecules)
    return saved.computed(
        "states", key, network.names[key], calculator,
        [parent["state"].atoms, origin, sorted(after.bonds), taken, settings, normal,
         sorted(fixed)],
        lambda: _computed_state(network, taken, calculator, settings, normal, fixed, tag, key,
                                parent["state"], after),
        structures=lambda r: {"structure": r["state"].atoms})


def _computed_state(network, taken, calculator, settings, normal, fixed, tag, key, parent,
                    after) -> dict:
    src, name = network.states[parent.key], network.names[key]
    metal_bonds = dict(allow_metal_surface_bonds=reads_metal_surface_bonds(network))
    report = GuardReport(name)
    atoms, ids, mismatch = build_structure(
        parent.atoms, src, after, network.framework, molecule=taken, normal=normal,
        fixed_ids=fixed, **metal_bonds)
    misplaced = changed = ""
    if mismatch:
        placed = placement_verdict(atoms, ids, after, network.framework,
                                   held_ids(src, after, network.framework, fixed),
                                   **metal_bonds)
        misplaced = f"{name} ({placed.detail})"
    at_rest, e, run = relaxed_copy(atoms, calculator, settings, f"{tag} {name}")
    at_rest.calc = None                 # not to be sent along with every structure
    report.absorb(run, name)
    failed = failed_checks(report.verdicts)
    relaxed = state_of(at_rest, ids, after.ledger, network.framework, **metal_bonds)
    got = network.key(relaxed)
    if after.roles is not None:
        kept = role_integrity(after.roles, after.bonds, relaxed.bonds, symbols=after.symbols)
        if not kept.ok:
            changed = f"{name} ({kept.detail})"
    state = RealizedState(key, at_rest, ids, e, got == key, None if got == key else got,
                          mismatch, failed)
    return dict(state=state, verdicts=report.verdicts, misplaced=misplaced, changed=changed)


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


def released_molecules(network: ReactionNetwork, slab: Atoms, molecules: dict, *,
                       normal: float | None = None,
                       structures: Mapping | None = None) -> dict:
    """``molecules`` with a structure of every other one the steps of ``network`` release,
    for :func:`realize_network` and :func:`network_bands`.

    A by-product is taken from the end of a step that makes it, the atoms it is of put
    together there and lifted off, and named by its formula, a second isomer with a number
    after it.  Nothing is relaxed.  ``slab``, ``molecules`` and ``normal`` are as in
    :func:`realize_network`; ``structures`` is what
    :func:`~srxnkit.geometry.network_structures` returned, built here without it.  One that
    comes out with other bonds in every step is left out, and :func:`realize_network` then
    says which is missing.
    """
    normal = network.normal if normal is None else normal
    out = dict(molecules)
    if structures is None:
        structures = network_structures(network, slab, molecules, normal=normal)
    metal_bonds = dict(allow_metal_surface_bonds=reads_metal_surface_bonds(network))
    known = {species_of(atoms) for atoms in out.values()}
    for e in network.edges:
        source = network.states[e.source]
        had = source.ledger
        new = {k for k, n in network.states[e.target].ledger.items()
               if n > had.get(k, 0) and k not in known}
        if not new or e.source not in structures:
            continue
        _, _, before, after = network.moves(e.source, e.target)[0]
        atoms, ids, _ = build_structure(
            structures[e.source]["atoms"], source, before, network.framework,
            molecule=molecule_of(taken_molecule(source, after), molecules), normal=normal,
            lift_A=LIFT_A, fixed_ids=fixed_ids(slab), **metal_bonds)
        for piece in before.components():
            if piece & set(network.framework):
                continue
            molecule = _piece_alone(atoms, ids, piece, before.bonds)
            species = species_of(molecule)
            if species in new and species not in known:
                known.add(species)
                name, n = species.formula, 2
                while name in out:
                    name, n = f"{species.formula}_{n}", n + 1
                out[name] = molecule
    return out


def _piece_alone(atoms, ids, piece, bonds) -> Atoms:
    """The atoms of ``piece`` by themselves, not cut by the edge of the cell."""
    alone, kept = atom_subset(atoms, ids, piece)
    row = {i: k for k, i in enumerate(kept)}
    x = whole_piece(alone.get_positions(), range(len(kept)), [
        (row[i], row[j]) for i, j in bonds if i in row and j in row], atoms.cell.array, atoms.pbc)
    if x is not None:
        alone.set_positions(x)
    return alone


def _with_molecule(source: NetworkState, molecule, base: int) -> NetworkState:
    """The source plus the gas molecule as its own piece (ids from ``base``)."""
    pairs = bond_pairs(molecule.get_positions(), molecule.get_chemical_symbols())
    return source.edit(add_atoms={base + k: s for k, s in
                                  enumerate(molecule.get_chemical_symbols())},
                       form=[(base + i, base + j) for i, j in pairs])


@dataclass(frozen=True)
class _SurfaceEnds:
    """The two ends of a step's band on the surface, as :func:`edge_bands` asks
    for them; a class, for another process to be given."""

    network: object
    molecules: dict
    calculator: object
    settings: SurfaceBandSettings
    building: dict
    tag: str

    def __call__(self, edge, source, move, name, report):
        network, molecules, calculator = self.network, self.molecules, self.calculator
        opt, building, tag = self.settings, self.building, self.tag
        _, _, before, after = move
        src = network.states[edge.source]
        taken = taken_molecule(src, after)
        mol, calls, failed = molecule_of(taken, molecules), 0, source.failed_checks
        if mol is not None:
            initial, _, _ = build_structure(
                source.atoms, src, _with_molecule(src, mol, src.next_id),
                network.framework, molecule=mol, lift_A=opt.lift_A, **building)
            initial, e_init, run = relaxed_copy(initial, calculator, opt.settings,
                                                f"{tag} {name} start")
            report.absorb(run, f"{name} start")
            calls, failed = run["force_calls"], []
        else:
            initial, e_init = source.atoms.copy(), source.energy_eV
            initial.calc = calculator
        # the end: the by-product formed and lifted; lifted further when it
        # comes back to the surface on relaxation
        for lifted in opt.lifts():
            final, ids, _ = build_structure(
                source.atoms, src, before, network.framework, molecule=mol,
                lift_A=lifted, **building)
            final, e_final, run = relaxed_copy(final, calculator, opt.settings,
                                                f"{tag} {name} end")
            calls += run["force_calls"]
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
            return dict(force_calls=calls)
        exchanged = gas_change(src, after)
        lift = dict(lifted_A=lifted) if exchanged else {}
        apart = [k for k, i in enumerate(ids) if i not in network.framework]
        return BandEnds(initial, final, e_init, e_final, force_calls=calls, failed_checks=failed,
                        record=dict(gas_exchanged=exchanged, adsorbate_atoms=apart, **lift),
                        no_rate=None if not exchanged else Verdict(
                            "network.gas_step_rate", Severity.INFO,
                            "rates of steps that exchange molecules with the gas", None,
                            "Step.activated_desorption with the molecule's free energy",
                            f"{name}: {exchanged}; barrier only",
                            blind_to="the entropy the molecule gains or loses in the gas"))


def network_bands(network: ReactionNetwork | None, realized: dict, molecules: dict,
                  calculator: Calculator | None, *, edges: Iterable | None = None,
                  families: Iterable[str] = DEFAULT_ACTIVATED_FAMILIES,
                  neb_settings: NEBSettings | None = None, refine: str | None = "dimer",
                  connect_intermediates: bool = False, identity: str = "positions",
                  settings: FollowingSettings = FollowingSettings(),
                  descent_settings: FollowingSettings | None = None,
                  rate: Callable | None = None, normal: float | None = None,
                  lift_A: float = LIFT_A, lift_step_A: float | None = None,
                  lift_tries: int = 3, tag: str = "network", n_workers: int = 1,
                  workdir: str | Path | None = None, resume: bool = False,
                  options: SurfaceBandSettings | None = None) -> BandsArtifact:
    """Bands on ``edges`` (default: every edge of ``network``, which should be
    the pruned one) of the activated ``families``; an edge and its reverse
    are one band.  ``normal`` is as in :func:`realize_network`.  The other keywords are those of
    :class:`~.network_settings.SurfaceBandSettings`, which says what each does; given as
    ``options``, they are not given here.  Each band is kept in ``workdir`` when it is
    done, and read from there with ``resume`` (:mod:`.checkpoints`); one that raises has its
    ``error`` for a record.
    Returns ``bands`` by ``(source, target)`` and the guards.
    """
    opt = settings_from(SurfaceBandSettings, options, dict(
        families=families, neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, identity=identity, settings=settings,
        descent_settings=descent_settings,
        rate=rate, lift_A=lift_A, lift_step_A=lift_step_A, lift_tries=lift_tries,
        n_workers=n_workers))
    normal = network.normal if normal is None else normal
    root = realized[network.root]
    fixed = {int(root.ids[i]) for i in fixed_ids(root.atoms)}
    building = dict(normal=normal, fixed_ids=fixed,
                    allow_metal_surface_bonds=reads_metal_surface_bonds(network))

    ends = _SurfaceEnds(network, molecules, calculator, opt, building, tag)
    return edge_bands(network, realized, ends, calculator, edges=edges,
                      families=opt.families, neb_settings=opt.neb_settings,
                      refine=opt.refine, connect_intermediates=opt.connect_intermediates,
                      identity=opt.identity,
                      descent_settings=opt.descent_settings, rate=opt.rate,
                      inputs=[opt.settings, opt.lifts(), normal, sorted(fixed),
                              [molecules[k] for k in sorted(molecules)]],
                      saved=Checkpoints(workdir, resume), tag=tag, n_workers=opt.n_workers)


def artn_exploration(network: ReactionNetwork, realized: dict, key: str,
                     calculator: Calculator, *, searches: int = 4,
                     settings: ARTnSettings | None = None, displacement_A: float = 0.15,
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


def explore_network(network: ReactionNetwork | None, slab: Atoms | None,
                    molecules: dict, calculator: Calculator | None, *,
                    max_step_eV: float = 0.5, max_level_eV: float | None = None,
                    bands: bool = True,
                    families: Iterable[str] = DEFAULT_ACTIVATED_FAMILIES,
                    rate: Callable | None = None, normal: float | None = None,
                    artn_states: Iterable[str] = (), artn_searches: int = 4,
                    neb_settings: NEBSettings | None = None,
                    refine: str | None = "dimer", connect_intermediates: bool = False,
                    identity: str = "positions",
                    settings: FollowingSettings = FollowingSettings(),
                    descent_settings: FollowingSettings | None = None,
                    lift_A: float = LIFT_A, lift_step_A: float | None = None,
                    lift_tries: int = 3, tag: str = "network", n_workers: int = 1,
                    workdir: str | Path | None = None, resume: bool = False,
                    options: SurfaceExplorationSettings | None = None) -> NetworkArtifact:
    """All of it: realize, prune on the levels, bands on the kept edges, ARTn
    from ``artn_states`` (keys).  ``normal`` is as in :func:`realize_network`.  The other keywords are those of
    :class:`~.network_settings.SurfaceExplorationSettings`, which says what
    each does; given as ``options``, they are not given here.  The states and bands are
    kept in ``workdir`` as they are done, and with ``resume`` read from there
    (:mod:`.checkpoints`); ARTn runs again.
    Returns every intermediate result and one guard report."""
    opt = settings_from(SurfaceExplorationSettings, options, dict(
        max_step_eV=max_step_eV, max_level_eV=max_level_eV, bands=bands, families=families,
        rate=rate,
        artn_searches=artn_searches, neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, identity=identity, settings=settings,
        descent_settings=descent_settings,
        lift_A=lift_A, lift_step_A=lift_step_A, lift_tries=lift_tries, n_workers=n_workers))
    def run_bands(kept, real):
        return network_bands(kept, real["states"], molecules, calculator, options=opt,
                             normal=normal, tag=tag, workdir=workdir, resume=resume)

    return explored(
        network,
        lambda: realize_network(network, slab, molecules, calculator,
                                settings=opt.settings, normal=normal, tag=tag,
                                n_workers=opt.n_workers,
                                workdir=workdir, resume=resume),
        run_bands if opt.bands else None,
        lambda real, key: artn_exploration(
            network, real["states"], key, calculator, searches=opt.artn_searches,
            relax_settings=opt.settings, tag=tag),
        max_step_eV=opt.max_step_eV, max_level_eV=opt.max_level_eV,
        artn_states=artn_states, tag=tag)
