"""A gas-phase reaction network computed: molecules relaxed, pruned, bands.

The gas-phase counterpart of :mod:`.compute_surface`, for networks from
:func:`srxnkit.networks.gas_phase_network`:

    network (graphs)  ->  every molecule of every state relaxed alone
        ->  levels (sum over a state's molecules)  ->  prune by reaction energy
        ->  bands on the kept edges, reactant complex to product complex

1. :func:`realize_gas_network` -- a gas state is a set of separate molecules,
   so its energy is the **sum of its molecules' energies, each relaxed
   alone** (no box, no spurious contact between fragments).  A molecule that
   appears in several states (a spectator, a by-product formed twice) is
   relaxed once, by its canonical key.  Each state's structure is built from
   its parent's by the same graph embedding as on a surface
   (:func:`srxnkit.geometry.build_structure`, nothing framework); the
   molecules a move did not touch keep their positions.  A molecule whose
   relaxed graph is not its own is not a minimum of the calculator; its
   state gets an infinite level and is pruned.
2. :func:`srxnkit.networks.prune` on the levels, as on
   a surface.
3. :func:`gas_network_bands` -- per kept edge, only the molecules the move
   touches: the **product complex** (the atoms right after the move, relaxed
   together) and the **reactant complex** (the same atoms embedded back to
   the source's graph from there, relaxed together), and the band between
   them.  The barrier is reported from the reactant complex and from the
   separated reactants (``complex_binding_eV``, the complex's energy minus
   its molecules relaxed alone, added): a bimolecular step's barrier from the
   gas is the second; for one molecule the difference is between the band's
   starting conformer and the one relaxed alone.  The molecules of a product
   complex are pushed apart until they hold.  When a complex relaxes into
   another state of the network (a bimolecular step's reactants into their
   adduct), that state is named and the band is left to that state's edge.  A step whose molecularity
   does not change and that has one molecule on each side (an isomerization)
   can take a rate, a harmonic transition-state rate say; any other
   needs the gas entropy of the molecules it joins or separates, which is
   reported, not guessed.

Needs ASE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..geometry.embedding import embed_graph
from ..geometry.state_structures import (
    EMBEDDING_RESTARTS,
    build_structure,
    ids_of,
    state_of,
)
from ..numerics import settings_from
from ..reactions import NetworkState
from ..saddles import FollowingSettings
from ..validation.verdicts import GuardReport, Severity, Verdict
from .artifact_types import BandsArtifact, NetworkArtifact, RealizedNetworkArtifact
from .checkpoints import Checkpoints, RealizedState, failure_verdict, resume_verdict
from .compute_shared import (
    BandEnds,
    atom_subset,
    edge_bands,
    explored,
    own_calculator,
    piece_state,
    relaxed_copy,
    spin_verdicts,
)
from .gas_artn import gas_artn_exploration
from .keys import canonical_key
from .network_settings import GasBandSettings, GasExplorationSettings

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..paths.neb import NEBSettings
    from .enumeration import ReactionNetwork

__all__ = [
    "band_complexes",
    "explore_gas_network",
    "gas_network_bands",
    "reactant_structure",
    "realize_gas_network",
]

_NONE = frozenset()


def reactant_structure(molecules: Sequence[Atoms], spacing_A: float = 8.0) -> Atoms:
    """The molecules side by side along x, ``spacing_A`` between their
    extents: atom ``k`` is id ``k`` of :func:`srxnkit.networks.gas_phase_network`'s
    root (the molecules in the order given)."""
    from ase import Atoms
    out, x0 = Atoms(), 0.0
    for m in molecules:
        x = m.get_positions()
        shift = np.array([x0 - x[:, 0].min(), -x[:, 1].mean(), -x[:, 2].mean()])
        out += Atoms(m.get_chemical_symbols(), positions=x + shift)
        x0 = (x + shift)[:, 0].max() + spacing_A
    return out


def _graph_key(atoms, ids) -> str:
    return canonical_key(state_of(atoms, ids), _NONE)


def _apart(atoms, ids, state: NetworkState, distance_A: float):
    """``atoms`` with each molecule of ``state`` moved ``distance_A`` away from
    the center of all of them, along the line from that center to its own."""
    out = atoms.copy()
    pieces = state.components()
    if distance_A <= 0.0 or len(pieces) < 2:
        return out
    x = out.get_positions()
    index = {i: n for n, i in enumerate(ids)}
    center = x.mean(axis=0)
    for piece in pieces:
        rows = [index[i] for i in piece]
        u = x[rows].mean(axis=0) - center
        norm = np.linalg.norm(u)
        if norm > 1e-6:
            x[rows] += distance_A * u / norm
    out.set_positions(x)
    return out


def _landed(network, source: NetworkState, touched, atoms, ids) -> str:
    """The name of the network state a relaxed complex corresponds to (the
    source's other molecules unchanged), or ``"a graph outside the
    network"``."""
    read = state_of(atoms, ids)
    inside = {(i, j) for i, j in source.bonds if i in touched and j in touched}
    whole = source.edit(break_=inside, form=read.bonds)
    key = network.key(whole)
    return network.names[key] if key in network.states else "a graph outside the network"


class _GasMoleculeCache:
    """Relax each distinct gas-phase molecule once, keyed by canonical graph."""

    def __init__(self, calculator, settings, saved, report, items, tag: str):
        self.calculator = calculator
        self.settings = settings
        self.saved = saved
        self.report = report
        self.items = items
        self.tag = tag
        self.cache: dict = {}
        self.failed: dict = {}

    def molecule(self, state: NetworkState, piece, atoms, ids, label: str, needed: bool):
        sub_state = piece_state(state, piece)
        k = canonical_key(sub_state, _NONE)
        if k in self.failed:
            raise _NotComputed(self.failed[k])
        if k not in self.cache:
            sub, sub_ids = atom_subset(atoms, ids, piece)
            formula = sub_state.adsorbate_formula(_NONE)

            def compute():
                relaxed, e, run = relaxed_copy(sub, self.calculator, self.settings,
                                               f"{self.tag} {label}")
                relaxed.calc = None
                return dict(atoms=relaxed, energy_eV=e,
                            verdicts=GuardReport().absorb(run, label).verdicts)

            got = self.saved.computed("molecules", k, formula, self.calculator,
                                      [sub, self.settings], compute, needed=needed,
                                      structures=lambda r: {"structure": r["atoms"]})
            self.items.append((formula, got))
            if "error" in got:
                self.failed[k] = f"{formula}: {got['error']}"
                raise _NotComputed(self.failed[k])
            self.report.verdicts += got["verdicts"]
            relaxed = got["atoms"]
            relaxed.calc = self.calculator
            self.cache[k] = dict(formula=formula, energy_eV=got["energy_eV"],
                                 atoms=relaxed, ids=sub_ids,
                                 survived=_graph_key(relaxed, sub_ids) == k, fresh=True)
        else:
            self.cache[k]["fresh"] = False
        return k, self.cache[k]

    def realize_state(self, network, key: str, state: NetworkState, atoms, ids):
        energy, ok, pos = 0.0, True, atoms.get_positions().copy()
        index = {i: n for n, i in enumerate(ids)}
        for n, piece in enumerate(sorted(state.components(), key=min)):
            _k, mol = self.molecule(state, piece, atoms, ids,
                                    f"{network.names[key]} m{n}", key == network.root)
            energy += mol["energy_eV"]
            ok = ok and mol["survived"]
            if mol["fresh"] and mol["ids"] == sorted(piece):
                rows = [index[i] for i in mol["ids"]]
                x = mol["atoms"].get_positions()
                pos[rows] = x - x.mean(axis=0) + pos[rows].mean(axis=0)
        out = atoms.copy()
        out.set_positions(pos)
        out.calc = self.calculator
        return out, energy, ok


def _add_gas_realize_verdicts(network, out: dict, cache: dict, errors: dict,
                              items: list, resume: bool, calculator,
                              report: GuardReport) -> None:
    away = [network.names[k] for k, r in out.items() if not r.survived]
    report.add(Verdict(
        "network.relaxed_graph", Severity.INFO if away else Severity.PASS,
        f"{len(out) - len(away)} of {len(out)} states have every molecule a minimum "
        "of the calculator", float(len(away)), "each relaxed molecule keeps its graph",
        f"not minima: {away}" if away else "",
        blind_to="whether a surviving molecule is the lowest conformer"))
    report.add(Verdict(
        "network.molecules", Severity.INFO,
        f"{len(cache)} distinct molecules relaxed for {len(out)} states",
        float(len(cache)), "each distinct molecule relaxed once"))
    for m in cache.values():
        m.pop("fresh", None)
    report.add(failure_verdict(errors, len(network.states) - 1, "states"))
    if resume:
        report.add(resume_verdict(items, "molecules"))
    report.extend(spin_verdicts(network, calculator))


def realize_gas_network(network: ReactionNetwork, molecules: Sequence[Atoms],
                        calculator: Calculator, *,
                        settings: FollowingSettings = FollowingSettings(),
                        spacing_A: float = 8.0, tag: str = "gas network",
                        workdir: str | Path | None = None,
                        resume: bool = False) -> RealizedNetworkArtifact:
    """Relax every molecule of every state alone; levels relative to the
    reactants.

    ``molecules`` -- the reactant structures (ASE ``Atoms``) in the order
    given to :func:`srxnkit.networks.gas_phase_network`.  Each molecule is kept in
    ``workdir`` when it is relaxed, and read from there with ``resume``
    (:mod:`.checkpoints`).  A state with a molecule whose relaxation raises is left out, with
    those built from it, and ``network.computed`` says so; an error of a reactant is
    raised.  Returns ``states``
    (:class:`.checkpoints.RealizedState` by key; ``atoms`` the molecules side
    by side, ``energy_eV`` the sum of their separate energies),
    ``levels_eV``, ``molecules`` (``{molecule key: {formula, energy_eV,
    atoms, survived}}``) and a :class:`~srxnkit.validation.verdicts.GuardReport`.
    """
    report = GuardReport(f"{tag} states")
    root_atoms = reactant_structure(molecules, spacing_A)
    root_state = network.states[network.root]
    root_ids = ids_of(root_state)
    read = state_of(root_atoms, root_ids)
    if read.symbols != root_state.symbols or read.bonds != root_state.bonds:
        raise ValueError("the reactant structures do not have the network root's "
                         "bonds: give the molecules in the order of the network")
    saved, items = Checkpoints(workdir, resume), []
    mol_cache = _GasMoleculeCache(calculator, settings, saved, report, items, tag)

    atoms0, e0, ok0 = mol_cache.realize_state(network, network.root, root_state,
                                              root_atoms, root_ids)
    if not ok0:
        report.add(Verdict(
            "network.reactants", Severity.FAIL, "the reactants are minima of the "
            "calculator", None, "every reactant keeps its graph on relaxation",
            "a reactant relaxed to another graph",
            interpretation="Every level is relative to reactants this calculator "
                           "does not hold together; the levels mean little."))
    out = {network.root: RealizedState(network.root, atoms0, root_ids, e0, ok0, None, 0)}
    errors: dict = {}
    for key in network.states:
        if key == network.root:
            continue
        parent = network.parents[key]
        if network.names[parent] in errors:
            errors[network.names[key]] = (f"not tried, {network.names[parent]} it is built "
                                          "from has an error")
            continue
        moves = network.moves(parent, key) if parent in out else []
        if not moves:
            report.add(Verdict(
                "network.regenerated", Severity.WARN,
                "every state is regenerated from its parent", None,
                "a move from the parent onto the state", f"{network.names[key]}: none"))
            continue
        _, _, _before, after = moves[0]
        src = network.states[parent]
        _, touched = _taking_part(src, after)
        fixed = [i for i, _ in src.atoms if i not in touched]
        try:
            atoms, ids, mismatch = build_structure(out[parent].atoms, src, after, _NONE,
                                                   fixed_ids=fixed)
            atoms.set_constraint()
            relaxed, e, ok = mol_cache.realize_state(network, key, after, atoms, ids)
        except _NotComputed as err:
            errors[network.names[key]] = str(err)
            continue
        except Exception as err:  # noqa: BLE001 -- whatever a calculator raises
            errors[network.names[key]] = f"{type(err).__name__}: {err}"
            continue
        out[key] = RealizedState(key, relaxed, ids, e, ok, None, mismatch)
    levels = {k: math.inf for k in network.states}
    for k, r in out.items():
        levels[k] = r.energy_eV - e0 if r.survived else math.inf
    _add_gas_realize_verdicts(network, out, mol_cache.cache, errors, items, resume,
                              calculator, report)
    return dict(states=out, levels_eV=levels, molecules=mol_cache.cache, guards=report)


class _NotComputed(Exception):
    """A molecule of a state could not be relaxed: its calculation raised."""


def _taking_part(source: NetworkState, target: NetworkState) -> tuple:
    """``(changed, touched)``: the atoms whose bonds differ, and those of the
    pieces of ``source`` they are in."""
    changed = {i for pair in source.bonds ^ target.bonds for i in pair}
    return changed, {i for piece in source.components() if piece & changed for i in piece}


def band_complexes(source_atoms: Atoms, source: NetworkState, target: NetworkState,
                   calculator: Calculator, *,
                   settings: FollowingSettings = FollowingSettings(),
                   separation_A: float = 1.5, separation_tries: int = 3,
                   tag: str = "complexes") -> dict:
    """The two ends of the band of one move, ``source -> target``, relaxed.

    Only the molecules the move touches take part.  The **product complex**
    is their atoms right after the move (:func:`build_structure` from
    ``source_atoms``, the structure of ``source`` with atom ``k`` id ``k``);
    when it has several molecules they are pushed ``separation_A`` apart,
    further on each of ``separation_tries``, until they hold their graph.  The
    **reactant complex** is the same atoms embedded back to the source's
    graph from there (:func:`embed_graph`).  Both are relaxed.

    For one edge of a network, with a calculator: one pair, always given.  For
    several starts of a step stated as bonds, without network or calculator,
    see :func:`srxnkit.geometry.reaction_pairs`.

    Returns ``reactant`` and ``product`` (relaxed ASE atoms, in the order of
    ``ids``), their energies (``reactant_energy_eV``, ``product_energy_eV``),
    whether each kept its graph (``reactant_kept``, ``product_kept``), the
    ids that ``touched`` and ``changed`` (a bond made or broken), the
    ``ids`` of the atoms, the relaxation ``runs`` by side, and the ``force_calls`` of every try.
    """
    changed, touched = _taking_part(source, target)
    built, ids, _ = build_structure(source_atoms, source, target, _NONE,
                                    fixed_ids=[i for i, _ in source.atoms
                                               if i not in touched])
    prod, sub_ids = atom_subset(built, ids, touched)
    prod_state = piece_state(target, touched)
    reac_state = piece_state(source, touched)
    index = {i: n for n, i in enumerate(sub_ids)}
    x = embed_graph(prod.get_positions(), prod.get_chemical_symbols(),
                    [(index[i], index[j]) for i, j in reac_state.bonds],
                    range(len(prod)), restarts=EMBEDDING_RESTARTS).positions
    reac = prod.copy()
    reac.set_positions(x)
    product_key = canonical_key(prod_state, _NONE)
    calls = 0
    for attempt in range(max(1, separation_tries)):
        moved = _apart(prod, sub_ids, prod_state, separation_A * attempt)
        final, e_final, run_end = relaxed_copy(moved, calculator, settings, f"{tag} end")
        calls += run_end["force_calls"]
        if _graph_key(final, sub_ids) == product_key:
            break
    initial, e_init, run_start = relaxed_copy(reac, calculator, settings, f"{tag} start")
    return dict(reactant=initial, product=final,
                reactant_energy_eV=e_init, product_energy_eV=e_final,
                reactant_kept=_graph_key(initial, sub_ids) == canonical_key(reac_state, _NONE),
                product_kept=_graph_key(final, sub_ids) == product_key,
                touched=touched, changed=changed, ids=sub_ids,
                force_calls=calls + run_start["force_calls"],
                runs=dict(reactant=run_start, product=run_end))


@dataclass(frozen=True)
class _GasEnds:
    """The two complexes of a step's band, as :func:`edge_bands` asks for them;
    a class, for another process to be given."""

    network: object
    molecules: dict
    calculator: object
    settings: GasBandSettings
    tag: str

    def __call__(self, edge, source, move, name, report):
        network, mols, calculator = self.network, self.molecules, self.calculator
        opt, tag = self.settings, self.tag
        src, after = network.states[edge.source], move[3]
        two = band_complexes(source.atoms, src, after, calculator, settings=opt.settings,
                             separation_A=opt.separation_A,
                             separation_tries=opt.separation_tries, tag=f"{tag} {name}")
        report.absorb(two["runs"]["product"], f"{name} end")
        report.absorb(two["runs"]["reactant"], f"{name} start")
        touched = two["touched"]
        went = {side: _landed(network, src, touched, two[side], two["ids"])
                for side in ("reactant", "product") if not two[f"{side}_kept"]}
        if went:
            detail = "; ".join(f"the {side} complex relaxed into {where}"
                               for side, where in went.items())
            report.add(Verdict(
                "network.band_end", Severity.WARN,
                "both complexes relax to the edge's graphs", None,
                "reactant and product complexes keep their graphs",
                f"{name}: {detail}",
                interpretation="The complex is not a minimum of this calculator "
                               "with that graph; no band for this edge.  When it "
                               "relaxed into another state of the network (the "
                               "adduct of a bimolecular step), the step runs "
                               "through that state: its band is that state's edge."))
            return dict(relaxed_into=went, force_calls=two["force_calls"])
        reactants = [piece for piece in src.components() if piece & touched]
        n_in = len(reactants)
        n_out = sum(1 for piece in after.components() if piece & touched)
        return BandEnds(
            two["reactant"], two["product"], two["reactant_energy_eV"],
            two["product_energy_eV"], force_calls=two["force_calls"],
            separated_eV=sum(mols[canonical_key(piece_state(src, piece), _NONE)]["energy_eV"]
                             for piece in reactants),
            record=dict(molecules_in=n_in, molecules_out=n_out),
            no_rate=None if n_in == n_out == 1 else Verdict(
                "network.gas_step_rate", Severity.INFO,
                "rates of steps that join or separate molecules", None,
                "the molecules' gas partition functions in the rate",
                f"{name}: {n_in} -> {n_out} molecules; barrier only",
                blind_to="the translational and rotational entropy the step "
                         "gains or loses"))


def gas_network_bands(network: ReactionNetwork | None, realized: dict,
                      calculator: Calculator | None, *, edges: Iterable | None = None,
                      families: Iterable[str] | None = None,
                      neb_settings: NEBSettings | None = None,
                      refine: str | None = "dimer", connect_intermediates: bool = False,
                      identity: str = "positions",
                      settings: FollowingSettings = FollowingSettings(),
                      descent_settings: FollowingSettings | None = None,
                      rate: Callable | None = None, separation_A: float = 1.5,
                      separation_tries: int = 3, tag: str = "gas network",
                      n_workers: int = 1, workdir: str | Path | None = None,
                      resume: bool = False,
                      options: GasBandSettings | None = None) -> BandsArtifact:
    """Bands on ``edges`` (default: every edge of ``network``, which should be
    the pruned one) of ``families`` (default: all), between the reactant and
    product complexes of the molecules each move touches; an edge and its
    reverse are one band.  ``realized`` is what :func:`realize_gas_network`
    returned.  The other keywords are those of
    :class:`~.network_settings.GasBandSettings`, which says what each does; given as
    ``options``, they are not given here.  ``workdir`` and ``resume`` are as in
    :func:`.compute_surface.network_bands`.
    Returns ``bands`` by ``(source, target)`` and the guards."""
    opt = settings_from(GasBandSettings, options, dict(
        families=families, neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, identity=identity, settings=settings,
        descent_settings=descent_settings,
        rate=rate,
        separation_A=separation_A, separation_tries=separation_tries,
        n_workers=n_workers))
    ends = _GasEnds(network, realized["molecules"], calculator, opt, tag)
    return edge_bands(network, realized["states"], ends, calculator, edges=edges,
                      families=opt.families, neb_settings=opt.neb_settings,
                      refine=opt.refine, connect_intermediates=opt.connect_intermediates,
                      identity=opt.identity,
                      descent_settings=opt.descent_settings, rate=opt.rate,
                      inputs=[opt.settings, opt.separation_A, opt.separation_tries],
                      saved=Checkpoints(workdir, resume), tag=tag, n_workers=opt.n_workers)


def explore_gas_network(network: ReactionNetwork | None,
                        molecules: Sequence[Atoms] | None,
                        calculator: Calculator | None, *, max_step_eV: float = 0.5,
                        max_level_eV: float | None = None, bands: bool = True,
                        families: Iterable[str] | None = None,
                        rate: Callable | None = None, artn_states: Iterable[str] = (),
                        artn_searches: int = 4, artn_approach_A: float | None = None,
                        neb_settings: NEBSettings | None = None,
                        refine: str | None = "dimer",
                        connect_intermediates: bool = False,
                        identity: str = "positions",
                        settings: FollowingSettings = FollowingSettings(),
                        descent_settings: FollowingSettings | None = None,
                        separation_A: float = 1.5, separation_tries: int = 3,
                        tag: str = "gas network", n_workers: int = 1,
                        workdir: str | Path | None = None, resume: bool = False,
                        options: GasExplorationSettings | None = None) -> NetworkArtifact:
    """All of it: realize, prune on the levels, bands on the kept edges, and
    optional blind ARTn audits from ``artn_states`` (keys).  The other
    keywords are those of :class:`~.network_settings.GasExplorationSettings`,
    which says what each does; given as
    ``options``, they are not given here.  ``workdir`` and ``resume`` are as in
    :func:`.compute_surface.explore_network`.
    Returns every intermediate result and one guard report."""
    opt = settings_from(GasExplorationSettings, options, dict(
        max_step_eV=max_step_eV, max_level_eV=max_level_eV, bands=bands, families=families,
        rate=rate,
        artn_searches=artn_searches, artn_approach_A=artn_approach_A,
        neb_settings=neb_settings, refine=refine,
        connect_intermediates=connect_intermediates, identity=identity, settings=settings,
        descent_settings=descent_settings,
        separation_A=separation_A, separation_tries=separation_tries, n_workers=n_workers))
    def run_bands(kept, real):
        return gas_network_bands(kept, real, calculator, options=opt, tag=tag,
                                 workdir=workdir, resume=resume)

    return explored(
        network,
        lambda: realize_gas_network(network, molecules,
                                    own_calculator(calculator, opt.n_workers),
                                    settings=opt.settings, tag=tag, workdir=workdir,
                                    resume=resume),
        run_bands if opt.bands else None,
        lambda real, key: gas_artn_exploration(
            network, real, key, calculator, searches=opt.artn_searches,
            approach_A=opt.artn_approach_A, relax_settings=opt.settings, tag=tag),
        max_step_eV=opt.max_step_eV, max_level_eV=opt.max_level_eV,
        artn_states=artn_states, tag=tag)
