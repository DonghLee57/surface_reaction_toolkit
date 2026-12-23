"""Two minima joined through every saddle and intermediate between them.

:func:`minimum_energy_path` runs one band and refines its highest image. That
is one elementary step. When the process passes an intermediate minimum, the
band shows several maxima, or its saddle descends somewhere other than the
endpoints. :func:`connected_path` then keeps going with the connection
algorithm (Carr, Trygubenko and Wales, J. Chem. Phys. 122, 234903 (2005)).
:class:`~srxnkit.paths.connection.ConnectionGraph` picks the next
pair of known minima to join. Each cycle then does three things:

* a climbing-image band runs between the pair, and further ones between two of
  its images when a bond jumps across them beside the top;
* **every** interior maximum of the band is refined to a saddle (dimer or
  P-RFO). A candidate is kept only if it converged with a negative
  curvature;
* each new saddle is descended both ways, and the minima it reaches join the
  database.

The cycles repeat until a chain of saddles joins the endpoints. A pair that
fails is tried again with a string grown on the potential (GSM) instead of
the first interpolation, and is given up after ``max_attempts``. The chain
returned has the lowest highest saddle. Only its saddles get the full
finite-difference vibrational analysis, which is the expensive check.

The artifact is rewritten after every cycle, minima and saddles included.
With ``resume=True`` a stopped run continues from it.

:func:`barrier_between` is the step for callers that need one barrier between
two minima (half-reactions, reaction networks). It runs one band. When that
band is not one elementary step and ``connect=True``, it hands over to
:func:`connected_path` and reports the chain's highest saddle.

What it does not do: a minimum reached by descent is not tested for negative
curvature (the endpoints are the caller's). A band with no interior maximum
-- a barrierless step -- joins nothing. And the chain is the best one
*among the minima found*: a lower route through minima never visited is not
excluded, which the guards state.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..evidence import transitions as transition_guards
from ..evidence.files import file_stem
from ..evidence.verdicts import GuardReport, Severity, Verdict
from ..graphs.bonds import molecule_bonds
from ..numerics import kabsch_align, minimum_image
from ..paths import NEBSettings
from ..paths.connection import ConnectionGraph
from ..saddles import ARTnSettings
from ..saddles.artn import artn_search, random_direction
from ..saddles.push_design import PushDesign, soft_directions
from ..saddles.results import SaddleResult
from .objective import largest_displacement, permuted_onto
from .search import (
    _SETTINGS,
    MAX_BANDS,
    _artifact,
    _direction_vector,
    _local_push,
    _setup,
    _verification,
    _write,
    aligned_endpoints,
    first_order_saddle,
    prepared_final,
    refine_band_maximum,
    relaxed_band,
    resolved_top,
    starting_images,
)
from .verify import IDENTITIES, MATCH_TOLERANCE_A, descend_and_match, same_bonds

__all__ = ["barrier_between", "connected_path"]

KIND = "connected_path"

logger = logging.getLogger(__name__)


def _metrics(objective, kind: str, permutation_invariant: bool = False):
    """Identity (largest atom displacement), separation (Euclidean) and label
    alignment of two coordinate vectors. All three work across periodic
    boundaries, and for a free molecule after rotating one onto the other.
    With ``permutation_invariant``, like atoms are first reordered onto the
    reference (:func:`~.atoms.permuted_onto`)."""
    cell = np.asarray(objective.atoms.cell.array, float)
    pbc = np.asarray(objective.atoms.pbc, bool)
    align = kind == "all"
    symbols = np.asarray(objective.atoms.get_chemical_symbols())[objective.active]

    def onto(a, b):
        """``b`` relabeled onto ``a`` (unchanged without permutations)."""
        b = np.asarray(b, float)
        if not permutation_invariant:
            return b
        p, q = np.asarray(a, float).reshape(-1, 3), b.reshape(-1, 3)
        if align:
            q = kabsch_align(p, q)
        return permuted_onto(p, q, symbols, cell, pbc).ravel()

    def distance(a, b):
        return largest_displacement(a, onto(a, b), cell, pbc, align=align)

    def separation(a, b):
        p = np.asarray(a, float).reshape(-1, 3)
        q = onto(a, b).reshape(-1, 3)
        if align:
            q = kabsch_align(p, q)
        delta = q - p
        if np.any(pbc):
            delta = minimum_image(delta, cell, pbc)
        return float(np.linalg.norm(delta))

    return distance, separation, onto


def _same_bonds(objective):
    """Whether two coordinate vectors are one state by their bonds
    (:func:`~.verify.same_bonds`); each vector's bonds are computed once."""
    cache = {}
    match = same_bonds(objective)

    def bonds(x):
        x = np.asarray(x, float)
        key = x.tobytes()
        if key not in cache:
            cache[key] = molecule_bonds(objective.structure(x))
        return cache[key]

    def same(a, b):
        return match(bonds(a), bonds(b))
    return same


def _frames(objective, graph: ConnectionGraph) -> dict:
    minima = [objective.structure(m.x, info=dict(energy_eV=m.energy_eV, index=m.index,
                                                 origin=m.origin))
              for m in graph.minima]
    saddles = [objective.structure(s.x, info=dict(energy_eV=s.energy_eV, index=s.index,
                                                  minus=s.minima[0], plus=s.minima[1]))
               for s in graph.saddles]
    return {"minima": minima, "saddles": saddles}


def _restore(workdir, tag: str, objective, graph: ConnectionGraph) -> list:
    """The cycles of a previous run, with its minima, saddles and attempts put
    back into ``graph``; ``[]`` when there is nothing to resume."""
    from ase.io import read

    from ..paths.connection import Minimum
    root = Path(workdir)
    state = root / f"{tag}_{KIND}.json"
    if not state.exists():
        return []
    old = json.loads(state.read_text(encoding="utf-8"))
    files = old.get("structures", {})
    minima = read(root / files["minima"], index=":") if files.get("minima") else []
    saddles = read(root / files["saddles"], index=":") if files.get("saddles") else []
    for row, frame in zip(old["database"]["minima"], minima, strict=True):
        graph.minima.append(Minimum(row["index"], objective.x_of(frame),
                                    float(row["energy_eV"]), row["origin"]))
    for row, frame in zip(old["database"]["saddles"], saddles, strict=True):
        graph.add_saddle(objective.x_of(frame), row["energy_eV"], row["minima"],
                         row.get("record"))
    for row in old["database"]["attempts"]:
        for _ in range(row["count"]):
            graph.record_attempt(*row["pair"])
    return list(old.get("cycles", []))


def _restored_exploration(workdir, tag: str) -> list:
    """The ARTn records of a previous run, whose saddles are in its database."""
    state = Path(workdir) / f"{tag}_{KIND}.json"
    if not state.exists():
        return []
    return list(json.loads(state.read_text(encoding="utf-8")).get("exploration", []))


def _band_images(workdir, tag: str, cycle: int, frames) -> str:
    """Every image of one cycle's relaxed band, endpoints included, as one
    extxyz trajectory under ``workdir`` (``energy_eV`` and ``image`` in each
    frame's info); its file name."""
    from ase.io import write as ase_write
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{file_stem(f'{tag}_cycle{cycle}_band')}.extxyz"
    ase_write(path, list(frames), format="extxyz")
    return path.name


def _save(artifact: dict, workdir, tag: str, frames: dict, *, first: bool) -> dict:
    """The artifact and its structures under ``workdir``. The first write of a
    call keeps a different previous revision (another run's); later ones are
    this run's checkpoints and overwrite."""
    if workdir is None:
        return artifact
    if first:
        return _write(artifact, workdir, tag, frames)
    from ase.io import write as ase_write
    root = Path(workdir)
    files = {}
    for name, structure in frames.items():
        path = root / f"{file_stem(f'{tag}_{name}')}.extxyz"
        ase_write(path, structure, format="extxyz")
        files[name] = path.name
    artifact["structures"] = files
    out = root / f"{tag}_{artifact['kind']}.json"
    artifact["path"] = str(out)
    temporary = out.with_name(f".{out.name}.tmp")
    temporary.write_text(json.dumps(artifact, indent=2, default=str), encoding="utf-8")
    temporary.replace(out)
    return artifact


def _admit(graph: ConnectionGraph, objective, kind: str, saddle, record: dict) -> dict:
    """``saddle`` (converged, negative curvature) into ``graph``: descended both
    ways, the minima reached added. Returns what happened, for the record."""
    known = graph.find_saddle(saddle.x)
    if known is not None:
        return dict(saddle=known, reason="already known")
    sides = descend_and_match(objective, saddle, rigid=kind, endpoints=None)["results"]
    if not all(r.converged for r in sides.values()):
        return dict(reason="a descent did not converge")
    k = len(graph.saddles)
    ends = [graph.add_minimum(sides[s].x, sides[s].energy_eV, f"saddle {k}")
            for s in ("minus", "plus")]
    k = graph.add_saddle(saddle.x, saddle.energy_eV, ends, record=dict(
        record, method=saddle.method, curvature_eV_A2=saddle.curvature_eV_A2,
        fmax=saddle.fmax))
    return dict(saddle=k, minima=ends)


def _explore(graph: ConnectionGraph, objective, kind: str, counted, origins, searches: int,
             push_atoms, settings: ARTnSettings, seed: int, design: str = "random") -> list:
    """``searches`` ARTn events from each minimum in ``origins``; every saddle
    found descended into ``graph``. One record per search.

    ``design`` picks the pushes. ``"random"`` gives seeded random directions
    over ``push_atoms``. ``"adaptive"`` gives :class:`PushDesign`: the soft
    modes first, then directions away from the pushes and saddle modes seen
    so far, scored by expected improvement on the lowest saddle."""
    active = np.asarray(objective.active, int)
    chosen = active if push_atoms is None else np.asarray(push_atoms, int)
    coordinates = np.array([3 * j + c for j, atom in enumerate(active) if atom in set(chosen)
                            for c in range(3)], int)
    rows = []
    for origin in origins:
        x0 = graph.minima[origin].x
        planner, prior_calls = None, 0
        if design == "adaptive":
            prior, prior_calls = soft_directions(counted, x0, coordinates)
            planner = PushDesign(x0.size, coordinates, prior=prior, seed=seed + 7919 * origin)
        for n in range(searches):
            k = seed + n
            how = "random"
            if planner is not None:
                direction, how = planner.propose()
            elif push_atoms is not None:
                direction = _direction_vector(objective, _local_push(objective, push_atoms, k))
            else:
                direction = random_direction(x0.size, k)
            calls = counted.calls
            logger.info("exploring from minimum %d: search %d of %d (%s push)",
                        origin, n + 1, searches, how)
            saddle = artn_search(counted, x0, direction, settings, rigid=kind, seed=k)
            good = saddle.converged and saddle.curvature_eV_A2 < 0.0
            row = dict(minimum=int(origin), seed=int(k), chosen_by=how,
                       converged=bool(saddle.converged),
                       energy_eV=float(saddle.energy_eV),
                       curvature_eV_A2=float(saddle.curvature_eV_A2), saddle=None,
                       reason="")
            if not good:
                row["reason"] = saddle.reason or "no negative curvature"
            else:
                row.update(_admit(graph, objective, kind, saddle,
                                  dict(explored_from=int(origin), seed=int(k))))
            if planner is not None:
                planner.record(direction, converged=good,
                               energy_eV=saddle.energy_eV if good else None,
                               mode=saddle.mode if good else None, saddle=row.get("saddle"),
                               chosen_by=how)
            if settings.stiffening != "off" or settings.stalling != "off":
                activation = [h for h in saddle.history if h["phase"] == "activation"]
                row["stiffened_at_calls"] = next(
                    (h["force_calls"] for h in activation if h.get("stiffening")), None)
                row["stalled_at_calls"] = next(
                    (h["force_calls"] for h in saddle.history if h.get("stalling")), None)
                row["activation_curvature_eV_A2"] = [float(h["curvature_eV_A2"])
                                                     for h in activation]
                row["activation_force_calls"] = [int(h["force_calls"]) for h in activation]
                convergence = [h for h in saddle.history if h["phase"] == "convergence"]
                row["convergence_fmax"] = [float(h["fmax"]) for h in convergence]
                row["convergence_force_calls"] = [int(h["force_calls"]) for h in convergence]
            row["force_calls"] = counted.calls - calls + (prior_calls if n == 0 else 0)
            rows.append(row)
    return rows


def connected_path(initial, final, calculator=None, *, active=None, rigid: str = "auto",
                   settings: NEBSettings = NEBSettings(), interpolation: str = "idpp",
                   relabel="auto",
                   refine: str = "dimer", refine_settings=None,
                   max_cycles: int = 10, max_attempts: int = 2, max_candidates: int = 4,
                   max_bands: int = MAX_BANDS,
                   tolerance_A: float = MATCH_TOLERANCE_A,
                   minima=(), explore: int = 0, explore_atoms=None,
                   explore_settings: ARTnSettings | None = None,
                   explore_design: str = "random", lower_routes: bool = False,
                   lower_tolerance_eV: float = 1.0e-3, permutation_invariant: bool = False,
                   identity: str = "positions", seed: int = 0,
                   verify: bool = True, true_saddle: bool = True, delta_A: float = 0.01,
                   floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                   workdir=None, tag: str = "connected", resume: bool = False) -> dict:
    """The chain of saddles and minima joining ``initial`` to ``final``.

    ``initial`` and ``final`` are minima of the same atoms, as for
    :func:`minimum_energy_path`; ``settings`` and ``interpolation`` are each
    band's. ``relabel`` renumbers ``final``'s equivalent atoms onto
    ``initial``'s once, before anything else, as it does there.
    ``refine`` (``"dimer"`` or ``"eigenvector"``) refines up to
    ``max_candidates`` maxima per band. ``max_bands`` is as for
    :func:`minimum_energy_path`, for the highest of them. ``tolerance_A`` is the largest atom
    displacement under which two structures are the same. ``max_cycles``
    bounds the bands run in this call; ``resume`` continues from the artifact
    under ``workdir``. Each cycle's relaxed band is written there too, all its
    images in one ``<tag>_cycle<n>_band.extxyz``, named in the cycle record
    (``band["images"]``).

    The database can start with more than the endpoints. ``minima`` are
    structures of the same atoms, taken to be minima (relax them first).
    ``permutation_invariant`` counts two structures as one when they differ
    only by like atoms trading places, as an adatom that exchanges with a
    surface atom leaves the same state with two labels swapped. Bands are
    then run between minima relabeled onto each other, unless the
    relabeling would change which unlike atoms are bonded
    (:func:`~.atoms.permuted_onto`): hydrogens handed from one carbon to
    another are a reaction the endpoints did not ask for.
    ``explore`` runs that many ARTn searches from each endpoint, pushing
    ``explore_atoms`` (all active atoms by default) in seeded random
    directions (``explore_design="random"``), or in directions chosen one
    after another from what the earlier searches found
    (``"adaptive"``, :class:`~srxnkit.saddles.push_design.PushDesign`).
    Every saddle found is descended, and both the saddle and the
    minima it reaches go in. These are the minima no band between the
    endpoints would come near.

    ``lower_routes`` keeps going once the endpoints are joined. It asks which
    pair to join to get around the chain's highest saddle, counting only
    saddles and minima more than ``lower_tolerance_eV`` below it. It tries
    that pair, takes the new lowest chain, and repeats until no such pair is
    left or ``max_cycles`` is reached. Only pairs with no saddle yet are
    tried, since a band between two minima already joined relaxes onto the
    path it found.

    ``identity`` is how minima are told apart (:func:`~.verify.same_minimum`).
    With ``"positions"`` a conformer, or a product complex whose fragments
    turned, is a minimum of its own, and the chain has to join it to the
    endpoint by a band that has no barrier to find. With ``"bond_graph"``
    minima with the same bonds are one state, also when the bonds are on
    exchanged active atoms of one element (the product an equivalent hydrogen
    makes), and a chain is a sequence of bond changes; a saddle of a
    degenerate rearrangement joins a state to itself and is kept as a record. Every descent from a saddle ends on a true minimum: a
    stationary point with a negative curvature, such as the eclipsed
    conformer a descent that kept the saddle's mirror plane stops on, is left
    along it.

    Returns the artifact. ``chain`` holds the chain (minimum and saddle indices,
    energies, per-step barriers, the rate-limiting step); ``database`` holds
    every minimum and saddle found; ``cycles`` holds what each band and
    candidate gave. The structures are ``"atoms"`` (the chain: minimum,
    saddle, minimum, ...), and ``minima`` and ``saddles`` in the files.
    """
    if refine not in ("dimer", "eigenvector"):
        raise ValueError("refine must be dimer or eigenvector")
    if explore_design not in ("random", "adaptive"):
        raise ValueError("explore_design must be random or adaptive")
    if max_cycles < 0 or max_candidates < 1 or max_bands < 1:
        raise ValueError("max_cycles must be >= 0, max_candidates and max_bands >= 1")
    if resume and workdir is None:
        raise ValueError("resume needs the workdir of the run to continue")
    refine_settings = refine_settings or _SETTINGS[refine]()
    objective, kind, counted = _setup(initial, calculator, active, rigid)
    final, _, relabel_record = prepared_final(initial, final, objective.active, kind, relabel)
    _, x_initial, x_final = aligned_endpoints(objective, kind, initial, final)
    if identity not in IDENTITIES:
        raise ValueError(f"identity must be one of {IDENTITIES}")
    distance, separation, onto = _metrics(objective, kind, permutation_invariant)
    graph = ConnectionGraph(distance=distance, separation=separation,
                            same_minimum=_same_bonds(objective)
                            if identity == "bond_graph" else None,
                            tolerance_A=tolerance_A, max_attempts=max_attempts)
    cycles = _restore(workdir, tag, objective, graph) if resume else []
    if not graph.minima:
        graph.add_minimum(x_initial, objective(x_initial)[0], "initial")
        graph.add_minimum(x_final, objective(x_final)[0], "final")
    if len(graph.minima) < 2 or graph.find_minimum(x_final) == graph.find_minimum(x_initial):
        raise ValueError("initial and final are the same minimum "
                         f"(within {tolerance_A:g} A)")
    start, end = graph.find_minimum(x_initial), graph.find_minimum(x_final)
    for k, structure in enumerate(minima):
        _, _, x = aligned_endpoints(objective, kind, initial, structure)
        graph.add_minimum(x, objective(x)[0], f"given {k}")
    explore_settings = explore_settings or ARTnSettings()
    exploration = []
    if explore and resume and workdir is not None:
        exploration = _restored_exploration(workdir, tag)
    if explore and not exploration:
        exploration = _explore(graph, objective, kind, counted, (start, end), explore,
                               explore_atoms, explore_settings, seed, explore_design)
    args = dict(settings=asdict(settings), interpolation=interpolation,
                relabel=relabel_record, refine=refine,
                refine_settings=asdict(refine_settings), max_cycles=max_cycles,
                max_attempts=max_attempts, max_candidates=max_candidates,
                max_bands=max_bands,
                tolerance_A=tolerance_A, verify=verify, true_saddle=true_saddle,
                delta_A=delta_A, floor_meV=floor_meV, resume=resume,
                given_minima=len(minima),
                explore=explore,
                explore_atoms=None if explore_atoms is None else [int(i) for i in explore_atoms],
                explore_settings=asdict(explore_settings), explore_design=explore_design,
                lower_routes=lower_routes,
                lower_tolerance_eV=lower_tolerance_eV,
                permutation_invariant=permutation_invariant, identity=identity,
                seed=seed)
    run_this_call = 0
    written = []                    # the first write of this call preserves
    state = dict(exploration=exploration, lower_routes=lower_routes,
                 lower_tolerance_eV=lower_tolerance_eV, onto=onto)
    while run_this_call < max_cycles:
        chain_now = graph.path(start, end)
        below = None
        if chain_now is not None:
            if not lower_routes:
                break
            below = chain_now.highest_saddle_eV - lower_tolerance_eV
        pair = graph.next_pair(start, end, below)
        if pair is None:
            break
        a, b = pair
        attempt = graph.record_attempt(a, b)
        how = interpolation if attempt == 1 else ("gsm" if interpolation != "gsm" else "idpp")
        cycle = dict(cycle=len(cycles), pair=[a, b], attempt=attempt, interpolation=how,
                     purpose="join" if below is None else "lower", below_eV=below,
                     candidates=[])
        cycles.append(cycle)
        run_this_call += 1
        logger.info("cycle %d: band between minima %d and %d (%s, attempt %d, %s)",
                    cycle["cycle"], a, b, cycle["purpose"], attempt, how)
        label = f"{tag} {a}-{b}"
        report = GuardReport(label)
        calls = counted.calls
        try:
            xa_stored = graph.minima[a].x
            ends = (objective.structure(xa_stored),
                    objective.structure(onto(xa_stored, graph.minima[b].x)))
            b_aligned, xa, xb = aligned_endpoints(objective, kind, *ends)
            images, string_record, start_record = starting_images(
                objective, counted, kind, ends[0], b_aligned, xa, xb, settings,
                interpolation=how, tag=label)
            band, band_record, band_frames = relaxed_band(
                objective, counted, kind, xa, xb, images, settings, report,
                tag=label, interpolation=how, string_record=string_record,
                start_record=start_record)
            top, peak, resolution, _ = resolved_top(
                objective, counted, kind, ends[0], b_aligned, band,
                band_record["peak_index"], settings, report, max_bands=max_bands,
                tag=label)
        except ValueError as err:
            cycle["error"] = str(err)
            _checkpoint(objective, kind, graph, cycles, args, start, end, workdir, tag,
                        written=written, state=state)
            continue
        cycle["band"] = {k: band_record[k] for k in (
            "converged", "steps", "force_calls", "climbing_index", "climb_stopped", "maxima",
            "energies_eV", "forward_barrier_eV")}
        if workdir is not None:
            cycle["band"]["images"] = _band_images(workdir, tag, cycle["cycle"], band_frames)
        cycle["band"]["resolution"] = resolution
        tops = [(band, index) for index in band_record["maxima"][:max_candidates]]
        if top is not band:              # the highest one, or one the band did not show
            tops[:1] = [(top, peak)]
        for source, index in tops:
            saddle = refine_band_maximum(refine, counted, kind, source, index,
                                         refine_settings, report, tag=label)
            row = dict(image=int(index), method=saddle.method, energy_eV=saddle.energy_eV,
                       fmax=saddle.fmax, curvature_eV_A2=saddle.curvature_eV_A2,
                       converged=saddle.converged, resolved=source is not band, saddle=None,
                       reason="")
            cycle["candidates"].append(row)
            if not saddle.converged or not saddle.curvature_eV_A2 < 0.0:
                row["reason"] = saddle.reason or "no negative curvature"
                continue
            row.update(_admit(graph, objective, kind, saddle, dict(
                cycle=cycle["cycle"], pair=[a, b], image=int(index))))
        cycle["force_calls"] = counted.calls - calls
        cycle["verdicts"] = [(v.id, v.severity.name) for v in report.verdicts
                             if v.severity >= Severity.WARN]
        _checkpoint(objective, kind, graph, cycles, args, start, end, workdir, tag,
                        written=written, state=state)

    return _checkpoint(objective, kind, graph, cycles, args, start, end, workdir, tag,
                       written=written, state=state, final=True, verify=verify, delta_A=delta_A,
                       floor_meV=floor_meV, true_saddle=true_saddle)


def _checkpoint(objective, kind, graph, cycles, args, start, end, workdir, tag, *,
                written: list, state: dict, final: bool = False, verify: bool = False,
                true_saddle: bool = False, delta_A: float = 0.01,
                floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV) -> dict:
    """The artifact as it stands; with ``final``, the chain verified and judged."""
    report = GuardReport(f"{tag} connected path")
    path = graph.path(start, end)
    lower_left = None
    if path is not None and state["lower_routes"]:
        lower_left = graph.next_pair(start, end,
                                     path.highest_saddle_eV - state["lower_tolerance_eV"])
    chain = None
    if final:
        joined = path is not None
        report.add(Verdict(
            "connected_path.endpoints_connected",
            Severity.PASS if joined else Severity.FAIL,
            "a chain of saddles joins the endpoints", float(joined), "1",
            f"{tag}: {len(graph.minima)} minima, {len(graph.saddles)} saddles, "
            f"{len(cycles)} bands",
            interpretation="" if joined else
            "Every pair the next-pair choice reached was tried and none closed "
            "the gap, or max_cycles ran out. Resume with more cycles or "
            "attempts, more images per band, or a different interpolation."))
        if joined:
            chain = path.to_dict()
            chain["saddle_checks"] = []
            orders = []
            for k, s in enumerate(path.saddles):
                check = dict(saddle=s, energy_eV=graph.saddles[s].energy_eV)
                if verify and true_saddle:
                    node = graph.saddles[s]
                    moved, found, sub = first_order_saddle(
                        objective, SaddleResult(
                            method=node.record.get("method", "saddle"), x=node.x,
                            energy_eV=node.energy_eV, forces=np.zeros_like(node.x),
                            curvature_eV_A2=float("nan"), mode=np.zeros_like(node.x),
                            converged=True, steps=0, force_calls=0),
                        kind, delta_A=delta_A, floor_meV=floor_meV,
                        label=f"{tag} saddle {s}", settings_fmax=0.005)
                    if moved.escaped_modes:
                        # the same step's saddle in another rotamer, no higher
                        node.x, node.energy_eV = moved.x, moved.energy_eV
                        chain["energies_eV"][2 * k + 1] = float(moved.energy_eV)
                        check.update(energy_eV=moved.energy_eV,
                                     escaped_modes=moved.escaped_modes)
                elif verify:
                    sub = GuardReport(f"{tag} saddle {s}")
                    found = _verification(objective, graph.saddles[s].x, expected_order=1,
                                          rigid=kind, delta_A=delta_A, floor_meV=floor_meV,
                                          label=f"{tag} saddle {s}", report=sub)
                if verify:
                    check.update(order=found["order"], imaginary_meV=found["imaginary_meV"],
                                 imaginary_wavenumber_cm1=found["imaginary_wavenumber_cm1"],
                                 trusted=sub.trusted)
                    orders.append(found["order"])
                chain["saddle_checks"].append(check)
            if verify:
                wrong = [s for s, o in zip(path.saddles, orders) if o != 1]
                report.add(Verdict(
                    "connected_path.saddles_first_order",
                    Severity.PASS if not wrong else Severity.FAIL,
                    "every saddle on the chain has exactly one imaginary mode",
                    float(len(wrong)), "0", f"{tag}: saddles with another order {wrong}",
                    interpretation="" if not wrong else
                    "The Lanczos curvature that admitted it was not the whole "
                    "Hessian's answer. That step's barrier is not a first-order "
                    "saddle's; refine it with eigenvector following."))
            else:
                report.add(Verdict(
                    "connected_path.saddles_first_order", Severity.INFO,
                    "the saddles' order was judged only by the search's curvature",
                    float(len(path.saddles)), "verify=True for the vibrational count",
                    tag, blind_to="a second negative curvature"))
            sinks = path.intermediates_below_endpoints
            report.add(Verdict(
                "connected_path.intermediate_below_endpoints", Severity.INFO,
                "intermediates lower than both endpoints are named", float(len(sinks)),
                "none for a single uphill or downhill sequence",
                f"{tag}: minima {sinks}",
                interpretation="" if not sinks else
                "The chain falls into a well on the way. A rate out of that well "
                "is measured from it, not from the initial state."))
        searched = []
        if state["exploration"]:
            searched.append(f"{len(state['exploration'])} ARTn searches from the endpoints")
        if state["lower_routes"]:
            lower = sum(1 for c in cycles if c.get("purpose") == "lower")
            searched.append(f"{lower} bands looking for a lower route"
                            + ("" if lower_left is None else ", stopped with pairs untried"))
        report.add(Verdict(
            "connected_path.lowest_not_guaranteed", Severity.INFO,
            "the chain is the lowest among the minima found",
            float(len(graph.minima)), "a lower route may pass minima never visited",
            f"{tag}: {len(graph.minima)} minima known"
            + (f"; {'; '.join(searched)}" if searched else ""),
            blind_to="mechanisms whose minima neither the bands nor the "
                     "exploration came near; barrierless steps, which a band "
                     "without an interior maximum cannot join"))
    stopped = None
    if final and path is None:
        stopped = ("max_cycles" if graph.next_pair(start, end) is not None
                   else "no pair left to try")
    artifact = _artifact(
        KIND, tag, objective, kind, args, report,
        complete=bool(final), stopped=stopped, endpoints=dict(initial=start, final=end),
        chain=chain if final else (path.to_dict() if path else None),
        lower_routes_exhausted=(lower_left is None) if state["lower_routes"] and path
        else None,
        database=graph.to_dict(), cycles=cycles, exploration=state["exploration"],
        force_calls=int(sum(c.get("force_calls", 0) for c in cycles)
                        + sum(r.get("force_calls", 0) for r in state["exploration"])))
    frames = _frames(objective, graph)
    if path is not None:
        # each structure relabeled onto the one before it, so that the chain
        # reads as one trajectory even where like atoms traded places
        xs = [graph.minima[path.minima[0]].x]
        for s, m in zip(path.saddles, path.minima[1:]):
            for x in (graph.saddles[s].x, graph.minima[m].x):
                xs.append(state["onto"](xs[-1], x))
        frames["path"] = [objective.structure(x, info=dict(energy_eV=e))
                          for x, e in zip(xs, path.energies_eV)]
    if not frames["saddles"]:
        frames.pop("saddles")
    artifact = _save(artifact, workdir, tag, frames, first=not written)
    written.append(True)
    artifact["atoms"] = frames.get("path")
    artifact["graph"] = graph
    return artifact


def barrier_between(initial, final, calculator, *, active=None, rigid: str = "auto",
                    settings=None, refine="dimer",
                    connect: bool = False, max_cycles: int = 10,
                    max_bands: int = MAX_BANDS,
                    identity: str = "positions", delta_A: float = 0.01,
                    floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                    tag: str = "step") -> dict:
    """The barrier of the step from ``initial`` to ``final``, from one band or,
    with ``connect``, from the chain of steps through its intermediates.

    One climbing-image band runs first (:func:`minimum_energy_path`). It is
    *elementary* when ``refine`` refined its top to a saddle that descends to
    both endpoints. Then the barrier is that saddle's height above
    ``initial``. Otherwise the band has passed an intermediate, or its top is
    another event's saddle. Without ``connect`` the barrier is the band's
    highest image, the bands between two of its images included. With a climbing image that is the highest saddle the band
    crosses, though the step it belongs to and the intermediates are unknown.
    Without a climbing image it lies below that saddle (by 0.18 eV for three
    images on Muller-Brown; ``examples/transitions/band_top_vs_chain.py``).
    With ``connect``, :func:`connected_path`
    joins the endpoints, and the barrier is the chain's highest saddle above
    ``initial``. ``ts_atoms`` is then the saddle of the rate-limiting step.
    ``active``, ``rigid`` and ``max_bands`` are as for
    :func:`minimum_energy_path`; ``identity`` is how minima are compared, in the band's descent check and
    in the chain (:func:`connected_path`).

    Returns ``path`` (the band's artifact), ``chain`` (the connected path's
    artifact, or ``None``), ``barrier_eV``, ``ts_atoms``, ``elementary``,
    ``connected`` (a chain joined the endpoints), ``converged`` (the band
    converged), ``steps`` (the chain's per-step records, ``[]`` otherwise) and
    ``intermediates_below_endpoints`` (the chain's minima lower than both
    endpoints, from which the climb is larger than ``barrier_eV``).
    """
    from .search import minimum_energy_path
    settings = settings or NEBSettings()
    path = minimum_energy_path(initial, final, calculator, active=active, rigid=rigid,
                               settings=settings, refine=refine, identity=identity,
                               max_bands=max_bands, delta_A=delta_A,
                               floor_meV=floor_meV, tag=tag)
    band = path["band"]
    reached = {side.get("reached") for side in (path.get("descent") or {}).values()}
    elementary = refine is not None and reached == {"initial", "final"}
    out = dict(path=path, chain=None, elementary=elementary, connected=False,
               converged=bool(band["converged"]), steps=[],
               intermediates_below_endpoints=[])
    if elementary:
        out.update(ts_atoms=path["atoms"].copy(),
                   barrier_eV=float(path["initial_barrier_eV"]))
        return out
    out.update(ts_atoms=path["images"][band["peak_index"]].copy(),
               barrier_eV=float(band["forward_barrier_eV"]))
    finer = band.get("resolution")
    if finer and finer["used"] and finer["forward_barrier_eV"] > out["barrier_eV"]:
        images = path["resolved_images"]
        highest = max(images[1:-1], key=lambda a: a.info["energy_eV"])
        if highest.info["energy_eV"] >= finer["top_eV"]:
            out.update(ts_atoms=highest.copy(), barrier_eV=finer["forward_barrier_eV"])
    if not connect:
        return out
    chain = connected_path(initial, final, calculator, active=active, rigid=rigid,
                           settings=settings,
                           refine=refine or "dimer", max_cycles=max_cycles,
                           max_bands=max_bands, identity=identity, delta_A=delta_A,
                           floor_meV=floor_meV, tag=f"{tag} connected")
    out["chain"] = chain
    record = chain.get("chain")
    if record is None:
        return out
    frames = chain["atoms"]
    out.update(connected=True, barrier_eV=float(record["overall_barrier_eV"]),
               ts_atoms=frames[2 * record["rate_limiting_step"] + 1].copy(),
               steps=record["steps"],
               intermediates_below_endpoints=record["intermediates_below_endpoints"])
    return out
