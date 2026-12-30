"""What a search for a chain of saddles knows: when two minima are one, the
database restored from an earlier run or written as structures, and saddles
added to it with the minima they descend to -- those of a band, or of ARTn
searches from a minimum."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import molecule_bonds
from ..numerics import kabsch_align, minimum_image
from ..paths.connection import ConnectionGraph, Minimum
from ..saddles import (
    FollowingSettings,
    artn_search,
    minimize,
    relax_with_mode_following,
)
from ..saddles.artn import random_direction
from ..saddles.push_design import PushDesign, soft_directions
from ..validation.records import file_stem
from .artifacts import local_push, over_active_atoms
from .objective import largest_displacement, permuted_onto
from .structure_match import match_structures
from .verify import MATCH_TOLERANCE_A, descend_and_match, same_bonds

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms

    from ..saddles import ARTnSettings
    from ..saddles.objective import CountedObjective
    from ..saddles.results import MinimumResult, SaddleResult
    from .objective import AtomsObjective

__all__ = [
    "admitted",
    "database_frames",
    "explored_from",
    "metrics",
    "restored_cycles",
    "restored_exploration",
    "same_by_bonds",
    "sorted_maxima",
    "written_band",
]

logger = logging.getLogger(__name__)

#: an image on its way to a rest: the force it is first relaxed to, eV/A, and the
#: most steps
ROUGH_FMAX = 0.05
REST_STEPS = 1000


def metrics(objective: AtomsObjective, kind: str,
            permutation_invariant: bool = False) -> tuple:
    """Identity (largest atom displacement), separation (Euclidean) and label
    alignment of two coordinate vectors. All three work across periodic
    boundaries, and for a free molecule after rotating one onto the other.
    With ``permutation_invariant``, like atoms are first reordered onto the
    reference (:func:`~.objective.permuted_onto`)."""
    cell = np.asarray(objective.atoms.cell.array, float)
    pbc = np.asarray(objective.atoms.pbc, bool)
    align = kind == "all"

    def sorted_distances(x):
        return np.sort(np.linalg.norm(x[:, None] - x[None], axis=-1), axis=None)

    symbols = np.asarray(objective.atoms.get_chemical_symbols())[objective.active]

    def onto(a, b):
        """``b`` relabeled onto ``a`` (unchanged without permutations)."""
        b = np.asarray(b, float)
        if not permutation_invariant:
            return b
        p, q = np.asarray(a, float).reshape(-1, 3), b.reshape(-1, 3)
        if not align:
            return permuted_onto(p, q, symbols, cell, pbc).ravel()
        near = permuted_onto(p, kabsch_align(p, q), symbols, cell, pbc)
        if (largest_displacement(p, near, align=True) <= MATCH_TOLERANCE_A
                or np.abs(sorted_distances(p) - sorted_distances(q)).max()
                > 2 * MATCH_TOLERANCE_A):
            return near.ravel()
        # As far apart from each other, yet not on each other: the rotation that
        # fits the numbering as given was not the one that fits the atoms.
        match = match_structures(objective.structure(p.ravel()), objective.structure(b))
        if match.rotation is None:
            return near.ravel()
        laid = permuted_onto(p, q @ match.rotation.T + match.translation, symbols, cell, pbc)
        better = (largest_displacement(p, laid, align=True)
                  < largest_displacement(p, near, align=True))
        return (laid if better else near).ravel()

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


def same_by_bonds(objective: AtomsObjective) -> Callable:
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


def database_frames(objective: AtomsObjective, graph: ConnectionGraph) -> dict:
    """Every minimum and saddle of ``graph`` as structures."""
    minima = [objective.structure(m.x, info=dict(energy_eV=m.energy_eV, index=m.index,
                                                 origin=m.origin))
              for m in graph.minima]
    saddles = [objective.structure(s.x, info=dict(energy_eV=s.energy_eV, index=s.index,
                                                  minus=s.minima[0], plus=s.minima[1]))
               for s in graph.saddles]
    return {"minima": minima, "saddles": saddles}


def restored_cycles(workdir: str | Path, file: str, objective: AtomsObjective,
                    graph: ConnectionGraph) -> list:
    """The cycles of a previous run, with its minima, saddles and attempts put
    back into ``graph``; ``[]`` when there is no ``file`` to resume from."""
    from ase.io import read
    root = Path(workdir)
    state = root / file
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


def restored_exploration(workdir: str | Path, file: str) -> list:
    """The ARTn records of a previous run, whose saddles are in its database."""
    state = Path(workdir) / file
    if not state.exists():
        return []
    return list(json.loads(state.read_text(encoding="utf-8")).get("exploration", []))


def written_band(workdir: str | Path, tag: str, cycle: int,
                 frames: Sequence[Atoms]) -> str:
    """Every image of one cycle's relaxed band, endpoints included, as one
    extxyz trajectory under ``workdir`` (``energy_eV`` and ``image`` in each
    frame's info); its file name."""
    from ase.io import write as ase_write
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{file_stem(f'{tag}_cycle{cycle}_band')}.extxyz"
    ase_write(path, list(frames), format="extxyz")
    return path.name


def admitted(graph: ConnectionGraph, objective: AtomsObjective, kind: str,
             saddle: SaddleResult, record: dict,
             descent_settings: FollowingSettings | None = None) -> dict:
    """``saddle`` (converged, negative curvature) into ``graph``: descended both
    ways, the minima reached added. Returns what happened, for the record."""
    known = graph.find_saddle(saddle.x)
    if known is not None:
        return dict(saddle=known, reason="already known")
    sides = descend_and_match(objective, saddle, rigid=kind, endpoints=None,
                              settings=descent_settings)["results"]
    if not all(r.converged for r in sides.values()):
        return dict(reason="a descent did not converge")
    k = len(graph.saddles)
    ends = [graph.add_minimum(sides[s].x, sides[s].energy_eV, f"saddle {k}")
            for s in ("minus", "plus")]
    k = graph.add_saddle(saddle.x, saddle.energy_eV, ends, record=dict(
        record, method=saddle.method, curvature_eV_A2=saddle.curvature_eV_A2,
        fmax=saddle.fmax))
    return dict(saddle=k, minima=ends)


def sorted_maxima(graph: ConnectionGraph, objective: AtomsObjective,
                  counted: CountedObjective, kind: str, images: Sequence,
                  maxima: Iterable[int]) -> tuple:
    """``(to refine, at rest)``: the ``maxima`` of a band between two
    minima, by what their images are.

    An image that is highest and has bonds that neither end has is a saddle with half
    made bonds, or stands in a shallow intermediate between two saddles that lie closer
    together than the images.  It is relaxed: when it keeps its bonds it is that
    intermediate and goes into ``graph``.  ``at rest`` maps its image to its index there;
    no saddle search can start from it.
    """
    def bonds(x):
        return frozenset(molecule_bonds(objective.structure(x)))

    ends = (bonds(images[0]), bonds(images[-1]))
    refine, rests = [], {}
    for k in maxima:
        rest, passed = None, bonds(images[k])
        if passed not in ends:
            rest = _at_rest(counted, kind, images[k], lambda x, b=passed: bonds(x) == b)
        if rest is None:
            refine.append(k)
        else:
            rests[k] = graph.add_minimum(rest.x, rest.energy_eV, f"image {k} relaxed")
    return refine, rests


def _at_rest(counted: CountedObjective, kind: str, x: np.ndarray,
             kept: Callable) -> MinimumResult | None:
    """The minimum below ``x`` if ``kept`` holds for it."""
    x = minimize(counted, x, fmax=ROUGH_FMAX, max_steps=REST_STEPS).x
    if not kept(x):
        return None
    rest = relax_with_mode_following(
        counted, x, FollowingSettings(max_relax_steps=REST_STEPS), rigid=kind)
    return rest if rest.converged and kept(rest.x) else None


def _early_stops(history) -> dict:
    """Where a search stiffened or stalled, and its curvatures and forces by
    the force calls spent."""
    activation = [h for h in history if h["phase"] == "activation"]
    convergence = [h for h in history if h["phase"] == "convergence"]
    return dict(
        stiffened_at_calls=next(
            (h["force_calls"] for h in activation if h.get("stiffening")), None),
        stalled_at_calls=next((h["force_calls"] for h in history if h.get("stalling")), None),
        activation_curvature_eV_A2=[float(h["curvature_eV_A2"]) for h in activation],
        activation_force_calls=[int(h["force_calls"]) for h in activation],
        convergence_fmax=[float(h["fmax"]) for h in convergence],
        convergence_force_calls=[int(h["force_calls"]) for h in convergence])


def explored_from(graph: ConnectionGraph, objective: AtomsObjective, kind: str,
                  counted: CountedObjective, origins: Iterable[int], searches: int,
                  push_atoms: Iterable[int] | None, settings: ARTnSettings, seed: int,
                  design: str = "random",
                  descent_settings: FollowingSettings | None = None) -> list:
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
                direction = over_active_atoms(objective, local_push(objective, push_atoms, k))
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
                row.update(admitted(graph, objective, kind, saddle,
                                    dict(explored_from=int(origin), seed=int(k)),
                                    descent_settings))
            if planner is not None:
                planner.record(direction, converged=good,
                               energy_eV=saddle.energy_eV if good else None,
                               mode=saddle.mode if good else None, saddle=row.get("saddle"),
                               chosen_by=how)
            if settings.stiffening != "off" or settings.stalling != "off":
                row.update(_early_stops(saddle.history))
            row["force_calls"] = counted.calls - calls + (prior_calls if n == 0 else 0)
            rows.append(row)
    return rows
