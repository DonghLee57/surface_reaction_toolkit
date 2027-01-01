"""The trusted transitions of a store as one checked hand-off file.

Only what :func:`~srxnkit.export.msdep_handoff.step_record` calls converged goes in.  The others are
listed under ``left_out`` with one of :data:`REASONS`, so that a step does not go missing without a word.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from .msdep_handoff import (
    HEADER,
    SCHEMA_VERSION,
    species_room,
    step_record,
    validate_handoff,
)

if TYPE_CHECKING:
    from ase import Atoms

    from .transition_store import TransitionStore

__all__ = ["REASONS", "event_catalog", "write_event_catalog"]

#: why a trusted transition is not handed on; only the last one says that something is wrong with it
REASONS = {
    "small_reverse_barrier": "a sound saddle, but the products fall back over next to nothing",
    "missing_data": "a number that the reader needs was not computed",
    "failed_check": "the record does not pass a check that a trusted transition should"}


def _reason(failed: list) -> str:
    return {("handoff.reverse_barrier",): "small_reverse_barrier",
            ("handoff.data",): "missing_data"}.get(tuple(failed), "failed_check")


def event_catalog(store: TransitionStore, header: Mapping,
                  species: Mapping[str, tuple[Atoms, int]] | None = None) -> tuple[dict, dict]:
    """``(catalog, left out)`` of the trusted transitions of ``store``.

    ``header`` -- ``system``, ``level_of_theory``, ``provenance`` and, if known, ``precursor``,
    ``reactant`` and ``surface_model``.  ``species`` -- ``{name: (atoms, binding atom)}`` whose
    room is wanted.  ``left out`` -- ``{name: {"reason": ..., "checks": [those that failed]}}``, with
    the barriers; the catalog holds the same as the list ``left_out``.
    """
    steps, left = [], {}
    for record in store.transitions():
        step = step_record({"level_of_theory": header.get("level_of_theory"),
                            "provenance": header.get("provenance"), "mechanism_tag": "other",
                            **record, "step_id": record["name"],
                            "ts_xyz_path": f"structures/{record['name']}.extxyz"},
                           store.folder)
        if step["converged"]:
            steps.append(step)
        else:
            failed = [c["id"] for c in step["verdict"]["checks"] if not c["passed"]]
            left[record["name"]] = dict(reason=_reason(failed), checks=failed,
                                        Ea_fwd_eV=step["Ea_fwd_eV"], Ea_rev_eV=step["Ea_rev_eV"])
    rooms = [species_room(name, *one) for name, one in (species or {}).items()]
    catalog = {"schema_version": SCHEMA_VERSION, **{name: header.get(name) for name in HEADER},
               "steric_primitives": {room["name"]: room for room in rooms},
               "reactions": steps, "steps": steps, "species_sterics": rooms,
               "left_out": [{"step_id": name, **why} for name, why in left.items()]}
    problems = validate_handoff(catalog)
    if problems:
        raise ValueError("; ".join(problems))
    return catalog, left


def write_event_catalog(store: TransitionStore, path: str | Path, header: Mapping,
                        species: Mapping[str, tuple[Atoms, int]] | None = None) -> Iterable[str]:
    """Write :func:`event_catalog` as JSON to ``path``; returns the names left out."""
    catalog, left = event_catalog(store, header, species)
    Path(path).write_text(json.dumps(catalog, indent=1, allow_nan=False), encoding="utf-8")
    return list(left)
