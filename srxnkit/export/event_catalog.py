"""The trusted transitions of a store as one checked hand-off file.

Only what :func:`~srxnkit.export.msdep_handoff.step_record` calls converged goes in; the names of the others
come back with the reason, so that a step does not go missing without a word.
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

__all__ = ["event_catalog", "write_event_catalog"]


def event_catalog(store: TransitionStore, header: Mapping,
                  species: Mapping[str, tuple[Atoms, int]] | None = None) -> tuple[dict, dict]:
    """``(catalog, left out)`` of the trusted transitions of ``store``.

    ``header`` -- ``system``, ``level_of_theory``, ``provenance`` and, if known, ``precursor``,
    ``reactant`` and ``surface_model``.  ``species`` -- ``{name: (atoms, binding atom)}`` whose
    room is wanted.  ``left out`` -- ``{name: checks that failed}``.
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
            left[record["name"]] = [c["id"] for c in step["verdict"]["checks"]
                                    if not c["passed"]]
    rooms = [species_room(name, *one) for name, one in (species or {}).items()]
    catalog = {"schema_version": SCHEMA_VERSION, **{name: header.get(name) for name in HEADER},
               "steric_primitives": {room["name"]: room for room in rooms},
               "reactions": steps, "steps": steps, "species_sterics": rooms}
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
