"""Transitions between minima kept in a folder: one line of JSON each, and their structures.

Every search adds a record, also one that failed: ``trusted`` says whether it holds, ``failure``
why not.  Lines are only added, so an interrupted run leaves what it had, and a last line cut
off is passed over.  Records of one transition share a key, made of the potential, the slab, both ends,
the channel, the mechanism and the sites.  :meth:`TransitionStore.transitions` gives one record for each
key: a trusted one before any other, then the one of the lowest barrier.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read, write

from ..graphs.bonds import molecule_bonds
from ..graphs.identity import digest, graph_name
from ..symmetry import surface_operations

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["FAILURES", "TransitionStore", "failure_of", "slab_name", "state_name"]

#: why a record is not trusted; ``needs_saddle`` is only in stores from before approaches were searched
FAILURES = ("wrong_saddle_order", "disconnected_descent", "barrierless", "steric_overlap",
            "step_limit", "role_violation", "needs_saddle", "same_minimum",
            "other_step")
KEY_FIELDS = ("calculator", "slab", "initial", "final", "channel", "mechanism_detail", "sites")


def slab_name(slab: Atoms) -> str:
    """One name for a clean slab: its cell, its layers and the number of its operations."""
    layers = Counter((s, round(float(z), 1)) for s, z in zip(
        slab.get_chemical_symbols(), slab.positions[:, 2] - slab.positions[:, 2].min(),
        strict=True))
    lengths = [round(float(v), 1) for v in slab.cell.cellpar()[[0, 1, 5]]]
    return digest(f"{lengths}{sorted(layers.items())}{len(surface_operations(slab))}")


def state_name(atoms: Atoms) -> str:
    """One name for a state by its bond graph, however its atoms are numbered.  Atoms on other
    sites with the same bonds have the same name; the sites are a part of the key."""
    from networkx import Graph, connected_components

    symbols = dict(enumerate(atoms.get_chemical_symbols()))
    graph = Graph(list(molecule_bonds(atoms)))
    graph.add_nodes_from(symbols)
    parts = [graph_name({i: symbols[i] for i in part}, list(graph.subgraph(part).edges))
             for part in connected_components(graph)]
    return digest("|".join(sorted(parts)))


def failure_of(path: Mapping) -> str | None:
    """Which of :data:`FAILURES` a path search ended with, ``None`` for a trusted one."""
    if path["trusted"]:
        return None
    seen = path.get("verification") or {}
    if seen.get("order", 1) != seen.get("expected_order", 1):
        return "wrong_saddle_order"
    sides = [side["reached"] for side in (path.get("descent") or {}).values()]
    if sides and sorted(map(str, sides)) != ["final", "initial"]:
        return "disconnected_descent"
    return "step_limit"


class TransitionStore:
    """The records in ``folder``: ``transitions.jsonl`` and ``structures/``."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.index = self.folder / "transitions.jsonl"
        (self.folder / "structures").mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict]:
        """Every record, in the order they were added."""
        if not self.index.exists():
            return []
        out = []
        lines = self.index.read_text(encoding="utf-8").split("\n")
        for number, line in enumerate(lines):
            try:
                if line:
                    out.append(json.loads(line))
            except json.JSONDecodeError:
                if number != len(lines) - 1:           # only the last may be cut off
                    raise
        return out

    def add(self, record: Mapping, structures: Mapping[str, Atoms]) -> str:
        """Add ``record``, with the fields of its key, ``trusted`` and, if not, ``failure``;
        ``structures`` -- ``initial``, ``final`` and, if there is one, ``saddle``.  Returns the
        name of the record."""
        missing = [name for name in (*KEY_FIELDS, "trusted") if record.get(name) is None]
        if missing:
            raise ValueError(f"a transition needs {', '.join(missing)}")
        if bool(record["trusted"]) == (record.get("failure") is not None):
            raise ValueError("a record is trusted, or says how it failed")
        if record.get("failure") not in (None, *FAILURES):
            raise ValueError(f"failure is one of {FAILURES}")
        if not {"initial", "final"} <= set(structures):
            raise ValueError("a transition needs its two ends")
        earlier = self.records()
        key = digest(json.dumps([record[name] for name in KEY_FIELDS]))
        name = f"{key[:16]}_{sum(r['key'] == key for r in earlier)}"
        states = [state for state in ("initial", "saddle", "final") if state in structures]
        write(self.folder / "structures" / f"{name}.extxyz",
              [_plain(structures[state]) for state in states])
        line = json.dumps({**record, "key": key, "name": name, "states": states},
                          default=_number, allow_nan=False)
        cut = self.index.exists() and not self.index.read_bytes().endswith(b"\n")
        if cut:                                        # drop the line that was not finished
            whole = "".join(json.dumps(r) + "\n" for r in earlier)
            self.index.write_text(whole, encoding="utf-8", newline="\n")
        with self.index.open("a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")
        return name

    def structures(self, name: str) -> dict:
        """``{state: atoms}`` of the record ``name``."""
        record = next(r for r in self.records() if r["name"] == name)
        found = read(self.folder / "structures" / f"{name}.extxyz", index=":")
        return dict(zip(record["states"], found, strict=True))

    def transitions(self, trusted_only: bool = True) -> list[dict]:
        """One record for each key, the trusted one of the lowest barrier first of all."""
        best: dict = {}
        for record in self.records():
            barrier = record.get("Ea_fwd_eV")
            rank = (not record["trusted"], np.inf if barrier is None else barrier)
            if record["key"] not in best or rank < best[record["key"]][0]:
                best[record["key"]] = rank, record
        return [r for _, r in best.values() if r["trusted"] or not trusted_only]


def _plain(atoms: Atoms) -> Atoms:
    out = atoms.copy()
    out.calc = None
    return out


def _number(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} in a record")
