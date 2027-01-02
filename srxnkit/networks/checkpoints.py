"""What the computation of a network leaves on disk, item by item, and reads again.

An item is what is computed by itself: a molecule, a state, the band of an edge.  With a
``workdir`` each has a folder of its own, written as soon as the item is done, by the process
that did it::

    workdir/states/<id>_<name>/record.json      the result, its structures to the last digit
    workdir/states/<id>_<name>/structure.extxyz the same structure, for other programs

With ``resume`` an item is read instead of computed when its record is there, names no error,
and was made from the same input: the structures it starts from, the settings, the version of
srxnkit, and the calculator as far as :func:`~srxnkit.validation.provenance.calculator_record`
can tell.  Two models of one class that say nothing of themselves look the same: give them
folders of their own.  Anything else is computed again, and the record that was there is kept
under ``.history``.

An item that raises does not stop the others: its record says the ``error``.
"""

from __future__ import annotations

import functools
import json
import traceback
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..graphs.identity import digest
from ..validation.provenance import calculator_record, library_state
from ..validation.records import file_stem, write_json
from ..validation.verdicts import Severity, Verdict

__all__ = ["Checkpoints", "RealizedState", "failure_verdict", "read_bands", "resume_verdict"]

RECORD = "record.json"
#: the most of an item's name that its folder's name repeats: paths are short on Windows
NAME_LENGTH = 40


@dataclass
class RealizedState:
    """A network state with its relaxed structure and energy."""

    key: str
    atoms: object            # relaxed ASE Atoms, atoms in the order of ``ids``
    ids: list
    energy_eV: float
    survived: bool           # the relaxed graph is the state's graph
    relaxed_to: str | None   # the key it relaxed into, when not
    mismatch: int            # bonds the embedded guess got wrong
    failed_checks: list = field(default_factory=list)    # of its relaxation


def _is_atoms(value) -> bool:
    return hasattr(value, "get_positions") and hasattr(value, "todict")


def _written(value) -> object:
    """``value`` as JSON can have it, for :func:`_read` to make it again."""
    if _is_atoms(value):
        return {"$atoms": value.todict()}
    if isinstance(value, Verdict):
        return {"$verdict": value.to_dict()}
    if isinstance(value, RealizedState):
        return {"$state": {f.name: getattr(value, f.name) for f in fields(value)}}
    if isinstance(value, np.ndarray):
        return {"$array": value.tolist(), "dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "todict"):                    # a constraint
        return value.todict()
    raise TypeError(f"a {type(value).__name__} cannot be written to a record")


def _read(d: dict) -> object:
    if "$atoms" in d:
        from ase import Atoms
        return Atoms.fromdict(d["$atoms"])
    if "$verdict" in d:
        return Verdict.from_dict(d["$verdict"])
    if "$state" in d:
        return RealizedState(**d["$state"])
    if "$array" in d:
        return np.array(d["$array"], dtype=d["dtype"])
    return d


def _named(value) -> object:
    """What of ``value`` a result depends on, as JSON can have it."""
    if _is_atoms(value):
        return [value.get_chemical_symbols(), np.round(value.get_positions(), 8) + 0.0,
                np.round(np.asarray(value.cell), 8) + 0.0, value.pbc,
                [c.todict() for c in value.constraints]]
    if is_dataclass(value) and not isinstance(value, type):
        return [type(value).__qualname__,
                {f.name: getattr(value, f.name) for f in fields(value)}]
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, functools.partial):
        return [value.func, value.args, value.keywords]
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    return f"{type(value).__module__}.{type(value).__qualname__}"


@dataclass(frozen=True)
class Checkpoints:
    """The folder of a computation, or none; given to every process that computes."""

    workdir: str | Path | None = None
    resume: bool = False

    def __post_init__(self) -> None:
        if self.resume and self.workdir is None:
            raise ValueError("resume needs the workdir of the run to go on with")

    def computed(self, group: str, key: Any, name: str, calculator: object, inputs: Any,
                 compute: Callable[[], dict], *, needed: bool = False,
                 structures: Callable[[dict], Mapping] | None = None) -> dict:
        """``compute()``, a dict, or the same from the record of an earlier run.

        ``inputs`` -- all it depends on beside ``calculator``.  ``origin`` in what is
        returned: ``"computed"``, ``"read"``, or ``"changed"`` when a record was there but
        of other input.  An exception becomes a dict with its ``error``; ``needed``: it is
        raised, since nothing can be said without this item.  ``structures`` names those
        of the result to write for other programs."""
        if self.workdir is None:
            return {**self._attempted(compute, needed), "origin": "computed"}
        root, ident = Path(self.workdir) / group, digest(json.dumps(key))[:12]
        folder = next(iter(sorted(root.glob(f"{ident}_*"))),
                      root / f"{ident}_{file_stem(name)[:NAME_LENGTH].rstrip('. ')}")
        depends = digest(json.dumps([__version__, calculator_record(calculator), inputs],
                                    default=_named, sort_keys=True))
        origin, old = "computed", _record(folder) if self.resume else None
        if old is not None and "error" not in old["result"]:
            if old["depends"] == depends:
                return {**old["result"], "origin": "read"}
            origin = "changed"
        result = self._attempted(compute, needed)
        record = dict(name=name, key=key, depends=depends, srxnkit=library_state(), result=result)
        try:
            write_json(folder / RECORD, record, preserve=True, default=_written)
        except TypeError as err:                    # a rate of an unknown kind, say
            warnings.warn(f"{name} is not kept in {folder}: {err}", UserWarning, stacklevel=2)
        if structures is not None and "error" not in result:
            _write_structures(folder, structures(result))
        return {**result, "origin": origin}

    @staticmethod
    def _attempted(compute, needed: bool) -> dict:
        try:
            return compute()
        except Exception as err:
            if needed:
                raise
            return dict(error=f"{type(err).__name__}: {err}", traceback=traceback.format_exc())


def _record(folder: Path) -> dict | None:
    """The record in ``folder``; ``None`` when there is none that can be read."""
    try:
        return json.loads((folder / RECORD).read_text(encoding="utf-8"), object_hook=_read)
    except (FileNotFoundError, ValueError):
        return None


def _write_structures(folder: Path, structures: Mapping) -> None:
    from ase.io import write
    for name, atoms in structures.items():
        try:
            write(folder / f"{name}.extxyz", atoms, format="extxyz")
        except Exception as err:  # noqa: BLE001 -- the record has them
            warnings.warn(f"{folder / name}.extxyz is not written: {err}", UserWarning,
                          stacklevel=3)


def read_bands(workdir: str | Path, *, group: str = "bands") -> dict:
    """``{(source, target): record}`` of every band a run left in ``workdir``, for
    :func:`~.refined_bands.refine_network_bands` on another machine, say; without a network
    or a calculator.  Those of earlier runs in the same folder are among them.  ``group`` --
    ``"refined"`` for the refined ones."""
    out = {}
    for path in sorted((Path(workdir) / group).glob(f"*/{RECORD}")):
        found = _record(path.parent)
        if found is not None and "record" in found["result"]:
            out[tuple(found["key"])] = found["result"]["record"]
    return out


def failure_verdict(errors: Mapping[str, str], total: int, what: str) -> Verdict:
    """``network.computed``: FAIL when some of ``total`` items raised instead of giving a
    result, ``errors`` by name."""
    return Verdict(
        "network.computed", Severity.FAIL if errors else Severity.PASS,
        f"{total - len(errors)} of {total} {what} were computed", float(len(errors)),
        "0 stopped by an error", "; ".join(f"{k}: {v}" for k, v in errors.items()),
        interpretation="" if not errors else
        "The calculation raised an error, which says nothing of the chemistry: what is "
        "missing is unknown, not absent.  With a workdir, resume=True tries it again.")


def resume_verdict(items: Iterable[tuple[str, dict]], what: str) -> Verdict:
    """``network.resumed``: how many of ``items``, ``(name, result)``, were read from an
    earlier run, and which were there but of other input."""
    items = list(items)
    read = sum(r.get("origin") == "read" for _, r in items)
    changed = [name for name, r in items if r.get("origin") == "changed"]
    return Verdict(
        "network.resumed", Severity.INFO, f"{read} of {len(items)} {what} read from the workdir",
        float(read), "recorded, not judged",
        f"computed again, their input changed: {changed}" if changed else "",
        blind_to="a change of the calculator that its class and parameters do not show")
