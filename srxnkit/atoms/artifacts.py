"""What every search on an ASE structure shares: its objective, the artifact it
leaves, the vibrational check of what it found, and the directions it starts in."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..saddles import ARTnSettings, DimerSettings, EigenvectorFollowingSettings
from ..saddles.objective import CountedObjective, RigidProjector
from ..surrogate.saddle_following import SurrogateFollowingSettings
from ..validation import provenance
from ..validation.provenance import calculator_record, runtime_metadata
from ..validation.records import file_stem, write_json
from ..validation.verdicts import GuardReport
from .objective import AtomsObjective, rigid_kind
from .verify import classify_stationary_point

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = [
    "SADDLE_SETTINGS",
    "SCHEMA_VERSION",
    "artifact_record",
    "local_push",
    "over_active_atoms",
    "search_setup",
    "verified_order",
    "write_artifact",
]

SCHEMA_VERSION = 1
#: the settings each saddle method takes
SADDLE_SETTINGS = {"dimer": DimerSettings, "artn": ARTnSettings,
             "eigenvector": EigenvectorFollowingSettings,
             "surrogate": SurrogateFollowingSettings}


def search_setup(atoms: Atoms, calculator: Calculator | None,
                 active: Iterable[int] | None, rigid: str) -> tuple:
    """``(objective, rigid kind, counted objective)`` of a search on ``atoms``: its
    active coordinates, what of them moves as a whole, and the force calls counted.
    """
    objective = AtomsObjective(atoms, calculator, active)
    kind = rigid_kind(objective.atoms, objective.active, rigid)
    return objective, kind, CountedObjective(objective, RigidProjector(kind))


def artifact_record(kind: str, tag: str, objective: AtomsObjective, rigid: str,
                    args: dict, report: GuardReport, **fields) -> dict:
    """What every artifact says: what was asked, of which atoms, by which calculator
    and code, and the verdicts; ``fields`` are the kind's own.
    """
    return dict(kind=kind, schema_version=SCHEMA_VERSION, tag=tag,
                natoms=objective.natoms, active=objective.active.tolist(),
                n_active=int(objective.active.size), rigid=rigid,
                species=objective.atoms.get_chemical_symbols(),
                pbc=[bool(p) for p in objective.atoms.pbc], **fields,
                provenance=provenance.record(
                    args, runtime=runtime_metadata(),
                    extra=calculator_record(objective.atoms.calc)),
                guards=report.to_dict(), trusted=report.trusted)


def write_artifact(artifact: dict, workdir: str | Path | None, tag: str, frames: dict,
                   *, preserve: bool = True) -> dict:
    """``artifact`` as JSON under ``workdir`` beside one extended-XYZ file per
    named structure (or list of them); nothing without a ``workdir``.  A
    different record already there is kept as a previous revision; with
    ``preserve=False``, a run rewriting its own checkpoint, it is replaced."""
    if workdir is None:
        return artifact
    from ase.io import write as ase_write
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, structure in frames.items():
        path = root / f"{file_stem(f'{tag}_{name}')}.extxyz"
        ase_write(path, structure, format="extxyz")
        files[name] = path.name
    artifact["structures"] = files
    out = root / f"{tag}_{artifact['kind']}.json"
    artifact["path"] = str(out)
    write_json(out, artifact, preserve=preserve)
    return artifact


def verified_order(objective: AtomsObjective, x: np.ndarray, *, expected_order: int,
                   rigid: str, delta_A: float, floor_meV: float, label: str,
                   report: GuardReport) -> dict:
    """The vibrational check of ``x`` as a record without its modes; its verdicts go
    into ``report``.
    """
    found = classify_stationary_point(objective, x, expected_order=expected_order,
                                      rigid=rigid, delta_A=delta_A,
                                      floor_meV=floor_meV, label=label)
    report.extend(found.pop("report").verdicts)
    found.pop("modes")
    return found


def over_active_atoms(objective: AtomsObjective,
                      direction: np.ndarray | None) -> np.ndarray | None:
    """A per-atom ``(natoms, 3)`` direction cut down to the active atoms."""
    if direction is None:
        return None
    d = np.asarray(direction, float)
    if d.ndim == 2 and d.shape[0] == objective.natoms:
        d = d[objective.active]
    return d.ravel()


def local_push(objective: AtomsObjective, atoms_to_push: Iterable[int],
               seed: int) -> np.ndarray:
    """A seeded random ``(natoms, 3)`` push on ``atoms_to_push`` only."""
    chosen = np.asarray(atoms_to_push, int)
    if chosen.size == 0 or not np.isin(chosen, objective.active).all():
        raise ValueError("push_atoms must be active (not frozen) atoms")
    push = np.zeros((objective.natoms, 3))
    push[chosen] = np.random.default_rng(seed).normal(size=(chosen.size, 3))
    return push
