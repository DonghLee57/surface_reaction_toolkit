"""What every search on an ASE structure shares: its objective, the artifact it
leaves, the vibrational check of what it found, and the directions it starts in."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..saddles import ARTnSettings, DimerSettings, EigenvectorFollowingSettings
from ..saddles.objective import CountedObjective, RigidProjector
from ..validation import provenance
from ..validation.provenance import calculator_record, runtime_metadata
from ..validation.records import file_stem, write_json
from ..validation.verdicts import GuardReport
from .objective import AtomsObjective, rigid_kind
from .verify import classify_stationary_point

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
             "eigenvector": EigenvectorFollowingSettings}


def search_setup(atoms, calculator, active, rigid):
    objective = AtomsObjective(atoms, calculator, active)
    kind = rigid_kind(objective.atoms, objective.active, rigid)
    return objective, kind, CountedObjective(objective, RigidProjector(kind))


def artifact_record(kind: str, tag: str, objective, rigid: str, args: dict,
              report: GuardReport, **fields) -> dict:
    return dict(kind=kind, schema_version=SCHEMA_VERSION, tag=tag,
                natoms=objective.natoms, active=objective.active.tolist(),
                n_active=int(objective.active.size), rigid=rigid,
                species=objective.atoms.get_chemical_symbols(),
                pbc=[bool(p) for p in objective.atoms.pbc], **fields,
                provenance=provenance.record(
                    args, runtime=runtime_metadata(),
                    extra=calculator_record(objective.atoms.calc)),
                guards=report.to_dict(), trusted=report.trusted)


def write_artifact(artifact: dict, workdir, tag: str, frames: dict, *,
                   preserve: bool = True) -> dict:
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


def verified_order(objective, x, *, expected_order, rigid, delta_A, floor_meV,
                  label, report):
    found = classify_stationary_point(objective, x, expected_order=expected_order,
                                      rigid=rigid, delta_A=delta_A,
                                      floor_meV=floor_meV, label=label)
    report.extend(found.pop("report").verdicts)
    found.pop("modes")
    return found


def over_active_atoms(objective, direction):
    """A per-atom ``(natoms, 3)`` direction cut down to the active atoms."""
    if direction is None:
        return None
    d = np.asarray(direction, float)
    if d.ndim == 2 and d.shape[0] == objective.natoms:
        d = d[objective.active]
    return d.ravel()


def local_push(objective, atoms_to_push, seed):
    """A seeded random ``(natoms, 3)`` push on ``atoms_to_push`` only."""
    chosen = np.asarray(atoms_to_push, int)
    if chosen.size == 0 or not np.isin(chosen, objective.active).all():
        raise ValueError("push_atoms must be active (not frozen) atoms")
    push = np.zeros((objective.natoms, 3))
    push[chosen] = np.random.default_rng(seed).normal(size=(chosen.size, 3))
    return push
