"""What the searches on an ASE structure return, key by key.

These are types for a reader and a type checker; the searches return plain
dictionaries, and nothing is checked while they run.  Under ``guards`` are the
verdicts, and ``trusted`` is false as soon as one failed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from ase import Atoms

    from ..paths import ConnectionGraph

__all__ = [
    "ConnectedPathArtifact",
    "MinimumArtifact",
    "PathArtifact",
    "RefinedPathArtifact",
    "SaddleArtifact",
    "SearchArtifact",
    "StepRecord",
]


class _Written(TypedDict, total=False):
    #: with a ``workdir``: the JSON file, and the structure files beside it
    path: str
    structures: dict[str, str]


class SearchArtifact(_Written):
    """What every search leaves: which atoms it moved and how, by which
    calculator (``provenance``), and its verdicts."""

    kind: str
    schema_version: int
    tag: str
    natoms: int
    active: list[int]
    n_active: int
    rigid: str
    species: list[str]
    pbc: list[bool]
    provenance: dict[str, Any]
    guards: dict[str, Any]
    trusted: bool


class MinimumArtifact(SearchArtifact):
    """Returned by :func:`~srxnkit.atoms.relax_to_minimum`; ``atoms`` is the
    structure at rest, ``verification`` its vibrational check or ``None``."""

    energy_eV: float
    fmax: float
    first_stationary_energy_eV: float | None
    lowest_curvature_eV_A2: float | None
    escaped_saddles: int
    cycles: list[dict[str, Any]]
    converged: bool
    reason: str
    force_calls: int
    settings: dict[str, Any]
    verification: dict[str, Any] | None
    atoms: Atoms


class SaddleArtifact(SearchArtifact):
    """Returned by :func:`~srxnkit.atoms.find_saddle`; ``atoms`` is the saddle,
    ``descent`` the minimum on each side of it, ``band`` is ``None``.

    With both ends given each side has a ``relation`` to the end it is ``related_to``, and
    ``saddle["step_of_ends"]`` says whether the reaction of the ends happens between the two
    (:mod:`srxnkit.atoms.end_relations`).  ``trusted`` takes a ``"symmetric"`` end as reached;
    ``reached`` names only an end that was itself reached."""

    method: str
    settings: dict[str, Any]
    saddle: dict[str, Any]
    endpoint_energies_eV: dict[str, float]
    verification: dict[str, Any] | None
    descent: dict[str, Any] | None
    band: dict[str, Any] | None
    atoms: Atoms


class PathArtifact(SaddleArtifact):
    """Returned by :func:`~srxnkit.atoms.minimum_energy_path`: the saddle of
    :class:`SaddleArtifact` with the band it was refined from, its barriers from
    either end, and the images of the band as it is and as it began."""

    initial_barrier_eV: float
    final_barrier_eV: float
    images: list[Atoms]
    start_images: list[Atoms]
    resolved_images: list[Atoms] | None


class RefinedPathArtifact(PathArtifact):
    """Returned by :func:`~srxnkit.atoms.refine_barrier_with_calculator`: ``images`` are
    the minimum, the saddle and the minimum, ``band`` is ``None``, and ``comparison`` holds
    the barriers of the calculator it started from beside its own, and the force calls."""

    comparison: dict[str, Any]


class ConnectedPathArtifact(SearchArtifact):
    """Returned by :func:`~srxnkit.atoms.connected_path`; ``chain`` is the way
    found through minima and saddles, ``atoms`` its structures in turn, both
    ``None`` when the ends were not joined, and ``stopped`` says why."""

    complete: bool
    stopped: str | None
    endpoints: dict[str, Any]
    chain: dict[str, Any] | None
    lower_routes_exhausted: bool | None
    database: dict[str, Any]
    cycles: list[dict[str, Any]]
    exploration: list[dict[str, Any]]
    force_calls: int
    atoms: list[Atoms] | None
    graph: ConnectionGraph


class StepRecord(TypedDict):
    """Returned by :func:`~srxnkit.atoms.barrier_between`: the barrier of one
    step and where it comes from, the band ``path`` or the ``chain``; ``trusted``,
    ``failure`` and ``failed_checks`` are of the one it comes from
    (:mod:`srxnkit.atoms.path_record`), and the force calls of both."""

    path: PathArtifact
    chain: ConnectedPathArtifact | None
    trusted: bool
    failure: str | None
    failed_checks: list[str]
    force_calls: int
    force_calls_by_part: dict[str, int]
    elementary: bool
    connected: bool
    converged: bool
    steps: list[dict[str, Any]]
    intermediates_below_endpoints: list
    ts_atoms: Atoms
    barrier_eV: float
