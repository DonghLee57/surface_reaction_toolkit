"""Minima, saddles and paths of any ASE structure, through any ASE calculator.

    objective   the active atoms of a structure as an objective; what may move
                rigidly; endpoints unwrapped across periodic boundaries
    endpoints   a separately built endpoint renumbered onto the first by the
                least motion that keeps every bond, and the molecule that moves
    band_start  the first images of a band: IDPP, or ligands going around the
                metal where IDPP would tear one; given ones, or a string
    relaxation, saddle_search, band_search
                a minimum; a saddle from a point; a band relaxed, its top
                resolved and refined
    path_settings  :class:`SaddleSearchSettings`, :class:`MinimumPathSettings`
                and :class:`ConnectedPathSettings`: the settings of the
                searches, which also take them as keywords
    verify      the independent evidence: imaginary-mode count from a
                vibrational analysis, and the minima a descent from a saddle
                reaches
    search      :func:`relax_to_minimum`, :func:`find_saddle`,
                :func:`minimum_energy_path`: the three searches together
    connect     :func:`connected_path`: bands, every maximum refined and
                descended, until a chain of saddles joins two minima through
                their intermediates; and :func:`barrier_between`, one band that
                hands over to it when the band is not one elementary step;
                connection_database holds what such a search knows
    artifact_types  the dictionaries the searches return, key by key, as types
    vibrations  the Hessian of a structure by finite displacement, and its
                modes
    gas_phase   a gas molecule isolated in vacuum, relaxed to a true minimum,
                its modes measured
    structure_match  :func:`match_structures`: whether two structures are one,
                moved, turned and renumbered, and if not, why

The searches themselves are :mod:`srxnkit.saddles` and :mod:`srxnkit.paths`,
on flat coordinates; the judgments are :mod:`srxnkit.validation`.  ASE is
imported lazily and is needed only to call these.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import (
        artifact_types,
        artifacts,
        band_start,
        connect,
        endpoints,
        gas_phase,
        objective,
        search,
        structure_match,
        verify,
        vibrations,
    )
    from .artifact_types import (
        ConnectedPathArtifact,
        MinimumArtifact,
        PathArtifact,
        SaddleArtifact,
        StepRecord,
    )
    from .connect import barrier_between, connected_path
    from .gas_phase import GAS_VACUUM_A, isolated, relaxed_molecule
    from .objective import AtomsObjective, resolve_active, rigid_kind, unwrap_to
    from .path_settings import (
        ConnectedPathSettings,
        MinimumPathSettings,
        SaddleSearchSettings,
    )
    from .search import (
        SADDLE_METHODS,
        find_saddle,
        minimum_energy_path,
        relax_to_minimum,
    )
    from .structure_match import StructureMatch, match_structures
    from .verify import classify_stationary_point, descend_and_match
    from .vibrations import modes_from_calculator

__getattr__, __dir__ = on_demand(__name__, {
    "artifact_types": ("ConnectedPathArtifact", "MinimumArtifact", "PathArtifact",
                       "SaddleArtifact", "StepRecord"),
    "artifacts": (),
    "band_start": (),
    "connect": ("barrier_between", "connected_path"),
    "endpoints": (),
    "gas_phase": ("GAS_VACUUM_A", "isolated", "relaxed_molecule"),
    "objective": ("AtomsObjective", "resolve_active", "rigid_kind", "unwrap_to"),
    "path_settings": ("ConnectedPathSettings", "MinimumPathSettings",
                      "SaddleSearchSettings"),
    "search": ("SADDLE_METHODS", "find_saddle", "minimum_energy_path",
               "relax_to_minimum"),
    "structure_match": ("StructureMatch", "match_structures"),
    "verify": ("classify_stationary_point", "descend_and_match"),
    "vibrations": ("modes_from_calculator",),
})

__all__ = [
    "GAS_VACUUM_A",
    "SADDLE_METHODS",
    "AtomsObjective",
    "ConnectedPathArtifact",
    "ConnectedPathSettings",
    "MinimumArtifact",
    "MinimumPathSettings",
    "PathArtifact",
    "SaddleArtifact",
    "SaddleSearchSettings",
    "StepRecord",
    "StructureMatch",
    "artifact_types",
    "artifacts",
    "band_start",
    "barrier_between",
    "classify_stationary_point",
    "connect",
    "connected_path",
    "descend_and_match",
    "endpoints",
    "find_saddle",
    "gas_phase",
    "isolated",
    "match_structures",
    "minimum_energy_path",
    "modes_from_calculator",
    "objective",
    "relax_to_minimum",
    "relaxed_molecule",
    "resolve_active",
    "rigid_kind",
    "search",
    "structure_match",
    "unwrap_to",
    "verify",
    "vibrations",
]
