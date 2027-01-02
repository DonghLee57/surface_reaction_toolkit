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
    path_record  :func:`path_fields`, a path search in plain numbers, and :func:`failure_of`,
                why one is not trusted
    artifact_types  the dictionaries the searches return, key by key, as types
    vibrations  the Hessian of a structure by finite displacement, and its
                modes
    mlip        :func:`load_umlip`, a machine-learned potential by its name as a
                calculator; :func:`refine_barrier_with_calculator`, a barrier of a
                fast one converged again with an accurate one;
                :func:`spin_coverage`, whether radicals are beyond it
    gas_phase   a gas molecule isolated in vacuum, relaxed to a true minimum,
                its modes measured
    surrogate_path  :func:`surrogate_transition_state`, the saddle between two minima
                with few calls of a costly calculator
    tfmc        :func:`force_bias_walk`, a walk that changes bonds in few evaluations, and
                :func:`collect_rearrangements`, the pairs of minima any walk went through
    transition_features  descriptors of a transition from its two ends, and a guessed saddle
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
        mlip,
        objective,
        path_record,
        search,
        structure_match,
        surrogate_path,
        tfmc,
        transition_features,
        verify,
        vibrations,
    )
    from .artifact_types import (
        ConnectedPathArtifact,
        MinimumArtifact,
        PathArtifact,
        RefinedPathArtifact,
        SaddleArtifact,
        StepRecord,
    )
    from .connect import barrier_between, connected_path
    from .gas_phase import GAS_VACUUM_A, isolated, relaxed_molecule
    from .mlip import (
        MLIPHandle,
        load_umlip,
        refine_barrier_with_calculator,
        spin_coverage,
    )
    from .objective import AtomsObjective, resolve_active, rigid_kind, unwrap_to
    from .path_record import failure_of, path_fields
    from .path_settings import (
        QUICK_DESCENT,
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
    from .surrogate_path import surrogate_transition_state
    from .tfmc import ForceBiasSettings, collect_rearrangements, force_bias_walk
    from .transition_features import (
        guessed_saddle,
        saddle_place,
        transition_descriptors,
    )
    from .verify import classify_stationary_point, descend_and_match
    from .vibrations import modes_from_calculator

__getattr__, __dir__ = on_demand(__name__, {
    "artifact_types": ("ConnectedPathArtifact", "MinimumArtifact", "PathArtifact",
                       "RefinedPathArtifact", "SaddleArtifact", "StepRecord"),
    "artifacts": (),
    "band_start": (),
    "connect": ("barrier_between", "connected_path"),
    "endpoints": (),
    "gas_phase": ("GAS_VACUUM_A", "isolated", "relaxed_molecule"),
    "mlip": ("MLIPHandle", "load_umlip", "refine_barrier_with_calculator",
             "spin_coverage"),
    "objective": ("AtomsObjective", "resolve_active", "rigid_kind", "unwrap_to"),
    "path_record": ("failure_of", "path_fields"),
    "path_settings": ("QUICK_DESCENT", "ConnectedPathSettings", "MinimumPathSettings",
                      "SaddleSearchSettings"),
    "search": ("SADDLE_METHODS", "find_saddle", "minimum_energy_path",
               "relax_to_minimum"),
    "structure_match": ("StructureMatch", "match_structures"),
    "surrogate_path": ("surrogate_transition_state",),
    "transition_features": ("guessed_saddle", "saddle_place", "transition_descriptors"),
    "tfmc": ("ForceBiasSettings", "collect_rearrangements", "force_bias_walk"),
    "verify": ("classify_stationary_point", "descend_and_match"),
    "vibrations": ("modes_from_calculator",),
})

__all__ = [
    "GAS_VACUUM_A",
    "QUICK_DESCENT",
    "SADDLE_METHODS",
    "AtomsObjective",
    "ConnectedPathArtifact",
    "ConnectedPathSettings",
    "ForceBiasSettings",
    "MLIPHandle",
    "MinimumArtifact",
    "MinimumPathSettings",
    "PathArtifact",
    "RefinedPathArtifact",
    "SaddleArtifact",
    "SaddleSearchSettings",
    "StepRecord",
    "StructureMatch",
    "artifact_types",
    "artifacts",
    "band_start",
    "barrier_between",
    "classify_stationary_point",
    "collect_rearrangements",
    "connect",
    "connected_path",
    "descend_and_match",
    "endpoints",
    "failure_of",
    "find_saddle",
    "force_bias_walk",
    "gas_phase",
    "guessed_saddle",
    "isolated",
    "load_umlip",
    "match_structures",
    "minimum_energy_path",
    "mlip",
    "modes_from_calculator",
    "objective",
    "path_fields",
    "path_record",
    "refine_barrier_with_calculator",
    "relax_to_minimum",
    "relaxed_molecule",
    "resolve_active",
    "rigid_kind",
    "saddle_place",
    "search",
    "spin_coverage",
    "structure_match",
    "surrogate_path",
    "surrogate_transition_state",
    "tfmc",
    "transition_descriptors",
    "transition_features",
    "unwrap_to",
    "verify",
    "vibrations",
]
