"""Saddles with few evaluations: a Gaussian process learned from energies and forces.

Pure, like :mod:`srxnkit.saddles`: the surface searched is an *objective*, a function of
flat coordinates ``x`` (A) returning ``(energy eV, forces eV/A)``.  It is worth its
overhead where one evaluation costs more than the linear algebra between two, some
hundredths of a second to seconds.

    kernels     radial covariance functions with three derivatives, finite at zero
                distance
    coordinates what structures are compared by: Cartesian coordinates, or inverse
                distances, with the curvature of the map itself
    regression  the surface learned, alone or as the difference to a cheap one: energy,
                forces, Hessian, and how uncertain energy and forces are
    band_relaxation  a climbing-image band on it, as far as it is known
    saddle_walk a walk to a saddle of it, with its Hessian
    two_stage_search  both in turn, one evaluation a round; the saddle is accepted by
                the force and the Hessian of the true surface

For ASE structures: :func:`srxnkit.atoms.surrogate_transition_state`.
"""

from __future__ import annotations

from . import (
    band_relaxation,
    coordinates,
    kernels,
    regression,
    saddle_walk,
    two_stage_search,
)
from .coordinates import CartesianCoordinates, CoordinateMap, InverseDistances
from .regression import RegressionSettings, SurrogateSurface, Uncertainty
from .two_stage_search import (
    SurrogateSearchResult,
    SurrogateSearchSettings,
    surrogate_saddle_search,
)

__all__ = [
    "CartesianCoordinates",
    "CoordinateMap",
    "InverseDistances",
    "RegressionSettings",
    "SurrogateSearchResult",
    "SurrogateSearchSettings",
    "SurrogateSurface",
    "Uncertainty",
    "band_relaxation",
    "coordinates",
    "kernels",
    "regression",
    "saddle_walk",
    "surrogate_saddle_search",
    "two_stage_search",
]
