"""Saddles with few evaluations: searches on a surface learned from energies and forces.

Pure, like :mod:`srxnkit.saddles`: the surface searched is an *objective*, a function of
flat coordinates ``x`` (A) returning ``(energy eV, forces eV/A)``.  It is worth its
overhead where one evaluation costs more than the linear algebra between two, some
hundredths of a second to seconds.

    kernels     radial covariance functions with three derivatives, finite at zero
                distance
    coordinates what structures are compared by: Cartesian coordinates, or inverse
                distances, with the curvature of the map itself
    model       what every learned surface has: observations, a cheap prior, prediction
                with variances and Hessian
    derivative_gp  a Gaussian process of energies and gradients
    linear_regression  linear in fixed functions, updated at a cost that does not grow
                with the structures known
    rff_blr     that on random Fourier features, a Gaussian process of fixed size
    basis_blr   that on splines and products of the coordinates
    feature_delta_blr  that on the features of a cheap network, its last layer corrected
    band_relaxation  a climbing-image band on it, as far as it is known
    saddle_walk a walk to a saddle of it, with its Hessian
    saddle_following  such walks from one start, each corrected by the force where it
                ended; the two curvatures that decide are measured
    barrier_model  barriers learned from descriptors of transitions, with their uncertainty
                and the errors when whole groups are left out
    two_stage_search  both in turn, one evaluation a round; the saddle is accepted by
                the force and the Hessian of the true surface

For ASE structures: :func:`srxnkit.atoms.surrogate_transition_state`.
"""

from __future__ import annotations

from . import (
    band_relaxation,
    barrier_model,
    basis_blr,
    coordinates,
    derivative_gp,
    feature_delta_blr,
    kernels,
    linear_regression,
    model,
    rff_blr,
    saddle_following,
    saddle_walk,
    two_stage_search,
)
from .barrier_model import BarrierModel, error_measures, grouped_errors
from .basis_blr import SplineBasis, SplineRegression
from .coordinates import CartesianCoordinates, CoordinateMap, InverseDistances
from .derivative_gp import RegressionSettings, SurrogateSurface
from .feature_delta_blr import LastLayerCorrection
from .linear_regression import ActivationFeatures, LinearSettings, LinearSurrogate
from .model import SurrogateModel, SurrogatePrediction, Uncertainty
from .rff_blr import FourierSettings, RandomFourierRegression
from .saddle_following import SurrogateFollowingSettings, surrogate_following
from .two_stage_search import (
    SurrogateSearchResult,
    SurrogateSearchSettings,
    surrogate_saddle_search,
)

__all__ = [
    "ActivationFeatures",
    "BarrierModel",
    "CartesianCoordinates",
    "CoordinateMap",
    "FourierSettings",
    "InverseDistances",
    "LastLayerCorrection",
    "LinearSettings",
    "LinearSurrogate",
    "RandomFourierRegression",
    "RegressionSettings",
    "SplineBasis",
    "SplineRegression",
    "SurrogateFollowingSettings",
    "SurrogateModel",
    "SurrogatePrediction",
    "SurrogateSearchResult",
    "SurrogateSearchSettings",
    "SurrogateSurface",
    "Uncertainty",
    "band_relaxation",
    "barrier_model",
    "basis_blr",
    "coordinates",
    "derivative_gp",
    "error_measures",
    "feature_delta_blr",
    "grouped_errors",
    "kernels",
    "linear_regression",
    "model",
    "rff_blr",
    "saddle_following",
    "saddle_walk",
    "surrogate_following",
    "surrogate_saddle_search",
    "two_stage_search",
]
