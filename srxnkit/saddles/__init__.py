"""Stationary points of a potential energy surface: minima and saddles.

Pure.  Every algorithm here takes an *objective* -- a function of a flat
coordinate vector ``x`` (A) returning ``(energy eV, forces eV/A)`` -- and never
an atoms object, a calculator or a file.  Whatever builds that function over
the active atoms of a structure -- an isolated molecule, a periodic slab with a
frozen substrate, a bulk supercell -- does so above this layer.  Nothing below
knows which.

    objective  the objective protocol, call counting and the rigid-body
               (translation/rotation) projector
    optimize   FIRE, as a stepper other algorithms interleave with, and a
               plain minimizer built on it
    curvature  finite-difference Hessian-vector products, the lowest
               curvature mode by Lanczos or by dimer rotation, and the full
               finite-difference Hessian
    dimer      minimum-mode following from any start: the dimer method
    directions a direction to leave a minimum along, from the bonds a step
               forms and breaks: the push of a single-ended search
    artn       the activation-relaxation technique (ARTn): leave a minimum
               along a direction until the lowest curvature turns negative,
               then converge onto the saddle
    following  Hessian eigenvector following (P-RFO) to a saddle of a chosen
               order, eigenmode-following relaxation to a true minimum, and
               the descent from a saddle to the two minima it joins
    push_design which way the next ARTn search should push: soft modes first,
               then away from what earlier pushes found, by expected
               improvement on the lowest saddle
    results    the result records the searches, and the paths built on them,
               return

Judgments about the results -- is it a first-order saddle, does it connect the
endpoints -- live in :mod:`srxnkit.validation.transition_checks`.
"""

from __future__ import annotations

from . import (
    artn,
    curvature,
    dimer,
    directions,
    following,
    objective,
    optimize,
    push_design,
    results,
    tracked_hessian,
)
from .artn import ARTnSettings, artn_search
from .dimer import DimerSettings, dimer_search
from .directions import bond_change_direction
from .following import (
    EigenvectorFollowingSettings,
    FollowingSettings,
    descend_from_saddle,
    eigenvector_following,
    leave_extra_negative_modes,
    relax_with_mode_following,
)
from .objective import CountedObjective, RigidProjector
from .optimize import Fire, LimitedBFGS, minimize
from .push_design import PushDesign, soft_directions, stiffness_quotient
from .results import MinimizationResult, MinimumResult, NEBResult, SaddleResult

__all__ = [
    "ARTnSettings",
    "CountedObjective",
    "DimerSettings",
    "EigenvectorFollowingSettings",
    "Fire",
    "FollowingSettings",
    "LimitedBFGS",
    "MinimizationResult",
    "MinimumResult",
    "NEBResult",
    "PushDesign",
    "RigidProjector",
    "SaddleResult",
    "artn",
    "artn_search",
    "bond_change_direction",
    "curvature",
    "descend_from_saddle",
    "dimer",
    "dimer_search",
    "directions",
    "eigenvector_following",
    "following",
    "leave_extra_negative_modes",
    "minimize",
    "objective",
    "optimize",
    "push_design",
    "relax_with_mode_following",
    "results",
    "soft_directions",
    "stiffness_quotient",
    "tracked_hessian",
]
