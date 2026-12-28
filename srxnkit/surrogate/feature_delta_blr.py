"""The difference to a cheap potential as a linear function of its own features.

Physics:
    ``E_high(x) = E_low(x) + dw^T h(x)``.  ``h`` is what a trained network computes
    before its last, linear layer, and is not trained further: only the correction
    ``dw`` of the last layer is learned, from the energies and forces of the costly
    surface.  With ``dw = 0`` the cheap potential is left as it was.  The correction can
    be no better than ``h``: where the features do not tell two structures apart, no
    ``dw`` does.

Algorithm:
    A linear model on ``h`` (:mod:`~srxnkit.surrogate.linear_regression`): no
    backpropagation through the weights, ``O((1 + D) p^2)`` for a structure and ``p``
    features.  Forces need ``dh/dx`` and the Hessian ``d2h/dx2``, so ``h`` is a
    :class:`~srxnkit.surrogate.coordinates.CoordinateMap`; a layer with known weights is
    :class:`~srxnkit.surrogate.linear_regression.ActivationFeatures`, and layers are put
    one on the other through its ``inner``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .linear_regression import LinearSettings, LinearSurrogate

if TYPE_CHECKING:
    from ..saddles.objective import Objective
    from .coordinates import CoordinateMap

__all__ = ["LastLayerCorrection"]


class LastLayerCorrection(LinearSurrogate):
    """Bayesian linear regression of the difference to ``low_fidelity`` on ``features``.

    Args:
        low_fidelity: the cheap potential, ``x -> (energy eV, forces eV/A)``.
        features: ``h``, fixed, with its derivatives.
        settings: what is assumed of ``dw``.
    """

    def __init__(self, low_fidelity: Objective, features: CoordinateMap,
                 settings: LinearSettings = LinearSettings()):
        if low_fidelity is None:
            raise ValueError("a correction needs a potential to correct")
        super().__init__(features, low_fidelity, settings)
