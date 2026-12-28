"""Derivatives of the kernels, the coordinates and the regression, each order against
central differences of the analytic order below it."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from muller_brown import muller_brown

from srxnkit.numerics import rotation_about
from srxnkit.surrogate.coordinates import CartesianCoordinates, InverseDistances
from srxnkit.surrogate.derivative_gp import RegressionSettings, SurrogateSurface
from srxnkit.surrogate.kernels import KERNELS

STEP = 1.0e-5
TETRAHEDRON = 0.6 * np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def _central(function, x, h=STEP):
    """The derivative by each coordinate, as the last axis."""
    return np.stack([(function(x + h * e) - function(x - h * e)) / (2 * h)
                     for e in np.eye(x.size)], axis=-1)


def _close(analytic, numerical, tolerance=1e-7, terms=0.0):
    """``terms``: the size of what is summed to the function that was differenced; the
    difference quotient carries its rounding."""
    assert np.abs(analytic - numerical).max() < (
        tolerance * np.abs(analytic).max() + 1e-15 * terms / STEP)


@every("name", KERNELS)
def test_each_derivative_of_a_kernel_is_that_of_the_order_below(name):
    rng = np.random.default_rng(3)
    kernel = KERNELS[name]
    for scale in (0.2, 1.0, 3.0):
        a, b = rng.normal(size=(2, 4)) * scale
        found = kernel.tensors(a, b, 1.3)
        for order in (1, 2, 3):
            _close(found[order], _central(
                lambda x, b=b, n=order - 1: np.asarray(kernel.tensors(x, b, 1.3)[n]), a))
    # at zero distance: finite, the odd orders zero, and approached without a jump
    zero, near = (kernel.tensors(b + shift, b, 1.3) for shift in (0.0, 1e-9))
    assert not zero[1].any() and not zero[3].any()
    assert all(np.abs(p - q).max() < 1e-7 for p, q in zip(zero, near))


def _cell_case():
    """Two of five atoms move in a cell so small that images count."""
    x = np.random.default_rng(5).uniform(0, 4.0, (5, 3))
    x[:, 2] *= 0.8
    cell = np.array([[4.2, 0, 0], [1.1, 4.0, 0], [0, 0, 12.0]])
    return x, InverseDistances(x, [1, 3], cell=cell, pbc=(True, True, False),
                               cutoff_A=5.0)


def _coordinates():
    rng = np.random.default_rng(1)
    free = TETRAHEDRON + rng.normal(size=(4, 3)) * 0.1
    periodic, map_ = _cell_case()
    return {"Cartesian": (CartesianCoordinates(), free),
            "all pairs": (InverseDistances(free), free),
            "held atoms in a cell": (map_, periodic[[1, 3]])}


@every("name", ["Cartesian", "all pairs", "held atoms in a cell"])
def test_the_chain_rule_of_the_coordinates(name):
    q, x = _coordinates()[name]
    x = x.ravel()
    w = np.random.default_rng(0).normal(size=q.features(x).shape[1])
    _close(q.jacobian(x), _central(lambda y: q.features(y)[0], x))
    assert np.allclose(q.pullback(x, w)[0], q.jacobian(x).T @ w, atol=1e-13)
    curvature = q.weighted_curvature(x, w)
    if name != "Cartesian":
        _close(curvature, _central(lambda y: q.pullback(y, w)[0], x))


def _harmonic(x):
    return 0.15 * float(x @ x), -0.3 * x


def _learned(coordinates, x, *, kernel="rbf", prior=None, points=6, spread=0.1, **more):
    """A surface fitted to a smooth function of the distances about ``x``."""
    rng = np.random.default_rng(7)
    pairs = InverseDistances(x) if len(x) > 1 else None

    def truth(y):
        if pairs is None:
            return muller_brown(y)
        d = pairs.features(y)
        e = np.exp(-1.5 * (1.0 / d - 1.6))
        r = 1.0 / d
        return float((e**2 - 2 * e).sum()), -pairs.pullback(
            y, -(r**2) * (-3.0 * e**2 + 3.0 * e))[0]

    surface = SurrogateSurface(coordinates, prior, RegressionSettings(kernel=kernel, **more))
    for _ in range(points):
        y = x.ravel() + rng.normal(size=x.size) * spread
        surface.add(y, *truth(y))
    surface.fit()
    return surface, truth


@every("kernel, name, prior", [(k, c, p) for k in KERNELS for c in (
    "Cartesian", "all pairs", "held atoms in a cell") for p in (None, _harmonic)])
def test_forces_and_hessian_are_the_derivatives_of_the_mean(kernel, name, prior):
    """The Hessian with ``sum_k dE/dq_k d2q_k/dx2``: without it this fails."""
    coordinates, x = _coordinates()[name]
    surface, _ = _learned(coordinates, x, kernel=kernel, prior=prior)
    y = x.ravel() + 0.07
    terms = np.abs(surface._alpha).sum() + np.abs(surface._pushed).sum() / surface.length
    _close(-surface(y)[1], _central(lambda z: np.asarray(surface(z)[0]), y), terms=terms)
    known = None if prior is None else 0.3 * np.eye(y.size)
    _close(surface.hessian(y, known), -_central(lambda z: surface(z)[1], y),
           terms=terms)
    if prior is not None:
        assert np.allclose(surface.hessian(y), surface.hessian(y, known), atol=1e-8)


@every("name", ["Cartesian", "all pairs"])
def test_what_was_observed_is_given_back_with_little_uncertainty(name):
    """The sign of the forces: turned, no surface fits the data."""
    coordinates, x = _coordinates()[name]
    surface, truth = _learned(coordinates, x)
    for o in surface.observations:
        energy, forces = surface(o.x)
        assert abs(energy - truth(o.x)[0]) < 5e-3
        assert np.abs(forces - truth(o.x)[1]).max() < 2e-2
        assert surface.uncertainty(o.x).force_eV_A < 5e-3
    away = surface.uncertainty(x.ravel() * 3.0)
    assert away.force_eV_A > 0.05 and away.energy_eV > 0.05


def test_the_variance_is_the_scatter_of_surfaces_that_fit():
    """Against the textbook formula with a difference quotient for the forces."""
    surface, _ = _learned(CartesianCoordinates(), np.zeros((1, 3)), points=3)
    x, h = np.array([0.4, -0.3, 0.2]), 1e-3
    found = surface.uncertainty(x)

    def covariance(a, b):
        """Of the posterior energy between two points."""
        from scipy.linalg import solve_triangular

        from srxnkit.surrogate.derivative_gp import _covariance
        q = np.array([a, b])
        j = np.array([np.eye(3)] * 2)
        s2 = surface.amplitude_eV**2
        cross = s2 * _covariance(surface.kernel, surface._geometry(
            surface._q, surface._j, q, j), surface.length)[0][:, [0, 4]]
        half = solve_triangular(surface._factor, cross, lower=True)
        left = 1.0 - surface._ones_weights @ cross
        own = s2 * surface.kernel.derivatives(((a - b)**2).sum() / surface.length**2)[0]
        return own - half[:, 0] @ half[:, 1] + left[0] * left[1] / surface._precision

    assert found.energy_eV**2 == pytest.approx(covariance(x, x), rel=1e-8)
    trace = sum((covariance(x + h * e, x + h * e) - 2 * covariance(x + h * e, x - h * e)
                 + covariance(x - h * e, x - h * e)) / (4 * h * h) for e in np.eye(3))
    assert found.force_trace == pytest.approx(trace, rel=1e-3)
    assert found.force_eV_A == pytest.approx(np.sqrt(trace), rel=1e-3)


def test_inverse_distances_do_not_see_rigid_motion():
    rng = np.random.default_rng(2)
    x = TETRAHEDRON + rng.normal(size=(4, 3)) * 0.1
    q = InverseDistances(x)
    surface, _ = _learned(q, x)
    size = np.abs(surface._pushed).sum()
    for _ in range(4):
        turn = rotation_about(rng.normal(size=3), rng.uniform(0, 360))
        moved = x @ turn.T + rng.normal(size=3)
        assert np.abs(q.features(moved.ravel()) - q.features(x.ravel())).max() < 1e-12
        (e0, f0), (e1, f1) = surface(x.ravel()), surface(moved.ravel())
        # rounding is that of a sum of weights of this size, not of its value
        assert abs(e1 - e0) < 1e-12 * max(size, 1.0)
        assert np.abs(f1.reshape(-1, 3) - f0.reshape(-1, 3) @ turn.T).max() < 1e-12 * max(
            size, 1.0)
    mirrored = x * [1, 1, -1]
    assert np.allclose(q.features(mirrored.ravel()), q.features(x.ravel()))


@every("kernel", KERNELS)
def test_the_slope_of_the_posterior_of_the_hyperparameters(kernel):
    # a small noise makes the covariance ill-conditioned, and the value it gives noisy
    surface, _ = _learned(CartesianCoordinates(), np.zeros((1, 3)), kernel=kernel,
                          noise_energy_eV=0.02, noise_force_eV_A=0.05)
    p = np.log([0.7, 1.9])
    _close(surface.negative_log_posterior(p)[1],
           _central(lambda v: np.asarray(surface.negative_log_posterior(v)[0]), p, 1e-4),
           1e-6)


def test_guards_of_the_regression():
    """Two points do not collapse the length, the zero of energy does not matter, a
    near-duplicate is one point, a collision is capped, and a factor that was extended is
    the one computed anew."""
    settings = RegressionSettings()
    first = SurrogateSurface(settings=settings)
    shifted = SurrogateSurface(settings=settings)
    for x in ([0.0, 0, 0], [0.6, 0.1, 0]):
        e, f = muller_brown(x)
        first.add(x, e, f)
        shifted.add(x, e + 1000.0, f)
    first.fit()
    shifted.fit()
    assert 0.2 < first.length < 5.0 and 0.05 < first.amplitude_eV < 20.0
    y = np.array([0.3, 0.2, 0.0])
    assert shifted(y)[0] - first(y)[0] == pytest.approx(1000.0, abs=1e-6)
    assert np.allclose(shifted(y)[1], first(y)[1], atol=1e-6)

    assert first.add([0.6, 0.1, 1e-5], 0.0, np.zeros(3)) == "replaced"
    assert len(first.observations) == 2
    assert first.add([0.6, 0.9, 0], 1e6, [0, 1e8, 0]) == "capped"
    assert first.add([2.0, 0, 0], np.nan, [np.inf] * 3) == "capped"
    first.fit()
    assert np.isfinite(first(y)[0]) and first.observations[2].forces[1] == 30.0
    assert first(np.array([0.6, 0.9, 0]))[0] < 1e3

    e, f = muller_brown(y)
    first.add(y, e, f)
    first.fit(optimize=False)
    extended = first(y + 0.1), first.uncertainty(y + 0.1).energy_eV
    first._factor = None
    first.fit(optimize=False)
    assert first(y + 0.1)[0] == pytest.approx(extended[0][0], abs=1e-6)
    assert first.uncertainty(y + 0.1).energy_eV == pytest.approx(extended[1], abs=1e-6)
