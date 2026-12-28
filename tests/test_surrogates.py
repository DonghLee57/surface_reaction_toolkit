"""Every surrogate by the same rules: forces and Hessian are the derivatives of the
energy, a structure worked in is as good as all at once, and rigid motion changes
nothing where the coordinates are distances."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from model_surfaces import leps_line, leps_space
from muller_brown import MINIMUM_A, SADDLE, muller_brown

from srxnkit.numerics import rotation_about
from srxnkit.paths import NEBSettings
from srxnkit.saddles.objective import CountedObjective
from srxnkit.surrogate import (
    ActivationFeatures,
    CartesianCoordinates,
    FourierSettings,
    InverseDistances,
    LastLayerCorrection,
    LinearSettings,
    RandomFourierRegression,
    SplineBasis,
    SplineRegression,
    SurrogateSearchSettings,
    SurrogateSurface,
    surrogate_saddle_search,
)

BENT = np.array([[-1.0, 0, 0], [0, 0.4, 0], [1.1, 0, 0.2]])
#: noise at which the normal equations themselves are good to ten digits
COARSE = dict(noise_energy_eV=0.03, noise_force_eV_A=0.03)


def _weak(x):
    return 0.15 * float(x @ x), -0.3 * x


def _layer(inner, x, count=40):
    rng = np.random.default_rng(2)
    q = inner.features(x).shape[1]
    return ActivationFeatures(inner, rng.normal(size=(count, q)), rng.normal(size=count))


def _model(name, distances, settings=None):
    """``(model, a structure, its surface)``."""
    x = (BENT if distances else np.array([0.1, 0.7, 0.1])).ravel()
    q = InverseDistances(BENT) if distances else CartesianCoordinates()
    near = x + np.random.default_rng(4).normal(size=(4, x.size)) * 0.15
    more = settings or {}
    made = {
        "gp": lambda: SurrogateSurface(q),
        "fourier": lambda: RandomFourierRegression(q, None, FourierSettings(count=80, **more)),
        "matern": lambda: RandomFourierRegression(
            q, _weak, FourierSettings(count=80, kernel="matern52", **more)),
        "spline": lambda: SplineRegression(SplineBasis(q, near, spacing_A=0.6), None,
                                           LinearSettings(**more)),
        "pairs": lambda: SplineRegression(SplineBasis(q, near, spacing_A=0.6, max_tensor=0),
                                          _weak, LinearSettings(**more)),
        "layer": lambda: LastLayerCorrection(_weak, _layer(q, x), LinearSettings(**more)),
    }[name]()
    return made, x, leps_space if distances else muller_brown


LINEAR = ("fourier", "matern", "spline", "pairs", "layer")


def _five_point(function, x, h=2e-3):
    """Central differences of fourth order, the last axis the coordinate."""
    return np.stack([(8.0 * (function(x + h * e) - function(x - h * e))
                      - (function(x + 2 * h * e) - function(x - 2 * h * e))) / (12.0 * h)
                     for e in np.eye(x.size)], axis=-1)


@every("name, distances", [(n, d) for n in ("gp", *LINEAR) for d in (False, True)])
def test_energy_forces_and_hessian_agree(name, distances):
    """To 1e-7 of the largest component, against central differences."""
    model, x, surface = _model(name, distances)
    rng = np.random.default_rng(6)
    for shift in rng.normal(size=(6, x.size)) * 0.15:
        model.update(x + shift, *surface(x + shift))
    model.fit()
    y = x + 0.0171
    said = model.predict(y)
    for analytic, function in ((-said.forces, lambda z: np.asarray(model(z)[0])),
                               (said.hessian, lambda z: -model(z)[1])):
        # the splines have a jump in the third derivative: steps that seldom meet one
        found = min(np.abs(analytic - _five_point(function, y, h)).max()
                    for h in (2e-3, 5e-4, 1e-4))
        assert found < 1e-7 * np.abs(analytic).max()
    assert said.energy_variance > 0.0 and (said.force_variance > 0.0).all()


@every("name", LINEAR)
def test_one_structure_at_a_time_is_all_at_once(name):
    """Weights and variance against ``np.linalg.solve`` on the whole normal equations."""
    model, x, surface = _model(name, False, COARSE)
    points = x + np.random.default_rng(8).normal(size=(9, x.size)) * 0.2
    for y in points:
        model.update(y, *surface(y))
    b, y = model._rows / model._sd[:, None], model._values / model._sd
    a = b.T @ b + np.eye(b.shape[1]) / model.amplitude_eV**2
    weights = np.linalg.solve(a, b.T @ y)
    assert np.abs(weights[1:] - model.weights).max() < 1e-10 * np.abs(weights).max()
    row = np.append(model.settings.constant_ratio, model.coordinates.features(x)[0])
    whole = row @ np.linalg.solve(a, row)
    said = model.predict(x)
    assert abs(said.energy_variance - whole) < 1e-10 * whole
    # at the noise of a computed force the normal equations are good to seven digits only,
    # the update to ten: against least squares, which does not form them
    model, x, surface = _model(name, False)
    for y in points:
        model.update(y, *surface(y))
    b, y = model._rows / model._sd[:, None], model._values / model._sd
    ridge = np.eye(b.shape[1]) / model.amplitude_eV
    weights = np.linalg.lstsq(np.vstack([b, ridge]), np.append(y, 0.0 * ridge[0]), rcond=None)[0]
    assert np.abs(weights[1:] - model.weights).max() < 1e-10 * np.abs(weights).max()
    # another zero of energy, as large as those of all electrons, changes no force
    far = _model(name, False, COARSE)[0]
    for y in points:
        e, f = surface(y)
        far.update(y, e - 1.0e5, f)
    assert np.abs(far(x)[1] - said.forces).max() < 1e-8
    # a structure computed again takes the place of the first
    before = model(x)[0]
    model.update(points[0], *surface(points[0]))
    assert len(model.observations) == 9 and model(x)[0] == pytest.approx(before, abs=1e-8)


@every("name", ["gp", "fourier", "spline", "pairs"])
def test_distances_do_not_see_a_rigid_motion(name):
    model, x, surface = _model(name, True)
    if model.has_prior:                 # the harmonic prior of the test is no function of them
        model._prior = None
    for shift in np.random.default_rng(6).normal(size=(4, x.size)) * 0.1:
        model.add(x + shift, *surface(x + shift))
    model.fit()
    turn = rotation_about([0.3, -1.0, 0.5], 40.0)
    moved = (x.reshape(-1, 3) @ turn.T + [0.7, -0.2, 1.1]).ravel()
    features = [model.coordinates.features(y)[0] for y in (x, moved)]
    assert np.abs(features[0] - features[1]).max() < 1e-12
    (e, f), (e_moved, f_moved) = model(x), model(moved)
    size = 1.0 + np.abs(getattr(model, "weights", np.ones(1))).sum()
    assert abs(e - e_moved) < 1e-12 * size
    assert np.abs(f.reshape(-1, 3) @ turn.T - f_moved.reshape(-1, 3)).max() < 1e-11 * size


def test_the_likelihood_tells_length_amplitude_and_misfit():
    """Enough functions: no misfit.  Too few for the data: the misfit says so."""
    points = SADDLE + np.random.default_rng(3).normal(size=(30, 3)) * [0.3, 0.3, 0.0]
    misfit = {}
    for count in (40, 600):
        model = RandomFourierRegression(settings=FourierSettings(count=count))
        for y in points:
            model.add(y, *muller_brown(y))
        model.fit()
        misfit[count] = model.misfit
    assert misfit[40] > 10.0 * misfit[600]
    assert np.abs(model(SADDLE)[1]).max() < 0.05


def _search(model, surface, a, b, **more):
    oracle = CountedObjective(surface)
    found = surrogate_saddle_search(
        oracle, a, b, SurrogateSearchSettings(max_evaluations=60, **more),
        band=NEBSettings(n_images=7), model=model)
    return oracle, found


@every("name", ["fourier", "spline", "layer"])
def test_each_model_leads_to_the_saddle_the_oracle_confirms(name):
    a, b = MINIMUM_A, np.array([-0.05001, 0.46669, 0.0])
    if name == "fourier":
        model = RandomFourierRegression()
    elif name == "spline":
        model = SplineRegression(SplineBasis(CartesianCoordinates(), np.linspace(a, b, 5)))
    else:
        def low(x):
            e, f = muller_brown(x + [0.08, -0.05, 0.0])
            return 0.9 * e, 0.9 * f
        rng = np.random.default_rng(0)
        model = LastLayerCorrection(low, ActivationFeatures(
            CartesianCoordinates(), 2.0 * rng.normal(size=(200, 3)), 2.0 * rng.normal(size=200)))
    oracle, found = _search(model, muller_brown, a, b)
    assert found.converged and found.verified
    assert (found.curvatures_eV_A2 < 0.0).sum() == 1
    assert np.abs(found.saddle.x - SADDLE).max() < 0.02
    assert np.linalg.norm(muller_brown(found.saddle.x)[1]) < 0.01
    assert oracle.calls == found.search_calls + found.verification_calls


def test_what_a_model_cannot_be():
    known = RandomFourierRegression()
    known.update(MINIMUM_A, *muller_brown(MINIMUM_A))
    with pytest.raises(ValueError, match="empty"):
        _search(known, muller_brown, MINIMUM_A, SADDLE)
    with pytest.raises(ValueError, match="to correct"):
        LastLayerCorrection(None, CartesianCoordinates())
    with pytest.raises(ValueError, match="activation"):
        ActivationFeatures(CartesianCoordinates(), np.eye(3), np.zeros(3), "relu")
    basis = SplineBasis(CartesianCoordinates(), np.array([[0.7, 1.5, 0.0], [1.5, 0.7, 0.0]]))
    model = SplineRegression(basis)
    y = np.array([1.0, 1.0, 0.0])
    model.update(y, *leps_line(y))
    far = np.array([9.0, 9.0, 0.0])
    assert not basis.covers(far) and model.uncertainty(far).force_eV_A >= model.amplitude_eV
    # computed there, the knots go there: nothing is left over as misfit
    for x in ([2.2, 0.8, 0.0], [1.6, 0.9, 0.1], [2.4, 0.9, 0.0]):
        model.update(np.array(x), *leps_line(x))
    assert model.coordinates.covers(np.array([2.4, 0.9, 0.0])) and not basis.covers([2.4, 0.9, 0.0])
    assert np.abs(model([2.2, 0.8, 0.0])[1] - leps_line([2.2, 0.8, 0.0])[1]).max() < 0.05
