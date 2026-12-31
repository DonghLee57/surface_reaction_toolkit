"""Saddles found on a surrogate, against roots of the analytic gradient; the comparison
with bands over many starts is ``examples/studies/saddle_search_cost/bench_surrogate_ts.py``."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from model_surfaces import leps_line, leps_space, stationary_points, wolfe_quapp
from muller_brown import INTERMEDIATE, MINIMUM_A, SADDLE, muller_brown

from srxnkit.paths import NEBSettings
from srxnkit.paths.neb import interpolate
from srxnkit.saddles.objective import max_atom_norm
from srxnkit.surrogate import (
    InverseDistances,
    RegressionSettings,
    SurrogateSearchSettings,
    SurrogateSurface,
    surrogate_saddle_search,
)
from srxnkit.surrogate.band_relaxation import distances_to_known, relax_band
from srxnkit.surrogate.saddle_walk import walk_to_saddle

BAND = NEBSettings(n_images=7)


class Counted:
    """The number of calls, kept apart from what the search says it is."""

    def __init__(self, surface):
        self.surface, self.calls = surface, 0

    def __call__(self, x):
        self.calls += 1
        return self.surface(x)


def _checked(surface, out, most):
    """Converged with few calls, honestly counted, by the true force and Hessian."""
    assert out.converged and out.verified and not out.saddle.reason
    assert surface.calls == out.search_calls + out.verification_calls
    assert out.search_calls <= most
    assert max_atom_norm(surface.surface(out.saddle.x)[1]) <= 0.01
    assert (out.curvatures_eV_A2 < 0).sum() == 1
    assert out.saddle.curvature_eV_A2 == out.curvatures_eV_A2[0]


def _tilted(x):
    """Another surface with about the same valleys."""
    e, f = muller_brown(np.asarray(x) + [0.08, -0.04, 0.0])
    return e + 0.2 * x[0], f - [0.2, 0.0, 0.0]


@every("refine, more, prior", [
    ("rfo", {}, None), ("dimer", {}, None), ("none", {}, None), ("rfo", {}, _tilted),
    ("rfo", dict(kernel="matern52"), None)])
def test_the_saddle_of_muller_and_brown(refine, more, prior):
    """A band takes 450 calls to the same force; five times fewer is asked for."""
    surface = Counted(muller_brown)
    out = surrogate_saddle_search(
        surface, MINIMUM_A, INTERMEDIATE, SurrogateSearchSettings(refine=refine),
        band=BAND, regression=RegressionSettings(**more), prior=prior)
    _checked(surface, out, 25)
    assert np.abs(out.saddle.x - SADDLE).max() < 0.005
    assert (out.prior_calls > 0) == (prior is not None)


def test_the_saddles_of_wolfe_quapp_and_leps():
    a, b = np.array([-1.17406, 1.47709, 0]), np.array([-0.82191, -1.36673, 0])
    surface = Counted(wolfe_quapp)
    out = surrogate_saddle_search(surface, a, b, band=BAND)
    _checked(surface, out, 40)
    known = stationary_points(wolfe_quapp, [np.array([-1.0, -0.1, 0])])[0][0]
    assert np.abs(out.saddle.x - known).max() < 0.01

    # in space the energy costs nothing to turn: rigid motion is left out of the order
    top = stationary_points(leps_line, [np.array([1.15, 0.86, 0])])[0][0]
    ends = [np.array([-r, 0, 0, 0, 0, 0, s, 0, 0]) for r, s in ((0.742, 3.7), (3.7, 0.742))]
    path = interpolate(*ends, 7)
    surface = Counted(leps_space)
    out = surrogate_saddle_search(
        surface, *ends, band=BAND, images=path, rigid="all",
        coordinates=InverseDistances(np.array(path).reshape(-1, 3, 3)))
    _checked(surface, out, 50)
    p = out.saddle.x.reshape(3, 3)
    assert np.allclose([np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])], top[:2],
                       atol=0.01)


def test_a_start_through_a_wall_comes_back():
    """Three atoms at 0.12 A of each other, 65 eV up."""
    path = interpolate([0.742, 3.7, 0], [3.7, 0.742, 0], 7)
    for k, r in ((3, 0.25), (4, 0.12), (5, 0.3)):
        path[k] = np.array([r, r, 0.0])
    surface = Counted(leps_line)
    out = surrogate_saddle_search(surface, path[0], path[-1], band=BAND, images=path)
    _checked(surface, out, 60)
    assert out.capped > 0 and np.abs(out.saddle.x[:2] - [1.14938, 0.86247]).max() < 0.01


def test_no_success_is_claimed_without_the_evidence():
    # the evaluations run out
    out = surrogate_saddle_search(muller_brown, MINIMUM_A, INTERMEDIATE,
                                  SurrogateSearchSettings(max_evaluations=5), band=BAND)
    assert not out.converged and out.saddle.reason == "evaluation limit"
    # wherever they do, the point of order two on the straight way among them
    for most in range(3, 12):
        out = surrogate_saddle_search(_ridge, [-1.0, 0, 0], [1.0, 0, 0],
                                      SurrogateSearchSettings(max_evaluations=most), band=BAND)
        assert out.converged == out.verified == (not out.saddle.reason)
        assert not out.converged or np.abs(np.abs(out.saddle.x) - [0, 0.5, 0]).max() < 0.01
        assert len(out.surface._q) == len(out.surface.observations)
        assert out.search_calls <= most + 1
    # nobody looked at the curvature
    out = surrogate_saddle_search(muller_brown, MINIMUM_A, INTERMEDIATE,
                                  SurrogateSearchSettings(verify=False), band=BAND)
    assert out.converged and not out.verified and out.verification_calls == 0

    # a path that only falls: no top, and none is made up
    def slope(x):
        return -float(x[0]) + float(x[1:] @ x[1:]), np.array([1.0, *(-2.0 * x[1:])])
    out = surrogate_saddle_search(slope, np.zeros(3), np.array([1.5, 0, 0]),
                                  SurrogateSearchSettings(max_evaluations=25), band=BAND)
    assert not out.converged and out.saddle.reason


def _ridge(x):
    """Two wells joined over a point of order two, saddles of order one beside it."""
    X, Y, Z = x
    return ((X * X - 1) ** 2 + (Y * Y - 0.25) ** 2 + 0.5 * Z * Z,
            -np.array([4 * X * (X * X - 1), 4 * Y * (Y * Y - 0.25), Z]))


def test_a_saddle_of_order_two_is_left_by_its_extra_mode():
    """The straight path keeps to the mirror line, where the force ends at order two."""
    surface = Counted(_ridge)
    out = surrogate_saddle_search(surface, [-1.0, 0, 0], [1.0, 0, 0], band=BAND)
    _checked(surface, out, 60)
    assert out.verification_calls == 12           # the Hessian of order two came first
    assert np.abs(np.abs(out.saddle.x) - [0, 0.5, 0]).max() < 0.01


def test_a_flat_valley_is_no_saddle():
    """The force is below the limit all along it, and one curvature a little negative."""
    from srxnkit.surrogate.two_stage_search import _Order
    settings, eye = SurrogateSearchSettings(), np.eye(3)
    order = _Order(np.diag([-0.01, 2, 3.0]), np.array([-0.01, 2, 3.0]), eye, eye, [])
    assert "flat" in order.refused(1.0, np.array([0.008, 0, 0]), 0.0, settings)
    assert not order.refused(1.0, np.array([0.0005, 0.01, 0]), 0.0, settings)
    assert "ends" in order.refused(1.0, np.zeros(3), 2.0, settings)


def test_nothing_goes_farther_from_the_data_than_allowed():
    surface = SurrogateSurface()
    for x in (MINIMUM_A, INTERMEDIATE):
        surface.add(x, *muller_brown(x))
    surface.fit()
    known = np.array([o.x for o in surface.observations])
    path = interpolate(MINIMUM_A, INTERMEDIATE, 7)
    before = distances_to_known(np.array(path), known)
    band = relax_band(surface, path, BAND, reach_A=0.2, fmax=1e-4)
    after = distances_to_known(np.array(band.images), known)
    assert (after <= np.maximum(before, 0.2) + 1e-9).all()
    for method in ("rfo", "dimer"):
        walk = walk_to_saddle(surface, INTERMEDIATE + 0.05, None, method=method, reach_A=0.2,
                              max_force_std_eV_A=100.0)
        assert walk.steps and distances_to_known(walk.x, known)[0] <= 0.2 + 1e-9


def test_settings_that_make_no_sense_are_refused():
    for wrong in (dict(refine="newton"), dict(acquisition="none"), dict(fmax=0.0), dict(max_evaluations=2),
                  dict(reach_A=-1.0)):
        with pytest.raises(ValueError):
            SurrogateSearchSettings(**wrong)
    with pytest.raises(ValueError):
        RegressionSettings(kernel="linear")
    with pytest.raises(ValueError, match="cutoff"):
        InverseDistances(np.eye(3), cell=np.eye(3) * 5, pbc=(True,) * 3)
    with pytest.raises(ValueError, match="finite"):
        SurrogateSurface().add(np.zeros(3), np.nan, np.zeros(3))
