"""Freezing and growing strings on the Muller-Brown surface, whose saddle is known.

The surface and its numbers are those of ``test_algorithms.py``: the saddle
between the deepest minimum and the intermediate one lies at (-0.822, 0.624),
and a third, harmonic coordinate is a stiff direction the string must not
mistake for the reaction.  A string is a start, not a saddle, so what is
checked is that it lies in the valley and that the band grown from it lands on
the saddle.

Measured on this surface (``n_images=9``, band ``fmax=1e-3``), force calls to
the converged climbing image, string included: deepest minimum to the
intermediate, linear 2324, freezing 2050, growing 1519; deepest minimum to the
far minimum, linear 1460, freezing 1040, growing 1616.  A string is not always
cheaper; the numbers are recorded, not asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from srxnkit.paths import (
    NEBSettings,
    StringSettings,
    nudged_elastic_band,
    string_path,
)
from srxnkit.saddles import minimize
from srxnkit.saddles.objective import CountedObjective

A = np.array([-200.0, -100.0, -170.0, 15.0])
a = np.array([-1.0, -1.0, -6.5, 0.7])
b = np.array([0.0, 0.0, 11.0, 0.6])
c = np.array([-10.0, -10.0, -6.5, 0.7])
X0 = np.array([1.0, 0.0, -0.5, -1.0])
Y0 = np.array([0.0, 0.5, 1.5, 1.0])
SCALE = 0.01

SADDLE = np.array([-0.82200, 0.62431, 0.0])
SADDLE_ENERGY = -40.66484 * SCALE


def muller_brown(x):
    X, Y, Z = x
    terms = A * np.exp(a * (X - X0) ** 2 + b * (X - X0) * (Y - Y0) + c * (Y - Y0) ** 2)
    gx = SCALE * np.sum(terms * (2 * a * (X - X0) + b * (Y - Y0)))
    gy = SCALE * np.sum(terms * (b * (X - X0) + 2 * c * (Y - Y0)))
    return SCALE * terms.sum() + 0.5 * Z * Z, -np.array([gx, gy, Z])


@pytest.fixture(scope="module")
def ends():
    deepest = minimize(muller_brown, [-0.558, 1.442, 0.0], fmax=1e-5).x
    intermediate = minimize(muller_brown, [-0.050, 0.467, 0.0], fmax=1e-5).x
    return deepest, intermediate


@pytest.fixture(scope="module")
def converged_band(ends):
    return nudged_elastic_band(muller_brown, *ends, NEBSettings(n_images=9, fmax=1e-3))


@pytest.mark.parametrize("method", ["freezing", "growing"])
def test_the_string_lies_in_the_valley(method, ends, converged_band):
    s = string_path(muller_brown, *ends,
                    StringSettings(method=method, n_images=9, fmax=0.01, node_fmax=0.01))
    assert len(s.images) == 11
    np.testing.assert_allclose(s.images[0], ends[0])
    np.testing.assert_allclose(s.images[-1], ends[1])
    band = np.asarray(converged_band.images)
    for node in s.images[1:-1]:
        assert np.min(np.linalg.norm(band - node, axis=1)) < 0.25
        assert abs(node[2]) < 1e-3                     # the stiff coordinate untouched
    # a start, not a saddle: no climbing image, no springs
    assert s.climbing_index is None and s.spring_eV_A2 == 0.0


@pytest.mark.parametrize("method", ["freezing", "growing"])
def test_the_band_grown_from_a_string_lands_on_the_saddle(method, ends):
    s = string_path(muller_brown, *ends,
                    StringSettings(method=method, n_images=9, fmax=0.01, node_fmax=0.01))
    band = nudged_elastic_band(muller_brown, *ends, NEBSettings(n_images=9, fmax=1e-3),
                               images=s.images)
    assert band.converged
    np.testing.assert_allclose(band.images[band.climbing_index], SADDLE, atol=2e-3)
    assert band.energies_eV.max() == pytest.approx(SADDLE_ENERGY, abs=1e-5)


def test_the_growing_string_converges_and_is_evenly_spaced(ends):
    s = string_path(muller_brown, *ends, StringSettings(n_images=9, fmax=0.01))
    assert s.converged
    assert s.history[-1]["phase"] == "refine" and s.history[-1]["fmax"] <= 0.01
    gaps = np.diff(s.reaction_coordinate())
    # re-spaced to equal arc length before the last relaxation
    assert gaps.max() / gaps.min() < 1.5


def test_the_freezing_string_never_returns_to_a_node(ends):
    s = string_path(muller_brown, *ends,
                    StringSettings(method="freezing", n_images=9))
    assert s.steps == 0
    assert {h["phase"] for h in s.history} == {"grow"}
    assert len(s.history) == 9                        # one relaxation per node


def test_force_calls_are_counted(ends):
    counted = CountedObjective(muller_brown)
    s = string_path(counted, *ends, StringSettings(n_images=5))
    assert s.force_calls == counted.calls > 0


def test_an_odd_and_an_even_number_of_nodes_both_close_the_gap(ends):
    for n in (1, 2, 5, 6):
        s = string_path(muller_brown, *ends, StringSettings(method="freezing", n_images=n))
        assert len(s.images) == n + 2


def test_impossible_strings_are_refused(ends):
    with pytest.raises(ValueError, match="coincide"):
        string_path(muller_brown, ends[0], ends[0])
    with pytest.raises(ValueError, match="method"):
        StringSettings(method="nudged")
    with pytest.raises(ValueError, match="interior node"):
        StringSettings(n_images=0)
    with pytest.raises(ValueError, match="different numbers"):
        string_path(muller_brown, ends[0], np.zeros(6))
