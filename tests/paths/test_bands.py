"""Bands, and the searches started from their climbing image, on the
Muller-Brown surface (``muller_brown``), whose saddle and minima are known."""

from __future__ import annotations

import numpy as np
import pytest
from muller_brown import MINIMUM_A, SADDLE, SADDLE_ENERGY, muller_brown

from srxnkit.paths import (
    NEBSettings,
    energy_profile,
    nudged_elastic_band,
    spline_maximum,
)
from srxnkit.paths.neb import path_length
from srxnkit.saddles import (
    DimerSettings,
    dimer_search,
    eigenvector_following,
    minimize,
)


@pytest.fixture(scope="module")
def band():
    first = minimize(muller_brown, MINIMUM_A, fmax=1e-5).x
    second = minimize(muller_brown, [0.62, 0.03, 0.0], fmax=1e-5).x
    return nudged_elastic_band(muller_brown, first, second,
                               NEBSettings(n_images=9, fmax=1e-3))


def test_the_climbing_image_lands_on_the_saddle(band):
    assert band.converged
    top = band.images[band.climbing_index]
    assert np.allclose(top, SADDLE, atol=2e-3)
    assert band.energies_eV.max() == pytest.approx(SADDLE_ENERGY, abs=1e-5)
    profile = energy_profile(band)
    # with a converged climbing image the spline cannot add a higher maximum
    assert profile["spline_max_eV"] == pytest.approx(SADDLE_ENERGY, abs=1e-4)


def test_the_band_without_a_climbing_image_only_brackets_the_saddle(band):
    first, last = band.images[0], band.images[-1]
    plain = nudged_elastic_band(muller_brown, first, last,
                                NEBSettings(n_images=5, climb=False, fmax=1e-3))
    assert plain.climbing_index is None
    assert plain.energies_eV.max() < SADDLE_ENERGY


def narrow_saddle_in_a_curved_valley(x):
    """A barrier of 1 and width 0.1 across the valley y = 2 x^2: two images
    between the minima at x = +-1 sit on its flanks, where the band's
    direction runs into the valley's wall."""
    X, Y, Z = x
    bump = np.exp(-(X / 0.1) ** 2)
    off = Y - 2.0 * X * X
    energy = 0.2 * (X * X - 1.0) ** 2 + bump + 5.0 * off * off + 0.5 * Z * Z
    gx = 0.8 * X * (X * X - 1.0) - 200.0 * X * bump - 40.0 * off * X
    return energy, -np.array([gx, 10.0 * off, Z])


def test_a_climbing_image_pulled_up_a_wall_is_stopped_and_the_band_put_back():
    first = minimize(narrow_saddle_in_a_curved_valley, [-1.0, 2.0, 0.0], fmax=1e-6).x
    last = minimize(narrow_saddle_in_a_curved_valley, [1.0, 2.0, 0.0], fmax=1e-6).x
    unbounded = nudged_elastic_band(
        narrow_saddle_in_a_curved_valley, first, last,
        NEBSettings(n_images=2, fmax=1e-3, max_steps=600, climb_stretch_limit=1e12))
    # without the limit the climbing image runs up the wall without end
    assert not unbounded.converged and unbounded.energies_eV.max() > 1e3
    band = nudged_elastic_band(narrow_saddle_in_a_curved_valley, first, last,
                               NEBSettings(n_images=2, fmax=1e-3, max_steps=600))
    assert band.converged and band.climbing_index is None
    assert band.climb_stopped is not None and "climbing" in band.climb_stopped
    # relaxed from where the climb began, as a plain band below the barrier
    assert path_length(band.images) < 2.0 * np.linalg.norm(last - first)
    assert band.energies_eV.max() < 1.0


def test_a_climbing_image_that_stays_on_the_band_is_not_stopped(band):
    assert band.climb_stopped is None


def test_the_stretch_limit_must_be_above_one():
    with pytest.raises(ValueError):
        NEBSettings(climb_stretch_limit=1.0)


def test_dimer_from_the_climbing_image_converges(band):
    start = band.images[band.climbing_index] + np.array([0.05, 0.05, 0.1])
    result = dimer_search(muller_brown, start, band.tangents[band.climbing_index],
                          DimerSettings(fmax=1e-5))
    assert result.converged and result.curvature_eV_A2 < 0.0
    assert np.allclose(result.x, SADDLE, atol=1e-4)


def test_eigenvector_following_converges_in_a_few_steps(band):
    k = band.climbing_index + 1
    result = eigenvector_following(muller_brown, band.images[k],
                                   mode_hint=band.tangents[k], fmax=1e-6)
    assert result.converged and result.steps < 15
    assert np.allclose(result.x, SADDLE, atol=1e-4)
    assert result.history[-1]["negative"] == 1


def test_eigenvector_following_stops_when_it_climbs_out_of_the_model(band):
    """From the image two below the top every curvature is positive, and the
    followed mode leads up the outer wall: the search must stop, not run away."""
    k = band.climbing_index - 2
    result = eigenvector_following(muller_brown, band.images[k],
                                   mode_hint=band.tangents[k], fmax=1e-6)
    assert not result.converged
    assert result.reason.startswith("energy rose")
    assert np.isfinite(result.energy_eV)


def test_the_spline_maximum_of_a_coarse_band_is_nearer_the_saddle_than_its_top_image(band):
    """Five images bracket the saddle without one on it; the spline's maximum,
    built from the energies and the slopes along the band, is closer to it in
    place and in energy, and eigenvector following from there converges."""
    plain = nudged_elastic_band(muller_brown, band.images[0], band.images[-1],
                                NEBSettings(n_images=5, climb=False, fmax=1e-3))
    k = plain.peak_index
    top = spline_maximum(plain, k)
    assert np.linalg.norm(top["x"] - SADDLE) < np.linalg.norm(plain.images[k] - SADDLE)
    assert abs(top["energy_eV"] - SADDLE_ENERGY) < abs(plain.energies_eV[k] - SADDLE_ENERGY)
    assert np.linalg.norm(top["tangent"]) == pytest.approx(1.0)
    result = eigenvector_following(muller_brown, top["x"], mode_hint=top["tangent"],
                                   fmax=1e-6)
    assert result.converged and np.allclose(result.x, SADDLE, atol=1e-4)
    with pytest.raises(ValueError):
        spline_maximum(plain, 0)


def test_a_band_step_costs_one_force_call_per_movable_image(band):
    first, last = band.images[0], band.images[-1]
    settings = NEBSettings(n_images=5, fmax=0.0, max_steps=6)
    plain = nudged_elastic_band(muller_brown, first, last, settings)
    assert plain.force_calls == 5 * (6 + 1) + 2          # the ends once
    known = nudged_elastic_band(muller_brown, first, last, settings, ends=(
        (band.energies_eV[0], band.forces[0]), (band.energies_eV[-1], band.forces[-1])))
    assert known.force_calls == 5 * (6 + 1)
    assert np.array_equal(known.energies_eV, plain.energies_eV)
