"""The judgments a saddle or a minimum is held to."""

from __future__ import annotations

from srxnkit.validation import transition_checks as g
from srxnkit.validation.verdicts import Severity


def test_order_counts_only_imaginary_modes_above_the_floor():
    ok = g.stationary_order([45.0, 0.4], expected=1, floor_meV=1.0)
    assert ok.severity is Severity.PASS and ok.value == 1.0
    assert "below the floor" in ok.detail
    minimum = g.stationary_order([], expected=1)
    assert minimum.severity is Severity.FAIL and "slid back" in minimum.interpretation
    second = g.stationary_order([30.0, 12.0], expected=1)
    assert second.severity is Severity.FAIL and "order 2" in second.interpretation
    saddle = g.stationary_order([12.0], expected=0)
    assert saddle.severity is Severity.FAIL and "undefined" in saddle.interpretation


def test_connection_is_judged_side_by_side():
    assert g.connects_endpoints({"plus": "final", "minus": "initial"}).severity \
        is Severity.PASS
    one = g.connects_endpoints({"plus": "final", "minus": None})
    assert one.severity is Severity.WARN and "intermediate" in one.interpretation
    neither = g.connects_endpoints({"plus": None, "minus": None})
    assert "different event" in neither.interpretation
    same = g.connects_endpoints({"plus": "initial", "minus": "initial"})
    assert same.severity is Severity.WARN
    assert g.connects_endpoints(None).severity is Severity.INFO


def test_band_shape_checks():
    assert g.band_has_interior_maximum([0.0, 0.3, 0.1]).severity is Severity.PASS
    assert g.band_has_interior_maximum([0.0, 0.1, 0.3]).severity is Severity.FAIL
    assert g.band_intermediate_minima([0, 0.3, 0.1, 0.4, 0]).severity is Severity.WARN
    assert g.band_intermediate_minima([0, 0.3, 0.2995, 0.1, 0]).severity \
        is Severity.PASS


def test_unconverged_search_fails_and_says_why():
    v = g.search_converged("dimer", False, 0.2, 0.01, 300, "step limit")
    assert v.severity is Severity.FAIL and "step limit" in v.detail
    assert g.refinement_stayed_on_band(0.05, 0.001).severity is Severity.PASS
    assert g.refinement_stayed_on_band(1.2, -0.1).severity is Severity.WARN


def test_a_mode_without_curvature_beyond_the_rigid_ones_is_a_ridge():
    assert g.no_flat_direction([-45.0, 2e-3, 1.9, 80.0], 1).severity is Severity.PASS
    ridge = g.no_flat_direction([-45.0, -1e-4, 2e-3, 80.0], 1)
    assert ridge.severity is Severity.FAIL and ridge.value == 1.0
    assert "ridge" in ridge.interpretation
