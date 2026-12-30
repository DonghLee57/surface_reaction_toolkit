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
    assert one.severity is Severity.FAIL and "intermediate" in one.interpretation
    neither = g.connects_endpoints({"plus": None, "minus": None})
    assert neither.severity is Severity.FAIL and "different event" in neither.interpretation
    same = g.connects_endpoints({"plus": "initial", "minus": "initial"})
    assert same.severity is Severity.FAIL and "to itself" in same.interpretation
    assert g.connects_endpoints(None).severity is Severity.INFO
    # with one end given there is one to reach
    given = dict(endpoints=("initial",))
    assert g.connects_endpoints({"plus": None, "minus": "initial"}, **given).ok
    assert not g.connects_endpoints({"plus": None, "minus": None}, **given).ok


def test_a_missed_end_is_worded_by_what_was_reached_and_fails_all_the_same():
    def said(step, plus, minus, reached=None):
        verdict = g.connects_endpoints({"plus": reached, "minus": None}, step=step,
                                       relations=dict(plus=plus, minus=minus))
        assert verdict.severity is Severity.FAIL
        return verdict.interpretation

    half = said("yes", ("same_sites", "initial"), ("symmetric", "final"))
    assert "moved by a symmetry" in half and "different event" not in half
    between = said("yes", ("same_bonds", "initial"), ("same_sites", "final"))
    assert "+mode ends in bound" in between and "a minimum lies between" in between
    assert "different event" not in between
    both = said("no", ("same", "final"), ("symmetric", "final"), "final")
    assert "Both sides are the final state" in both and "intermediate" not in both
    assert "different event" in said("no", ("same_bonds", "initial"), ("different", None))


def test_ends_that_one_operation_has_moved_are_reached_and_said_to_be_images():
    def judged(step, plus, minus, reached=None):
        return g.connects_endpoints({"plus": reached, "minus": None}, step=step,
                                    relations=dict(plus=plus, minus=minus))

    one = judged("yes", ("same", "initial"), ("symmetric", "final"), "initial")
    both = judged("yes", ("symmetric", "initial"), ("symmetric", "final"))
    for verdict, images in ((one, "the final state"), (both, "the final and the initial state")):
        assert verdict.severity is Severity.PASS and verdict.value == 2.0
        assert images in verdict.interpretation and "do not join" in verdict.interpretation
    assert "-mode reached an image of final" in one.detail
    assert "+mode reached initial" in one.detail
    # no operation makes a step of one end twice, of another site or of an unsure answer
    for step, plus, minus in (("yes", "symmetric final", "symmetric final"),
                              ("yes", "symmetric initial", "same_sites final"),
                              ("yes", "symmetric initial", "same_bonds final"),
                              ("undecided", "symmetric initial", "symmetric final"),
                              ("no", "symmetric initial", "symmetric final"),
                              ("yes", "same_sites initial", "same_sites final")):
        assert not judged(step, tuple(plus.split()), tuple(minus.split())).ok


def test_a_saddle_below_an_end_does_not_join_it():
    assert g.saddle_above_ends(dict(initial=0.4, final=0.0)).severity is Severity.PASS
    below = g.saddle_above_ends(dict(initial=-0.061, final=0.004))
    assert below.severity is Severity.FAIL and "initial minimum" in below.interpretation


def test_a_mode_without_curvature_beyond_the_rigid_ones_is_a_ridge():
    assert g.no_flat_direction([-45.0, 2e-3, 1.9, 80.0], 1).severity is Severity.PASS
    ridge = g.no_flat_direction([-45.0, -1e-4, 2e-3, 80.0], 1)
    assert ridge.severity is Severity.FAIL and ridge.value == 1.0
    assert "ridge" in ridge.interpretation
