"""Rotations: proper, and the antiparallel and mirror cases right."""

import numpy as np
import pytest
from every_case import every

from srxnkit.numerics import (
    kabsch_rotation,
    rotation_about,
    rotation_onto,
)

RNG = np.random.default_rng(7)


def _proper(r):
    return np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)


@every("a, b", [((1, 0, 0), (0, 1, 0)), ((0, 0, 1), (1, 1, 1)),
                ((1, 2, 3), (1, 2, 3)), ((0, 0, 1), (0, 0, -1)),
                ((1, 0, 0), (-1, 0, 0))])
def test_rotation_onto_is_proper_and_lands_on_the_target(a, b):
    r = rotation_onto(a, b)
    assert _proper(r)
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.allclose(r @ a / np.linalg.norm(a), b / np.linalg.norm(b))


@every("tilt", [0.0, 1e-13, 1e-11, 1e-9, 3e-9, 1e-7, 1e-4])
def test_nearly_opposite_directions_are_no_division_by_zero(tilt):
    for a in ((tilt, 0, -1), (tilt, -tilt, -1), (0.3 + tilt, 0.4, -1)):
        r = rotation_onto(a, (0, 0, 1) if a[1] != 0.4 else (-0.3, -0.4, 1))
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-7)
        target = np.array((0, 0, 1) if a[1] != 0.4 else (-0.3, -0.4, 1))
        assert np.allclose(r @ a / np.linalg.norm(a), target / np.linalg.norm(target), atol=2e-8)


def test_opposite_directions_turn_a_molecule_without_mirroring_it():
    """``-points`` would be the inversion, which turns an unsymmetric
    molecule into its mirror image."""
    points = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0],
                       [0.0, 2.0, 0.0]])
    turned = points @ rotation_onto((0, 0, 1), (0, 0, -1)).T

    def handedness(x):
        return np.linalg.det(np.array([x[1] - x[0], x[2] - x[0], x[3] - x[0]]))

    assert handedness(turned) == pytest.approx(handedness(points))
    assert not np.allclose(turned, -points)


def test_kabsch_recovers_a_rotation_and_never_returns_a_reflection():
    true = rotation_about(RNG.normal(size=3), 1.1)
    source = RNG.normal(size=(6, 3))
    r, singular = kabsch_rotation(source, source @ true.T)
    assert np.allclose(r, true) and np.all(singular > 1e-6)
    mirrored = source * [1.0, 1.0, -1.0]
    r, _ = kabsch_rotation(source, mirrored)
    assert _proper(r)
