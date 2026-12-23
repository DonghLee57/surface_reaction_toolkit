"""Rotations: proper, and the antiparallel and mirror cases right."""

import numpy as np
import pytest

from srxnkit.numerics import (
    kabsch_align,
    kabsch_rotation,
    rotation_about,
    rotation_onto,
)

RNG = np.random.default_rng(7)


def _proper(r):
    return np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)


@pytest.mark.parametrize("a, b", [((1, 0, 0), (0, 1, 0)), ((0, 0, 1), (1, 1, 1)),
                                  ((1, 2, 3), (1, 2, 3)), ((0, 0, 1), (0, 0, -1)),
                                  ((1, 0, 0), (-1, 0, 0))])
def test_rotation_onto_is_proper_and_lands_on_the_target(a, b):
    r = rotation_onto(a, b)
    assert _proper(r)
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.allclose(r @ a / np.linalg.norm(a), b / np.linalg.norm(b))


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


def test_rotation_about():
    r = rotation_about((0, 0, 2), np.pi / 2)
    assert _proper(r) and np.allclose(r @ [1, 0, 0], [0, 1, 0])


def test_kabsch_recovers_a_rotation_and_never_returns_a_reflection():
    true = rotation_about(RNG.normal(size=3), 1.1)
    source = RNG.normal(size=(6, 3))
    r, singular = kabsch_rotation(source, source @ true.T)
    assert np.allclose(r, true) and np.all(singular > 1e-6)
    mirrored = source * [1.0, 1.0, -1.0]
    r, _ = kabsch_rotation(source, mirrored)
    assert _proper(r)


def test_kabsch_align_removes_rotation_and_translation():
    reference = RNG.normal(size=(5, 3))
    moved = reference @ rotation_about((1, 2, 0), 0.7).T + (3.0, -1.0, 2.0)
    assert np.allclose(kabsch_align(reference, moved), reference)
