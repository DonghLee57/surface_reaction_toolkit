"""The shortest periodic image, and every distance that goes through it.

In the 60-degree cell of a hexagonal surface, rounding fractional coordinates
is not the shortest image: 0.4 a1 + 0.4 a2 (0.69 a) rounds to itself while
-0.6 a1 + 0.4 a2 is 0.53 a.  This
checks exactly that displacement.
"""

import numpy as np
import pytest

from srxnkit.numerics import minimum_image

A = 2.0
PLANE = np.array([[A, 0.0], [A / 2, A * np.sqrt(3) / 2]])
CELL = np.array([[A, 0.0, 0.0], [A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]])
D = 0.4 * CELL[0] + 0.4 * CELL[1]                # rounds to itself
SHORT = np.sqrt(0.28) * A                        # |-0.6 a1 + 0.4 a2|


def test_in_plane_and_three_dimensional_agree():
    got2 = minimum_image(D[:2], PLANE, (True, True))
    got3 = minimum_image(D, CELL, (True, True, False))
    assert np.allclose(got2, got3[:2])
    assert np.linalg.norm(got3) == pytest.approx(SHORT)
    rounded = D @ np.linalg.inv(CELL)
    rounded -= np.round(rounded)
    assert np.linalg.norm(rounded @ CELL) > SHORT + 0.2     # what rounding gave


def test_no_periodic_axis_is_the_displacement_itself():
    assert np.allclose(minimum_image(D, CELL, (False, False, False)), D)


def test_the_shortest_image_in_an_orthogonal_cell_is_the_shortest_of_all():
    """In any orientation, and along the periodic axes only."""
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    cell = np.diag([3.0, 5.0, 8.0]) @ turn
    d = np.random.default_rng(1).uniform(-9, 9, (50, 3))
    steps = np.array([(i, j, 0) for i in range(-9, 10) for j in range(-9, 10)]) @ cell
    least = np.linalg.norm(d[:, None] + steps, axis=-1).min(axis=1)
    got = minimum_image(d, cell, [True, True, False])
    assert np.allclose(np.linalg.norm(got, axis=1), least)
