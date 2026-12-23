"""The nearest site and the clash test through the shortest periodic image.

In the 60-degree cell of a hexagonal surface, rounding fractional coordinates
is not the shortest image: 0.4 a1 + 0.4 a2 (0.69 a) rounds to itself while
-0.6 a1 + 0.4 a2 is 0.53 a (the image itself is
:func:`srxnkit.numerics.minimum_image`, tested there).
"""

import numpy as np
import pytest

A = 2.0


CELL = np.array([[A, 0.0, 0.0], [A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]])


D = 0.4 * CELL[0] + 0.4 * CELL[1]                # rounds to itself


SHORT = np.sqrt(0.28) * A                        # |-0.6 a1 + 0.4 a2|


def test_the_nearest_site_and_the_clash_test():
    pytest.importorskip("ase")
    from ase import Atoms

    from srxnkit.surfaces.placement import _clash, nearest_site

    class Site:
        def __init__(self, xy):
            self.position = np.array([*xy, 10.0])

    # the point is 1.06 A from the site at the origin through the short image
    # (1.39 A through the rounded one); another site is 1.2 A away
    point = np.array([*D[:2], 10.0])
    near = Site([0.0, 0.0])
    other = Site(point[:2] + [0.0, 1.2])
    best, dist = nearest_site([other, near], point, CELL)
    assert best is near and dist == pytest.approx(SHORT)

    slab = Atoms("Pt", positions=[[0, 0, 10.0]], cell=CELL, pbc=[True, True, False])
    # H at the point, 1.06 A from the Pt image: within 1.0 x (1.36 + 0.31) A
    assert _clash(slab, [point], ["H"], clearance=1.0)
