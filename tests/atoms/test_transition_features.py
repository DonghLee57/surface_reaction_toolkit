"""Descriptors of a transition, and a saddle put together from two numbers."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from srxnkit.atoms.transition_features import (
    DESCRIPTORS,
    guessed_saddle,
    saddle_place,
    transition_descriptors,
)


def pair():
    slab = fcc111("Cu", (3, 3, 2), vacuum=8.0)
    top = slab.positions[-1]
    return [slab + Atoms("O", [top + d]) for d in ([-1.28, 0.74, 1.2], [0.0, 1.47, 1.2])]


def test_descriptors_do_not_change_with_the_frame_or_the_numbering():
    a, b = pair()
    x = transition_descriptors(a, b)
    assert len(x) == len(DESCRIPTORS) and np.isfinite(x).all() and x[0] == 1
    order = np.random.default_rng(0).permutation(len(a))
    turned = [s[order] for s in (a, b)]
    for s in turned:
        s.rotate(37.0, "z", rotate_cell=True)
        s.positions += [1.0, 2.0, 0.0]
    assert transition_descriptors(*turned) == pytest.approx(x, abs=1e-6)
    with pytest.raises(ValueError, match="one order"):
        transition_descriptors(a, b[::-1])


def test_a_saddle_comes_back_from_its_place():
    a, b = pair()
    saddle = guessed_saddle(a, b, 0.4, 0.15)
    assert saddle_place(a, saddle, b) == pytest.approx((0.4, 0.15))
    assert saddle.positions[:-1] == pytest.approx(a.positions[:-1])
