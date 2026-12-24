"""Push directions chosen as a sequential design, on toy problems where the
outcome of each push is known."""

from __future__ import annotations

import numpy as np
import pytest

from srxnkit.saddles import (
    PushDesign,
    soft_directions,
    stiffness_quotient,
)
from srxnkit.saddles.curvature import finite_difference_hessian

# Six saddles around a circle in the plane: pushing at angle a ends on the
# saddle whose 60-degree sector holds a. One sector is low (0.2 eV), the rest
# 1.0 eV; a push with a large out-of-plane part fails.
LOW_SECTOR = 4


def _outcome(direction):
    x, y, z = direction
    if abs(z) > 0.8:
        return None
    sector = int((np.degrees(np.arctan2(y, x)) % 360.0) // 60.0)
    center = np.radians(60.0 * sector + 30.0)
    mode = np.array([np.cos(center), np.sin(center), 0.0])
    return sector, (0.2 if sector == LOW_SECTOR else 1.0), mode


def _run(design, trials):
    found = []
    for _ in range(trials):
        direction, how = design.propose()
        got = _outcome(direction)
        if got is None:
            design.record(direction, converged=False, chosen_by=how)
            found.append(None)
        else:
            sector, energy, mode = got
            design.record(direction, converged=True, energy_eV=energy, mode=mode,
                          saddle=sector, chosen_by=how)
            found.append(sector)
    return found


def test_the_prior_comes_first_and_explained_directions_are_skipped():
    prior = [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
             np.array([0.99, 0.1, 0.0])]          # the third is the first again
    design = PushDesign(3, prior=prior, seed=0)
    first, how = design.propose()
    assert how == "soft mode" and np.allclose(first, prior[0])
    design.record(first, converged=True, energy_eV=1.0, mode=[1.0, 0.0, 0.0], saddle=0)
    second, how = design.propose()
    assert how == "soft mode" and np.allclose(second, prior[1])
    design.record(second, converged=True, energy_eV=1.0, mode=[-1.0, 0.0, 0.0], saddle=3)
    third, how = design.propose()
    assert how != "soft mode"                    # the near-duplicate was skipped
    assert max(abs(third @ first), abs(third @ second)) < design.explained_cosine


def test_the_design_finds_more_saddles_and_the_low_one_sooner_than_random_pushes():
    """Over 20 seeds and 6 pushes each, with no soft-mode prior: the design
    finds more of the six saddles (4.2 against 3.5) and reaches the low
    sector sooner on average."""
    def random_run(seed):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(6):
            d = rng.normal(size=3)
            got = _outcome(d / np.linalg.norm(d))
            out.append(None if got is None else got[0])
        return out

    def score(runs):
        distinct = np.mean([len({s for s in r if s is not None}) for r in runs])
        first = [next((k + 1 for k, s in enumerate(r) if s == LOW_SECTOR), 7) for r in runs]
        return distinct, np.mean(first)

    designed = [_run(PushDesign(3, seed=seed), 6) for seed in range(20)]
    random = [random_run(seed) for seed in range(20)]
    (d_distinct, d_first), (r_distinct, r_first) = score(designed), score(random)
    assert d_distinct > r_distinct + 0.4
    assert d_first < r_first


def test_only_the_named_coordinates_are_pushed():
    design = PushDesign(9, coordinates=[3, 4, 5], seed=1)
    for _ in range(4):
        d, how = design.propose()
        assert np.allclose(np.delete(d, [3, 4, 5]), 0.0)
        design.record(d, converged=False, chosen_by=how)
    assert design.lowest_eV is None


def test_the_soft_directions_of_a_quadratic_well_are_its_soft_axes():
    stiffness = np.array([5.0, 1.0, 3.0, 9.0])

    def objective(x):
        return 0.5 * float(stiffness @ (x * x)), -stiffness * x

    directions, calls = soft_directions(objective, np.zeros(4), [0, 1, 2], count=2)
    assert calls == 6 and len(directions) == 4
    assert np.allclose(np.abs(directions[0]), [0, 1, 0, 0])
    assert np.allclose(directions[1], -directions[0])
    assert np.allclose(np.abs(directions[2]), [0, 0, 1, 0])
    with pytest.raises(ValueError):
        PushDesign(3).record(np.zeros(3), converged=False)


def test_the_stiffness_quotient_is_the_push_curvature_over_the_softest():
    stiffness = np.array([5.0, 1.0, 3.0, 9.0])

    def objective(x):
        return 0.5 * float(stiffness @ (x * x)), -stiffness * x

    block, calls = finite_difference_hessian(objective, np.zeros(4), coordinates=[0, 1, 2])
    assert calls == 6 and np.allclose(block, np.diag([5.0, 1.0, 3.0]))
    assert stiffness_quotient(block, [0, 1, 2], [0, 1, 0, 0]) == pytest.approx(1.0)
    assert stiffness_quotient(block, [0, 1, 2], [1, 0, 0, 7]) == pytest.approx(5.0)
    assert stiffness_quotient(block, [0, 1, 2], [1, 1, 0, 0]) == pytest.approx(3.0)
