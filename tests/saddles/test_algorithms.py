"""Saddle searches and mode following on surfaces whose answers are known.

The Muller-Brown surface (Theor. Chim. Acta 53, 75 (1979)) has two minima
joined through an intermediate one; the saddle between the deepest minimum and
the intermediate lies at (-0.822, 0.624).  It is embedded in three coordinates
with a harmonic third one, so every method also has a stiff direction it must
not mistake for the reaction, and scaled by 1/100 so its forces are of the
size a real structure has in eV/A.
"""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from muller_brown import (
    INTERMEDIATE,
    MINIMUM_A,
    SADDLE,
    muller_brown,
)

from srxnkit.saddles import (
    ARTnSettings,
    DimerSettings,
    FollowingSettings,
    artn_search,
    descend_from_saddle,
    dimer_search,
    eigenvector_following,
    leave_extra_negative_modes,
    relax_with_mode_following,
)
from srxnkit.saddles.curvature import (
    finite_difference_hessian,
    lanczos_lowest,
    rotate_dimer,
)
from srxnkit.saddles.following import lowest_modes
from srxnkit.saddles.objective import (
    CountedObjective,
    RigidProjector,
    as_counted,
    rigid_basis,
)
from srxnkit.saddles.optimize import minimize
from srxnkit.saddles.tracked_hessian import bofill_update


def double_well(x):
    """(x^2 - 1)^2 + y^2 + z^2: a saddle at the origin, minima at x = +-1."""
    X, Y, Z = x
    return (X * X - 1.0) ** 2 + Y * Y + Z * Z, -np.array([4 * X * (X * X - 1), 2 * Y, 2 * Z])


def _closing_saddle(x):
    """A double well in X whose barrier closes beyond Y = 6 (the curvature
    along X turns positive there), along a soft valley in Y: descending the
    valley, FIRE builds up speed and overshoots out of the saddle region."""
    X, Y, Z = x
    w = 1.0 - 1.5 * np.tanh(Y - 6.0)
    dw = -1.5 / np.cosh(Y - 6.0) ** 2
    energy = (X * X - w) ** 2 + 0.005 * (Y - 6.0) ** 2 + 0.5 * Z * Z
    return energy, -np.array([4 * X * (X * X - w), -2 * (X * X - w) * dw
                              + 0.01 * (Y - 6.0), Z])


def test_dimer_takes_back_a_step_that_overshoots_the_saddle_region():
    """The overshoot is taken back with a shorter step and the search
    converges; allowed no retreat, it stops where the curvature last held
    instead of reading the wall beyond as a basin and climbing it."""
    settings = dict(max_step=0.5, max_basin_steps=40, fmax=1e-4, max_steps=2000)
    start, mode = np.array([0.1, 0.0, 0.0]), [1.0, 0.0, 0.0]
    stopped = dimer_search(_closing_saddle, start, mode,
                           DimerSettings(max_retreats=0, **settings))
    assert not stopped.converged and "negative curvature lost" in stopped.reason
    assert stopped.curvature_eV_A2 < 0.0 and stopped.energy_eV < 0.1
    result = dimer_search(_closing_saddle, start, mode, DimerSettings(**settings))
    assert result.converged and result.curvature_eV_A2 < 0.0
    assert any("retreat" in h for h in result.history)
    assert abs(result.x[0]) < 0.05 and 6.0 < result.x[1] < 7.5


def test_rational_function_minimization_finds_the_minimum():
    result = eigenvector_following(muller_brown, [-0.5, 1.3, 0.2], order=0,
                                   fmax=1e-6)
    assert result.converged
    assert np.allclose(result.x, MINIMUM_A, atol=1e-4)


def test_artn_climbs_from_the_minimum_to_the_adjacent_saddle():
    result = artn_search(muller_brown, MINIMUM_A, [1.0, 0.0, 0.0],
                         ARTnSettings(fmax=1e-5, push_step_A=0.05))
    assert result.converged
    assert np.allclose(result.x, SADDLE, atol=1e-3)
    assert result.history[0]["phase"] == "activation"
    assert any(h["phase"] == "convergence" for h in result.history)


def test_artn_reports_a_push_that_never_leaves_the_basin():
    result = artn_search(muller_brown, MINIMUM_A, [0.0, 0.0, 1.0],
                         ARTnSettings(max_pushes=10))
    assert not result.converged
    assert result.reason.startswith("no inflection")


def stiffening_well(x):
    """(x^2 - 1)^2 + 10 y^2 + z^2 + z^4: a saddle at x = 0; along z the
    curvature only grows."""
    X, Y, Z = x
    return ((X * X - 1.0) ** 2 + 10 * Y * Y + Z * Z + Z ** 4,
            -np.array([4 * X * (X * X - 1), 20 * Y, 2 * Z + 4 * Z ** 3]))


def test_a_stiffening_push_is_recorded_or_stopped():
    start = np.array([1.0, 0.0, 0.0])
    off = artn_search(stiffening_well, start, [0.0, 0.0, 1.0], ARTnSettings(max_pushes=20))
    record = artn_search(stiffening_well, start, [0.0, 0.0, 1.0],
                         ARTnSettings(max_pushes=20, stiffening="record"))
    stop = artn_search(stiffening_well, start, [0.0, 0.0, 1.0],
                       ARTnSettings(max_pushes=20, stiffening="stop"))
    assert off.reason.startswith("no inflection") and record.reason.startswith("no inflection")
    assert record.force_calls == off.force_calls
    marked = [h for h in record.history if h.get("stiffening")]
    assert len(marked) == 1 and marked[0]["step"] == 4
    assert stop.reason.startswith("stiffening") and len(stop.history) == 4
    assert stop.force_calls == marked[0]["force_calls"] < off.force_calls / 4


def test_a_push_toward_the_saddle_never_counts_as_stiffening():
    start = np.array([1.0, 0.0, 0.0])
    result = artn_search(stiffening_well, start, [-1.0, 0.0, 0.0],
                         ARTnSettings(stiffening="stop"))
    assert result.converged and abs(result.x[0]) < 1e-2
    with pytest.raises(ValueError):
        ARTnSettings(stiffening="sometimes")


def test_a_stalled_convergence_is_recorded_or_stopped():
    """A force with a noise floor of 0.1 eV/A never converges: the search
    stalls at the saddle of the double well."""
    def noisy(seed):
        rng = np.random.default_rng(seed)

        def objective(x):
            energy, forces = double_well(x)
            kick = rng.normal(size=3)
            return energy, forces + 0.1 * kick / np.linalg.norm(kick)
        return objective

    start, push = np.array([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0]
    record = artn_search(noisy(0), start, push, ARTnSettings(max_steps=200, stalling="record"))
    stop = artn_search(noisy(0), start, push, ARTnSettings(max_steps=200, stalling="stop"))
    assert record.reason == "step limit"
    marked = [h for h in record.history if h.get("stalling")]
    assert len(marked) == 1 and marked[0]["phase"] == "convergence"
    assert stop.reason.startswith("stalled") and not stop.converged
    assert stop.force_calls == marked[0]["force_calls"] < record.force_calls / 2


def test_lanczos_mode_following_matches_the_hessian_route():
    settings = FollowingSettings(fmax=1e-6, curvature_method="lanczos")
    result = relax_with_mode_following(double_well, [0.0, 0.1, 0.1], settings)
    assert result.converged and abs(abs(result.x[0]) - 1.0) < 1e-4
    assert result.cycles[0]["curvature_method"] == "lanczos"


def test_descent_from_the_saddle_reaches_the_two_minima_it_joins():
    saddle = eigenvector_following(muller_brown, SADDLE + 0.01, fmax=1e-6)
    sides = descend_from_saddle(muller_brown, saddle.x, saddle.mode, fmax=1e-5)
    reached = sorted(tuple(np.round(r.x[:2], 3)) for r in sides.values())
    assert reached == sorted([tuple(np.round(MINIMUM_A[:2], 3)),
                              tuple(np.round(INTERMEDIATE[:2], 3))])


def _quadratic(matrix):
    return lambda x: (0.5 * x @ matrix @ x, -(matrix @ x))


@pytest.fixture
def indefinite():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    values = np.array([-0.7, 0.3, 0.9, 1.4, 2.0, 2.5, 3.1, 4.0, 6.0])
    return q @ np.diag(values) @ q.T, values, q[:, 0]


def test_lanczos_and_dimer_rotation_find_the_lowest_eigenpair(indefinite):
    matrix, values, lowest = indefinite
    objective = _quadratic(matrix)
    x = np.zeros(9)
    _, f = objective(x)
    start = np.ones(9)
    found = lanczos_lowest(objective, x, f, start, max_iterations=9,
                           tolerance=1e-10, min_iterations=9)
    assert found.curvature_eV_A2 == pytest.approx(values[0], abs=1e-6)
    assert abs(found.vector @ lowest) == pytest.approx(1.0, abs=1e-6)
    rotated = rotate_dimer(objective, x, f, start, max_rotations=200,
                           angle_tolerance=1e-8)
    assert rotated.curvature_eV_A2 == pytest.approx(values[0], abs=1e-5)


def test_finite_difference_hessian_and_bofill_update(indefinite):
    matrix, _, _ = indefinite
    objective = _quadratic(matrix)
    hessian, calls = finite_difference_hessian(objective, np.zeros(9))
    assert calls == 18 and np.allclose(hessian, matrix, atol=1e-8)
    # a secant update satisfies the secant condition exactly
    step = np.linspace(-0.1, 0.1, 9)
    updated = bofill_update(np.eye(9), step, matrix @ step)
    assert np.allclose(updated @ step, matrix @ step)


def test_rigid_projection_removes_translation_and_rotation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=15)
    assert rigid_basis(x, "all").shape == (6, 15)
    assert rigid_basis(x, "translations").shape == (3, 15)
    line = np.array([[0, 0, 0], [0, 0, 1.1], [0, 0, 2.3]], float).ravel()
    assert rigid_basis(line, "all").shape == (5, 9)
    counted = CountedObjective(lambda y: (0.0, np.ones_like(y)), RigidProjector("all"))
    _, forces = counted(x)
    assert np.allclose(forces.reshape(-1, 3).sum(axis=0), 0.0, atol=1e-12)
    assert counted.calls == 1


def mirror_trap(x):
    """x^4 - 2x^2 + (y^2 - x^2)^2 + y^2/2 + z^2/2.

    A first-order saddle at the origin whose unstable mode is x. The gradient
    keeps y = 0 (the mirror plane), and on that line the lowest point,
    (1/sqrt 2, 0), is a saddle of y: the true minima are at x^2 = 3/4,
    y^2 = 1/2, 1/8 lower."""
    X, Y, Z = x
    u = Y * Y - X * X
    energy = X ** 4 - 2 * X * X + u * u + 0.5 * Y * Y + 0.5 * Z * Z
    gx = 4 * X ** 3 - 4 * X - 4 * X * u
    gy = 4 * Y * u + Y
    return energy, -np.array([gx, gy, Z])


def test_a_descent_that_keeps_the_mirror_plane_is_continued_to_a_true_minimum():
    mode = np.array([1.0, 0.0, 0.0])
    plain = descend_from_saddle(mirror_trap, np.zeros(3), mode, fmax=1e-6)
    assert plain["plus"].energy_eV == pytest.approx(-0.5, abs=1e-8)
    assert plain["plus"].x[1] == 0.0 and plain["plus"].escaped_saddles == 0
    true = descend_from_saddle(mirror_trap, np.zeros(3), mode, fmax=1e-6,
                               true_minima=FollowingSettings(fmax=1e-6))
    for side in true.values():
        assert side.converged
        assert side.energy_eV == pytest.approx(-0.625, abs=1e-6)
        assert abs(side.x[1]) == pytest.approx(np.sqrt(0.5), abs=1e-4)
        assert side.escaped_saddles == 1


def test_a_quick_descent_reaches_the_same_true_minimum_in_fewer_calls():
    mode = np.array([1.0, 0.0, 0.0])
    calls = {}
    for optimizer, method in (("fire", "auto"), ("lbfgs", "krylov")):
        sides = descend_from_saddle(
            mirror_trap, np.zeros(3), mode, fmax=1e-6, optimizer=optimizer,
            true_minima=FollowingSettings(fmax=1e-6, optimizer=optimizer,
                                          curvature_method=method))
        for side in sides.values():
            assert side.converged and side.escaped_saddles == 1
            assert side.energy_eV == pytest.approx(-0.625, abs=1e-6)
        calls[optimizer] = sum(side.force_calls for side in sides.values())
    assert calls["lbfgs"] < 0.5 * calls["fire"]


def test_lbfgs_takes_back_a_step_that_went_up_and_gives_way_to_fire():
    def soft_beside_stiff(x):
        """A soft double well whose floor bends in a stiff direction."""
        u = x[1] - 2.0 * x[0] ** 2
        slope = 0.4 * x[0] * (x[0] ** 2 - 1.0)
        return (0.1 * (x[0] ** 2 - 1.0) ** 2 + 20.0 * u * u,
                -np.array([slope - 160.0 * u * x[0], 40.0 * u, 0.0]))

    seen = []
    def watched(x):
        seen.append(soft_beside_stiff(x))
        return seen[-1]

    quick = minimize(watched, [0.05, 0.0, 0.0], fmax=1e-4, optimizer="lbfgs")
    energies = np.array([e for e, _ in seen])
    assert quick.converged and quick.x[:2] == pytest.approx([1.0, 2.0], abs=1e-3)
    assert (np.diff(energies) > 1e-3).any()          # there was such a step
    assert quick.force_calls < 0.5 * minimize(soft_beside_stiff, [0.05, 0.0, 0.0],
                                              fmax=1e-4).force_calls
    # an energy that never falls, as one with no digits left: FIRE goes on from the start
    flat = minimize(lambda x: (0.0, -0.01 * np.asarray(x)), [1.0, 0.0, 0.0], fmax=1e-6,
                    optimizer="lbfgs", max_step=1e-3, max_steps=5000)
    assert flat.converged and flat.steps > 100
    with pytest.raises(ValueError, match="optimizer"):
        minimize(watched, np.zeros(3), optimizer="newton")


def test_krylov_does_not_stop_beside_a_soft_mode():
    """Lanczos sits still on a stiffer value while the soft negative one has hardly come
    into its subspace; the residual says so."""
    values = np.array([-0.05, 0.3, *np.linspace(5.0, 80.0, 28)])
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(30, 30)))
    objective = as_counted(_quadratic(q @ np.diag(values) @ q.T), "none")
    x = np.zeros(30)
    _, forces = objective(x)
    missed = {}
    for method in ("lanczos", "krylov", "auto"):
        settings = FollowingSettings(curvature_method=method, hessian_max_coordinates=29)
        got = [lowest_modes(objective, x, forces, settings, seed) for seed in range(60)]
        missed[method] = sum(g[0][0] > -0.01 for g in got)
        assert all(g[4] for g in got) and max(g[3] for g in got) <= 30
    assert missed["krylov"] == missed["auto"] == 0 < missed["lanczos"]


def rotor_on_top(x):
    """(x^2 - 1)^2 + (y^2 - 1)^2 / 20 + z^2 / 2.

    The origin is a second-order saddle: the reaction mode x (curvature -4)
    and a soft double well in y (curvature -0.2) at its top, like a methyl
    torsion eclipsed at a transition state. Gradients keep y = 0, so a search
    started there stays; the first-order saddles are at y = +-1, 0.05 lower."""
    X, Y, Z = x
    energy = (X * X - 1.0) ** 2 + 0.05 * (Y * Y - 1.0) ** 2 + 0.5 * Z * Z
    return energy, -np.array([4 * X * (X * X - 1.0), 0.2 * Y * (Y * Y - 1.0), Z])


@every("mode", [np.array([1.0, 0.0, 0.0]), None])
def test_a_saddle_with_a_soft_mode_at_its_top_is_moved_to_the_first_order_one(mode):
    plain = eigenvector_following(rotor_on_top, np.array([0.05, 0.0, 0.0]),
                                  mode_hint=[1.0, 0.0, 0.0], fmax=1e-8)
    assert plain.x[1] == 0.0                        # the mirror plane is kept
    result = leave_extra_negative_modes(rotor_on_top, np.zeros(3), mode, fmax=1e-8)
    assert result.converged and result.escaped_modes == 1
    assert result.energy_eV == pytest.approx(1.0, abs=1e-8)
    assert abs(result.x[1]) == pytest.approx(1.0, abs=1e-4)
    assert abs(result.x[0]) < 1e-4 and abs(result.mode[0]) == pytest.approx(1.0, abs=1e-3)


@every("sign", [1.0, -1.0])
def test_a_given_soft_direction_is_pushed_along_once(sign):
    """The caller's own soft mode (a vibrational analysis') replaces the
    Cartesian search for it: one push of the sign given, then the search."""
    result = leave_extra_negative_modes(rotor_on_top, np.zeros(3), [1.0, 0.0, 0.0],
                                        soft_direction=[0.0, sign, 0.0],
                                        displacement_A=0.1, fmax=1e-8)
    assert result.converged and result.escaped_modes == 1
    assert result.x[1] == pytest.approx(sign, abs=1e-4)
    assert result.energy_eV == pytest.approx(1.0, abs=1e-8)
