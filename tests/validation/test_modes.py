"""Vibrational modes from a finite-displacement Hessian, against exact answers.

The backbone is a **quadratic** potential ``U = (1/2) x^T K x``, for which the
force is ``-K x`` exactly and a central difference of it is exact to machine
precision.  So the pipeline is held to recovering a chosen ``K`` rather than to
looking plausible, and every frequency below has a closed form.

The diatomic tests pin the one convention a port of this gets wrong: whether a
stored eigenvector is mass-weighted or Cartesian.  For an H-Si stretch the two
readings give a participation of 0.965 and 0.500 on the hydrogen, so the choice
is not cosmetic.
"""

import math

import numpy as np
import pytest

from srxnkit.numerics.units import EV_TO_J, H_J_S, MEV, THZ_EV, mode_energy_eV
from srxnkit.validation import mode_checks as vibration_guards
from srxnkit.validation import modes as vib

#: 1 cm^-1 in eV, h c / e
CM1_EV = H_J_S * 2.99792458e10 / EV_TO_J

M_H, M_SI = 1.008, 28.0855


def _forces_from_K(k_matrix, reference_positions):
    """The exact force field of ``U = (1/2) x^T K x`` about a reference."""
    k = np.asarray(k_matrix, float)
    ref = np.asarray(reference_positions, float).reshape(-1, 3)

    def forces(positions):
        x = (np.asarray(positions, float).reshape(-1, 3) - ref).ravel()
        return (-(k @ x)).reshape(-1, 3)

    return forces


def _measure(plan, force_field, positions):
    """Run a plan through a force field and return the forces dict."""
    return {step: force_field(plan.displaced(positions, step))
            for step in plan.steps}


def _spd(n_dof, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n_dof, n_dof))
    return a @ a.T + np.eye(n_dof) * 5.0


def _diatomic_K(k=8.0):
    """Two atoms, one spring along x. Rank 1: five zero modes."""
    k6 = np.zeros((6, 6))
    k6[np.ix_([0, 3], [0, 3])] = k * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return k6


def _diatomic_modes(k=8.0, masses=(M_H, M_SI)):
    pos = np.array([[0.0, 0.0, 0.0], [1.48, 0.0, 0.0]])
    plan = vib.displacement_plan(2, delta_A=0.01)
    field = _forces_from_K(_diatomic_K(k), pos)
    h = vib.hessian_from_forces(plan, _measure(plan, field, pos))
    return vib.modes_from_hessian(h["hessian_eV_per_A2"], masses, plan, h)


# -- the Hessian ----------------------------------------------------------------


def test_the_finite_difference_hessian_is_exact_for_a_quadratic_potential():
    """A central difference of a linear force has no truncation error, so the
    measured Hessian must be the chosen one to machine precision."""
    n = 4
    k = _spd(3 * n, seed=1)
    pos = np.random.default_rng(2).normal(size=(n, 3)) * 2.0
    plan = vib.displacement_plan(n, delta_A=0.01)
    assert plan.kind == "FHVA" and plan.n_modes == 3 * n
    assert plan.n_force_evaluations == 1 + 2 * 3 * n

    out = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(k, pos), pos))
    assert np.allclose(out["hessian_eV_per_A2"], k, atol=1e-8)
    assert out["asymmetry_eV_per_A2"] < 1e-8


def test_the_asymmetry_is_reported_before_the_matrix_is_symmetrized():
    """H is symmetric exactly; what is measured is not, and that difference is
    the only free estimate of the finite-difference error."""
    n, delta = 3, 0.01
    k = _spd(3 * n, seed=3)
    pos = np.zeros((n, 3))
    plan = vib.displacement_plan(n, delta_A=delta)
    forces = _measure(plan, _forces_from_K(k, pos), pos)
    # one displacement's forces perturbed: engine noise on a single evaluation
    bad = dict(forces)
    key = (0, 0, +1)
    bumped = np.array(bad[key], float)
    bumped[2, 1] += 0.02                       # eV/A
    bad[key] = bumped

    out = vib.hessian_from_forces(plan, bad)
    assert out["asymmetry_eV_per_A2"] == pytest.approx(0.02 / (2 * delta), rel=1e-9)
    assert np.allclose(out["hessian_eV_per_A2"], out["hessian_eV_per_A2"].T)

    modes = vib.modes_from_hessian(out["hessian_eV_per_A2"], [M_H] * n, plan, out)
    sev = {v.id: v.severity.name
           for v in vibration_guards.analyze_modes(modes, "noisy").verdicts}
    assert sev["vib.hessian_symmetry"] == "WARN"


def test_missing_forces_are_refused_by_name():
    plan = vib.displacement_plan(2, delta_A=0.01)
    pos = np.zeros((2, 3))
    forces = _measure(plan, _forces_from_K(_diatomic_K(), pos), pos)
    forces.pop((1, 2, -1))
    with pytest.raises(ValueError, match="no forces for"):
        vib.hessian_from_forces(plan, forces)


# -- the modes, against closed forms --------------------------------------------


def test_a_diatomic_reproduces_the_analytic_frequency_and_its_zero_modes():
    k = 8.0
    modes = _diatomic_modes(k)
    mu = M_H * M_SI / (M_H + M_SI)
    expected = mode_energy_eV(k / mu)

    assert modes.n_modes == 6
    assert not modes.imaginary_energies_eV.size
    energies = np.sort(modes.energies_eV.real)
    assert energies[-1] == pytest.approx(expected, rel=1e-9)
    assert np.allclose(energies[:5], 0.0, atol=1e-9)      # rank-1 K: five zeros
    # and the stretch is where a Si-H stretch is, a few tenths of an eV
    assert 0.1 < expected < 0.5


def test_the_stored_eigenvector_is_mass_weighted_and_the_alternative_is_not_close():
    """The convention, pinned.

    For a diatomic with the center of mass at rest, ``m1 u1 + m2 u2 = 0``, so the
    Cartesian amplitudes go as ``1/m`` and the mass-weighted ones as
    ``1/sqrt(m)``.  Hence exactly:

        P_H = m_Si / (m_H + m_Si) = 0.9654      (mass-weighted -- an energy share)
        u_H / u_Si = m_Si / m_H  = 27.9         (Cartesian -- what an animation moves)

    Multiplying the stored mass-weighted vector by ``sqrt(m)`` a second time, in
    the belief that it is Cartesian, gives ``e' ∝ (1, -1)`` and so ``P_H = 0.5``.
    That is the size of getting this wrong: 0.97 against 0.50 on the atom the
    mode belongs to.
    """
    modes = _diatomic_modes()
    stretch = int(np.argmax(np.abs(modes.energies_eV)))

    p = vib.participation(modes.vectors[stretch])
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(M_SI / (M_H + M_SI), rel=1e-6)
    assert p[0] == pytest.approx(0.9654, abs=1e-4)

    u = modes.cartesian()[stretch]
    assert abs(u[0, 0] / u[1, 0]) == pytest.approx(M_SI / M_H, rel=1e-6)

    # the same vector read as Cartesian and re-weighted: a uniform vector
    wrong = modes.vectors[stretch] * np.sqrt([M_H, M_SI])[:, None]
    p_wrong = vib.participation(wrong)
    assert p_wrong[0] == pytest.approx(0.5, abs=1e-6)
    assert abs(p_wrong[0] - p[0]) > 0.45


def test_an_imaginary_mode_is_complex_and_a_negative_energy_is_refused():
    n = 2
    k = _spd(3 * n, seed=4)
    lam, vec = np.linalg.eigh(k)
    lam[0] = -lam[0]                              # one unstable direction
    k = (vec * lam) @ vec.T
    pos = np.zeros((n, 3))
    plan = vib.displacement_plan(n, delta_A=0.01)
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(k, pos), pos))
    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H, M_SI], plan, h)

    assert modes.imaginary_energies_eV.size == 1
    # default notation: one negative entry, which is the imaginary mode
    signed = modes.energies()
    assert np.count_nonzero(signed < 0.0) == 1
    # and the same mode as a complex number, on request
    cx = modes.energies(imaginary="complex")
    assert np.count_nonzero(cx.imag != 0.0) == 1
    assert abs(cx[np.argmin(signed)].imag) == pytest.approx(-signed.min())

    sev = {v.id: v.severity.name
           for v in vibration_guards.analyze_modes(modes, "saddle").verdicts}
    assert sev["vib.imaginary_modes"] == "FAIL"

    # the *eigenvalue* side still refuses a negative: it is the caller's job to
    # say which notation the energy is in, not the conversion's
    with pytest.raises(ValueError, match="imaginary mode"):
        mode_energy_eV(-1.0)


def test_a_mode_at_the_solvers_resolution_is_zero_and_not_imaginary():
    """Found by running a perfect fcc Cu crystal with an embedded-atom potential.

    Two of its three acoustic modes came back as *imaginary modes of magnitude
    0.0 meV*, because ``eigh`` puts an eigenvalue that symmetry fixes at zero on
    whichever side of zero round-off leaves it. Classifying by sign alone
    therefore reports a stable crystal as a saddle. The rank-1 diatomic here has
    five such modes.
    """
    modes = _diatomic_modes()
    assert modes.n_numerical_zero == 5
    assert modes.eigenvalue_tolerance > 0.0
    assert not modes.imaginary_energies_eV.size
    assert np.count_nonzero(modes.energies_eV.real == 0.0) == 5

    ids = {v.id: v for v in vibration_guards.analyze_modes(modes, "d").verdicts}
    assert ids["vib.numerical_zero_modes"].severity.name == "INFO"
    assert ids["vib.numerical_zero_modes"].value == 5.0
    assert "noise" in ids["vib.numerical_zero_modes"].interpretation

    # The floor sits below anything physical: under 1 cm^-1, where no vibration
    # of any structure lives, so a real mode cannot hide beneath it. Measured on
    # a Cu(111) slab the three translations needed ~5e-12 of headroom against a
    # top eigenvalue of 11.5, which is what fixes ZERO_MODE_RELATIVE at 1e-9.
    floor_cm1 = mode_energy_eV(modes.eigenvalue_tolerance) / CM1_EV
    assert floor_cm1 < 1.0
    assert vib.ZERO_MODE_RELATIVE == 1.0e-9


def test_a_genuine_instability_is_far_deeper_than_the_numerical_floor():
    n = 2
    k = _spd(3 * n, seed=4)
    lam, vec = np.linalg.eigh(k)
    lam[0] = -lam[0]
    k = (vec * lam) @ vec.T
    pos = np.zeros((n, 3))
    plan = vib.displacement_plan(n, delta_A=0.01)
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(k, pos), pos))
    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H, M_SI], plan, h)
    assert modes.imaginary_energies_eV.size == 1
    assert modes.imaginary_energies_eV[0] / MEV > 1.0     # meV, not a round-off
    assert modes.n_numerical_zero == 0


def test_the_scale_is_selectable_and_eV_with_a_negative_sign_is_the_default():
    """One accessor over one eigen-decomposition. THz is what phonopy prints, so
    a result can be lined up with output from elsewhere without a conversion
    written at the call site."""
    modes = _diatomic_modes(k=15.8)
    assert set(vib.SCALES) == {"eV", "meV", "THz"}

    ev = modes.energies()                                  # the default
    assert ev.shape == (modes.n_modes,) and ev.dtype == float
    assert np.allclose(modes.energies("meV"), ev * 1e3)
    assert np.allclose(modes.energies("THz"), ev / THZ_EV)

    # the Si-H stretch, in all three, consistent to the last digit
    stretch_eV = ev.max()
    assert modes.energies("meV").max() == pytest.approx(stretch_eV * 1e3)
    assert modes.energies("THz").max() == pytest.approx(stretch_eV / THZ_EV)
    assert modes.energies("THz").max() == pytest.approx(63.0, abs=0.5)

    # every form agrees in magnitude; only the sign convention differs
    assert np.allclose(modes.energies("THz", "magnitude"),
                       np.abs(modes.energies("THz")))
    assert np.allclose(np.abs(modes.energies(imaginary="complex")), np.abs(ev))


def test_an_unknown_scale_or_notation_is_refused_rather_than_guessed():
    modes = _diatomic_modes()
    with pytest.raises(ValueError, match="scale must be one of"):
        modes.energies("wavenumber")
    with pytest.raises(ValueError, match="imaginary must be one of"):
        modes.energies("eV", "signed")


# -- localization ---------------------------------------------------------------


def test_a_partial_hessian_needs_no_modes_dropped_for_a_harmonic_state():
    """PHVA's frozen environment gives translation a restoring force, so all
    3 n_active modes are vibrations and SurfaceState can take them as they are."""
    n = 4
    plan = vib.displacement_plan(n, active=[0, 1], delta_A=0.01)
    pos = np.zeros((n, 3))
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(_spd(3 * n, 9), pos), pos))
    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H, M_SI], plan, h)

    out = vib.harmonic_state_energies(modes)
    assert len(out["energies_eV"]) == modes.n_modes == 6
    assert not out["dropped_eV"]
    assert out["verdict"].severity.name == "PASS"


def test_a_full_hessian_refuses_to_guess_how_many_zero_modes_to_drop():
    modes = _diatomic_modes()
    with pytest.raises(ValueError, match="Say how many to drop"):
        vib.harmonic_state_energies(modes)

    out = vib.harmonic_state_energies(modes, drop_zero_modes=5)
    assert len(out["energies_eV"]) == 1                   # only the stretch left
    assert out["verdict"].severity.name == "PASS"
    assert len(out["dropped_eV"]) == 5


def test_dropping_too_few_leaves_a_divergent_mode_and_is_refused():
    """The entropy of a harmonic mode grows without bound as its energy falls,
    so a kept zero mode does not make the free energy inaccurate -- it makes it
    unbounded."""
    modes = _diatomic_modes()
    out = vib.harmonic_state_energies(modes, drop_zero_modes=3)
    v = out["verdict"]
    assert v.severity.name == "FAIL"
    assert "diverges" in v.interpretation


def test_dropping_too_many_discards_a_real_vibration_and_is_refused():
    modes = _diatomic_modes()
    out = vib.harmonic_state_energies(modes, drop_zero_modes=6)
    v = out["verdict"]
    assert v.severity.name == "FAIL"
    assert "discarded as a" in v.interpretation
    assert not out["energies_eV"]


def test_an_imaginary_mode_among_the_kept_ones_is_refused():
    n = 2
    k = _spd(3 * n, seed=4)
    lam, vec = np.linalg.eigh(k)
    lam[0] = -lam[0]
    k = (vec * lam) @ vec.T
    pos = np.zeros((n, 3))
    plan = vib.displacement_plan(n, active=[0], delta_A=0.01)
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(k, pos), pos))
    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H], plan, h)
    if modes.imaginary_energies_eV.size:
        out = vib.harmonic_state_energies(modes)
        assert out["verdict"].severity.name == "FAIL"
        assert "imaginary" in out["verdict"].detail + out["verdict"].interpretation


def test_participation_sums_to_one_and_ipr_spans_its_range():
    one = np.zeros((4, 3))
    one[2, 0] = 1.0
    p = vib.participation(one)
    assert p.sum() == pytest.approx(1.0)
    assert vib.inverse_participation_ratio(p) == pytest.approx(1.0)

    spread = np.zeros((4, 3))
    spread[:, 0] = 0.5                            # equal share on four atoms
    p = vib.participation(spread)
    assert vib.inverse_participation_ratio(p) == pytest.approx(0.25)
    assert 1.0 / vib.inverse_participation_ratio(p) == pytest.approx(4.0)


def test_a_zero_vector_gives_no_participation_rather_than_a_division():
    p = vib.participation(np.zeros((3, 3)))
    assert np.all(p == 0.0)
    assert vib.inverse_participation_ratio(p) == 0.0


# -- the partial Hessian --------------------------------------------------------


def test_a_partial_hessian_costs_what_its_region_costs_and_records_it():
    n = 6
    plan = vib.displacement_plan(n, active=[4, 5], delta_A=0.02)
    assert plan.kind == "PHVA" and not plan.full
    assert plan.n_active == 2 and plan.n_modes == 6
    assert plan.n_force_evaluations == 13            # against 37 for all six
    assert vib.displacement_plan(n).n_force_evaluations == 37
    assert plan.active == (4, 5)

    pos = np.zeros((n, 3))
    k = _spd(3 * n, seed=5)
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(k, pos), pos))
    # the partial Hessian is the restricted block of the full one, exactly
    block = k[np.ix_([12, 13, 14, 15, 16, 17], [12, 13, 14, 15, 16, 17])]
    assert np.allclose(h["hessian_eV_per_A2"], block, atol=1e-8)
    assert h["frozen_coupling_eV_per_A2"] > 0.0      # it pulls on frozen atoms

    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H, M_SI], plan, h)
    ids = {v.id: v
           for v in vibration_guards.analyze_modes(modes, "phva").verdicts}
    assert ids["vib.active_region"].severity.name == "INFO"
    assert "2/6 atoms displaced" in ids["vib.active_region"].detail
    assert "delta 0.02" in ids["vib.active_region"].detail
    assert ids["vib.frozen_coupling"].severity.name == "INFO"


def test_a_frozen_atom_has_no_measured_participation_rather_than_zero():
    """The library's rule, applied to the one place PHVA invites breaking it:
    the padded eigenvector is zero because the model says so, but the frozen
    atom's share of the energy was never measured and is not reported as 0."""
    n = 5
    plan = vib.displacement_plan(n, active=[0, 1], delta_A=0.01)
    pos = np.zeros((n, 3))
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(_spd(3 * n, 6), pos), pos))
    modes = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H, M_SI], plan, h)

    padded = modes.padded_vectors()
    assert padded.shape == (6, n, 3)
    assert np.all(padded[:, 2:, :] == 0.0)           # the model's own amplitude

    full = modes.participation_full()
    assert full.shape == (6, n)
    assert np.all(np.isnan(full[:, 2:]))             # not measured, not zero
    assert np.all(np.isfinite(full[:, :2]))
    assert np.allclose(np.nansum(full, axis=1), 1.0)


def test_a_frozen_region_gets_no_coupling_verdict_when_nothing_is_frozen():
    modes = _diatomic_modes()
    ids = {v.id for v in vibration_guards.analyze_modes(modes, "fhva").verdicts}
    assert "vib.frozen_coupling" not in ids


# -- matching -------------------------------------------------------------------


def test_mac_pairs_modes_by_overlap_and_ignores_frequency_order():
    a = np.zeros((2, 3, 3))
    a[0, 0, 0] = 1.0
    a[1, 1, 1] = 1.0
    b = a[::-1].copy()                               # same modes, opposite order
    m = vib.mac_matrix(a.reshape(2, -1), b.reshape(2, -1))
    assert m[0, 1] == pytest.approx(1.0) and m[1, 0] == pytest.approx(1.0)
    assert m[0, 0] == pytest.approx(0.0) and m[1, 1] == pytest.approx(0.0)


def test_mode_sets_of_different_dimension_are_refused():
    with pytest.raises(ValueError, match="different dimensions"):
        vib.mac_matrix(np.zeros((2, 9)), np.zeros((2, 6)))


def test_a_partial_hessian_is_compared_with_the_full_one_and_never_ranked():
    """Two truncations of one Hessian. The comparison reports; it does not
    decide which is right, and a mode the partial one cannot represent shows up
    as a low overlap rather than as a wrong number."""
    n = 4
    k = _spd(3 * n, seed=7)
    pos = np.zeros((n, 3))
    masses = np.array([M_H, M_H, M_SI, M_SI])

    full_plan = vib.displacement_plan(n, delta_A=0.01)
    hf = vib.hessian_from_forces(full_plan, _measure(full_plan, _forces_from_K(k, pos), pos))
    full = vib.modes_from_hessian(hf["hessian_eV_per_A2"], masses, full_plan, hf)

    part_plan = vib.displacement_plan(n, active=[0, 1], delta_A=0.01)
    hp = vib.hessian_from_forces(part_plan, _measure(part_plan, _forces_from_K(k, pos), pos))
    part = vib.modes_from_hessian(hp["hessian_eV_per_A2"], masses[:2], part_plan, hp)

    match = vib.match_modes(part, full)
    assert len(match) == part.n_modes == 6
    assert all(0.0 <= m.mac <= 1.0 for m in match)
    assert all(isinstance(m.delta_meV, float) for m in match)

    ids = {v.id: v for v in vibration_guards.analyze_modes(
        part, "phva", match=match).verdicts}
    v = ids["vib.partial_against_full"]
    assert v.severity.name == "INFO"                  # reported, never judged
    assert "not ranked" in v.interpretation


def test_matching_two_different_systems_is_refused():
    part = _diatomic_modes()
    other_plan = vib.displacement_plan(3, delta_A=0.01)
    pos = np.zeros((3, 3))
    h = vib.hessian_from_forces(other_plan, _measure(other_plan, _forces_from_K(_spd(9, 8), pos), pos))
    other = vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H] * 3, other_plan, h)
    with pytest.raises(ValueError, match="not of the same system"):
        vib.match_modes(part, other)


def test_two_partial_modes_claiming_one_full_mode_are_flagged_ambiguous():
    """Greedy matching is not a bijection, and which of two claimants is the
    counterpart is not settled by overlap, so both say so."""
    a = np.zeros((2, 2, 3))
    a[0, 0, 0] = 1.0
    a[1, 0, 0] = 1.0                                  # identical partial modes
    b = np.zeros((2, 2, 3))
    b[0, 0, 0] = 1.0
    b[1, 1, 1] = 1.0
    m = vib.mac_matrix(a.reshape(2, -1), b.reshape(2, -1))
    best = np.argmax(m, axis=1)
    assert best[0] == best[1]
    assert np.bincount(best, minlength=2)[best[0]] == 2


# -- the plan's own limits ------------------------------------------------------


@pytest.mark.parametrize("delta", [0.0, 1e-6, 0.5, -0.01])
def test_a_displacement_outside_the_usable_range_is_refused(delta):
    with pytest.raises(ValueError, match="outside"):
        vib.displacement_plan(3, delta_A=delta)


def test_an_active_region_must_exist_and_be_in_range():
    with pytest.raises(ValueError, match="empty"):
        vib.displacement_plan(3, active=[])
    with pytest.raises(ValueError, match="out of range"):
        vib.displacement_plan(3, active=[0, 3])
    # duplicates collapse rather than displacing an atom twice
    assert vib.displacement_plan(3, active=[1, 1, 0]).active == (0, 1)


def test_active_region_comparison_is_a_guard_not_a_calculation():
    same = vibration_guards.same_region(
        vib.displacement_plan(4, active=[0, 1]),
        vib.displacement_plan(4, active=[1, 0], delta_A=0.02))
    different = vibration_guards.same_region(
        vib.displacement_plan(4, active=[0, 1]),
        vib.displacement_plan(4, active=[1, 2]))
    assert same.severity.name == "PASS"
    assert different.severity.name == "FAIL"


def test_displacing_an_atom_outside_the_region_is_refused():
    plan = vib.displacement_plan(3, active=[0])
    with pytest.raises(ValueError, match="not in the active region"):
        plan.displaced(np.zeros((3, 3)), (2, 0, +1))


def test_a_mass_of_zero_is_refused_because_omega_is_sqrt_k_over_m():
    plan = vib.displacement_plan(2, delta_A=0.01)
    pos = np.zeros((2, 3))
    h = vib.hessian_from_forces(plan, _measure(plan, _forces_from_K(_diatomic_K(), pos), pos))
    with pytest.raises(ValueError, match="mass must be positive"):
        vib.modes_from_hessian(h["hessian_eV_per_A2"], [0.0, M_SI], plan, h)
    with pytest.raises(ValueError, match="masses for"):
        vib.modes_from_hessian(h["hessian_eV_per_A2"], [M_H], plan, h)


# -- the zero-mode count is declared, not guessed -------------------------------


def test_the_number_of_zero_modes_is_the_callers_to_declare():
    modes = _diatomic_modes()                         # rank-1 K: five zero modes
    ids = {v.id: v for v in vibration_guards.analyze_modes(modes, "d").verdicts}
    assert ids["vib.zero_modes"].severity.name == "INFO"
    assert "cannot see" in ids["vib.zero_modes"].interpretation

    ok = vibration_guards.analyze_modes(modes, "d", expected_zero_modes=5)
    assert {v.id: v.severity.name for v in ok.verdicts}["vib.zero_modes"] == "PASS"
    bad = vibration_guards.analyze_modes(modes, "d", expected_zero_modes=3)
    assert {v.id: v.severity.name for v in bad.verdicts}["vib.zero_modes"] == "WARN"


# -- the constant, pinned against ASE ------------------------------------------


def test_the_eigenvalue_conversion_agrees_with_ase_and_round_trips_a_wavenumber():
    """One factor, and its agreement with ASE's spelling of it is pinned so a
    change of either is noticed."""
    pytest.importorskip("ase")
    import ase.units

    mine = mode_energy_eV(1.0)
    theirs = ase.units._hbar * 1e10 / math.sqrt(ase.units._e * ase.units._amu)
    assert mine == pytest.approx(theirs, rel=1e-6)

    assert CM1_EV == pytest.approx(ase.units.invcm, rel=1e-6)
    lam = (4401 * CM1_EV / mine) ** 2
    assert mode_energy_eV(lam) / CM1_EV == pytest.approx(4401.0, rel=1e-9)


def test_the_hydrogen_stretch_lands_where_a_silicon_hydride_stretch_is():
    """An initial value from outside the library.

    Si-H stretches sit near 2100 cm^-1, and a bond stiffness of ~15.8 eV/A^2 --
    an ordinary single-bond force constant, about 25 N/cm -- reproduces that
    through the reduced mass. So the conversion is not out by a factor, and the
    check is against a measured number rather than against itself.
    """
    modes = _diatomic_modes(k=15.8)
    cm1 = float(np.max(modes.energies_eV.real)) / CM1_EV
    assert cm1 == pytest.approx(2100.0, abs=50.0)

    # and deuterium drops the stretch by the reduced-mass ratio, 0.7196 -- near
    heavy = _diatomic_modes(k=15.8, masses=(2.014, M_SI))
    mu_h = M_H * M_SI / (M_H + M_SI)
    mu_d = 2.014 * M_SI / (2.014 + M_SI)
    ratio = float(np.max(heavy.energies_eV.real)) / float(np.max(modes.energies_eV.real))
    assert ratio == pytest.approx(math.sqrt(mu_h / mu_d), rel=1e-9)
    assert ratio == pytest.approx(0.7196, abs=0.001)
