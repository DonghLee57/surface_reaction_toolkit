"""Trust checks for finite-displacement modes.

:mod:`.modes` owns the numerical model and its thresholds; this module takes a
completed mode result and turns it into verdicts.
"""

from __future__ import annotations

import numpy as np

from ..numerics.units import MEV, mode_energy_eV
from .modes import (
    ASYMMETRY_MEV,
    MAC_GOOD,
    SOFT_MODE_MEV,
    DisplacementPlan,
    VibrationalModes,
)
from .verdicts import GuardReport, Severity, Verdict

__all__ = ["analyze_modes", "reference_is_stationary", "same_region"]


def _mode_count(modes: VibrationalModes, label: str) -> Verdict:
    """Three modes for every displaced atom."""
    plan = modes.plan
    return Verdict(
        "vib.mode_count",
        Severity.PASS if modes.n_modes == plan.n_modes else Severity.FAIL,
        "every degree of freedom of the active region has a mode",
        float(modes.n_modes), f"3 x {plan.n_active} = {plan.n_modes}",
        f"{label}: {modes.n_modes} modes from {plan.n_active} displaced atoms "
        f"of {plan.natoms}",
        interpretation=None if modes.n_modes == plan.n_modes else
        "A mode has been lost or invented between the Hessian and here: the "
        "dynamical matrix of n_active atoms has exactly 3 n_active eigenvalues "
        "and every one of them is a mode.")


def _active_region(modes: VibrationalModes, label: str) -> Verdict:
    """Which atoms were displaced, and how far."""
    plan = modes.plan
    return Verdict(
        "vib.active_region", Severity.INFO,
        "which atoms were displaced is part of the result",
        float(plan.n_active), f"recorded, with delta = {plan.delta_A:g} A",
        f"{label}: {plan.kind}, {plan.n_active}/{plan.natoms} atoms displaced, "
        f"delta {plan.delta_A:g} A, {plan.n_force_evaluations} force "
        f"evaluations",
        interpretation="A partial Hessian is only comparable with another one "
                       "over the same frozen region: the substrate's own modes "
                       "cancel between two states when it is the same "
                       "substrate, and not otherwise. The displacement is a "
                       "discretization choice and belongs in `conv` -- scan it "
                       "rather than trust it.")


def _hessian_symmetry(modes: VibrationalModes, label: str) -> Verdict:
    """The asymmetry of the measured Hessian, as an energy."""
    asym = float(modes.hessian.get("asymmetry_eV_per_A2", 0.0))
    diag = float(modes.hessian.get("diagonal_eV_per_A2", 0.0))
    cost = 0.0
    if diag > 0.0:
        mass = float(np.min(modes.masses_amu))
        cost = (mode_energy_eV(max(diag + asym, 0.0) / mass)
                - mode_energy_eV(max(diag - asym, 0.0) / mass)) / MEV / 2.0
    bad = cost > ASYMMETRY_MEV
    return Verdict(
        "vib.hessian_symmetry",
        Severity.WARN if bad else Severity.PASS,
        "the measured second derivative is symmetric", float(cost),
        f"< {ASYMMETRY_MEV:g} meV of mode energy",
        f"{label}: asymmetry {asym:.4g} eV/A^2 against a largest diagonal "
        f"of {diag:.4g}, worth about {cost:.3g} meV",
        interpretation=None if not bad else
        "H is a second derivative and is symmetric exactly, so the "
        "asymmetry is the finite-difference error plus the engine's force "
        "noise, and symmetrizing hides it. Either the displacement is too "
        "small for the force resolution or the structure is not at a "
        "stationary point.",
        blind_to="an error that is symmetric -- an unrelaxed structure "
                 "biases both signs the same way and shows up here as zero")


def _frozen_coupling(modes: VibrationalModes, label: str) -> Verdict:
    """The force constants between active and frozen atoms."""
    diag = float(modes.hessian.get("diagonal_eV_per_A2", 0.0))
    coupling = float(modes.hessian.get("frozen_coupling_eV_per_A2", 0.0))
    return Verdict(
        "vib.frozen_coupling", Severity.INFO,
        "how hard the modes pull on the atoms PHVA holds still",
        coupling, "reported, not judged",
        f"{label}: largest force constant between an active atom and a "
        f"frozen one, {coupling:.4g} eV/A^2, against a largest active "
        f"diagonal of {diag:.4g}",
        interpretation="This is the partial Hessian's own error term: "
                       "the curvature it truncated. Small against the "
                       "diagonal means the frozen region was a fair "
                       "thing to freeze for these modes. It does not "
                       "say the frozen atoms would not have moved -- "
                       "only a full Hessian says that.")


def _acoustic_sum_rule(modes: VibrationalModes, label: str) -> Verdict:
    """Whether the columns of a full Hessian sum to zero."""
    total = float(modes.hessian.get("total_sum_eV_per_A2", 0.0))
    cols = float(modes.hessian.get("sum_rule_eV_per_A2", 0.0))
    diag = float(modes.hessian.get("diagonal_eV_per_A2", 0.0))
    rel = cols / diag if diag > 0.0 else 0.0
    bad = rel > 1.0e-3
    return Verdict(
        "vib.translational_invariance",
        Severity.WARN if bad else Severity.PASS,
        "the full Hessian obeys the acoustic sum rule", float(rel),
        "the worst column sum < 1e-3 of the largest diagonal",
        f"{label}: columns sum to at most {cols:.3g} eV/A^2 against a "
        f"largest diagonal of {diag:.3g} ({rel:.2e} of it); the whole "
        f"matrix sums to {total:.3g}",
        interpretation="Moving every atom together costs nothing, so every "
                       "column of an exact full Hessian sums to zero. What "
                       "is measured does not, and the residual is an "
                       "independent check on the differentiation itself -- "
                       "it does not depend on the structure being the right "
                       "one, only on the forces belonging to the "
                       "configurations they are assigned to. It is also "
                       "what sets how well a zero mode can be resolved, "
                       "which is why the three translations are not at "
                       "machine precision. Note the residual is the worst "
                       "*column* sum: the sum over the whole matrix "
                       "cancels and was 1e-14 on a slab whose columns were "
                       "1e-4 out, so the total alone says nothing."
                       + ("" if not bad else
                          " At this size the translations are no longer "
                          "cleanly separated from real soft modes: relax "
                          "further, or check the force precision."),
        blind_to="a permutation of the atoms that is consistent between "
                 "displacements -- the sum rule holds for it too")


def _partial_sum(modes: VibrationalModes, label: str) -> Verdict:
    """What a partial Hessian sums to, which is no error."""
    return Verdict(
        "vib.translational_invariance", Severity.INFO,
        "the acoustic sum rule does not apply to a partial Hessian",
        float(modes.hessian.get("total_sum_eV_per_A2", 0.0)),
        "not a check here",
        f"{label}: the restricted block sums to "
        f"{float(modes.hessian.get('total_sum_eV_per_A2', 0.0)):.3g} eV/A^2, "
        "which is the frozen region's doing and not an error",
        interpretation="Translating only the active atoms does cost energy, "
                       "because the frozen ones stay behind. So a partial "
                       "Hessian has no zero modes and its sum rule residual "
                       "is a physical quantity rather than a measure of "
                       "accuracy -- which also means this route loses the "
                       "one check that is independent of the structure.")


def _numerical_zero_modes(modes: VibrationalModes, label: str) -> Verdict:
    """The modes the eigensolver cannot tell from zero."""
    floor = mode_energy_eV(modes.eigenvalue_tolerance) / MEV
    return Verdict(
        "vib.numerical_zero_modes", Severity.INFO,
        "modes below the eigensolver's resolution are zero, not imaginary",
        float(modes.n_numerical_zero),
        f"|lambda| <= {modes.eigenvalue_tolerance:.3g} eV/(amu A^2), "
        f"about {floor:.2g} meV",
        f"{label}: {modes.n_numerical_zero} eigenvalue(s) inside the "
        f"solver's backward error, set to exactly zero",
        interpretation="A mode that symmetry puts at zero -- a rigid "
                       "translation -- lands on whichever side of zero the "
                       "noise leaves it, so its sign says nothing. These "
                       "are counted as zero modes rather than as imaginary "
                       "ones. The floor is not round-off in the "
                       "eigensolver: it is the force noise a finite "
                       "difference divides by 2 delta, which on a relaxed "
                       "slab put the three translations 25x above "
                       "machine precision. A real instability is orders of "
                       "magnitude deeper than it.",
        blind_to="a genuine instability softer than the floor, which no "
                 "finite-difference Hessian at this displacement could "
                 "resolve either")


def _imaginary_modes(modes: VibrationalModes, label: str) -> Verdict:
    """The imaginary modes, and how many are a drift of the whole cell."""
    imag = modes.imaginary_energies_eV
    ratio = modes.collective_ratio()
    drift = [index for index, energy in enumerate(modes.energies_eV)
             if energy.imag and ratio[index] > 0.1]
    return Verdict(
        "vib.imaginary_modes", Severity.FAIL,
        "the structure is a minimum", float(imag.size), "0 imaginary modes",
        f"{label}: {imag.size} imaginary at "
        f"{np.round(np.sort(imag)[::-1] / MEV, 2).tolist()} meV; "
        f"{len(drift)} of them move every atom together "
        f"(collective ratio > 0.1)",
        interpretation="An imaginary mode means this is a saddle, not a "
                       "minimum, and its harmonic free energy is not "
                       "defined -- a symmetric structure can be one "
                       "Relax from a displaced start. "
                       + ("Modes that move every atom together are usually "
                          "a rigid drift of the whole cell rather than an "
                          "instability, and freezing the substrate (PHVA) "
                          "removes them; that is a change of calculation, "
                          "not a repair of this one."
                          if drift else
                          "These are localized, so they are a real "
                          "instability of the structure rather than a "
                          "drift artifact. An adsorbate on a high-symmetry "
                          "site is the common case: it relaxes there "
                          "because symmetry cancels the force, and slides "
                          "off once displaced."))


def _zero_modes(modes: VibrationalModes, label: str, expected_zero_modes: int | None) -> Verdict:
    """The modes near zero energy against the number symmetry requires."""
    soft = [index for index, energy in enumerate(modes.energies_eV)
            if not energy.imag and energy.real / MEV < SOFT_MODE_MEV]
    if expected_zero_modes is None:
        return Verdict(
            "vib.zero_modes", Severity.INFO,
            "the number of modes expected at zero energy was not declared",
            float(len(soft)), "declared by the caller",
            f"{label}: {len(soft)} mode(s) below {SOFT_MODE_MEV:g} meV",
            interpretation="3 for a periodic FHVA (rigid translations), 6 for "
                           "an isolated molecule (translations and rotations), "
                           "0 for a PHVA -- the frozen region gives "
                           "translation a restoring force. Which applies "
                           "depends on a boundary condition this module cannot "
                           "see, so nothing is assumed.")
    expected = int(expected_zero_modes)
    ok = len(soft) == expected
    return Verdict(
        "vib.zero_modes",
        Severity.PASS if ok else Severity.WARN,
        "the modes at zero energy are the ones symmetry requires",
        float(len(soft)), f"{expected} below {SOFT_MODE_MEV:g} meV",
        f"{label}: {len(soft)} soft mode(s) "
        f"{[round(float(modes.energies_eV[i].real) / MEV, 2) for i in soft]} "
        f"meV, expected {expected}",
        interpretation=None if ok else
        ("More soft modes than the boundary conditions require: the "
         "structure is not fully relaxed, or a genuinely frustrated "
         "translation is present, whose harmonic entropy diverges as its "
         "energy falls and which ASE's HinderedThermo treats properly."
         if len(soft) > expected else
         "Fewer soft modes than translation alone demands, which a correct "
         "full Hessian cannot have: check that every atom was displaced "
         "and that the forces belong to the structure they are assigned to."))


def _partial_against_full(match: list, label: str) -> Verdict:
    """The modes of a partial Hessian against those of the full one."""
    macs = np.array([item.mac for item in match], float)
    poor = [item for item in match if item.mac < MAC_GOOD]
    ambiguous = [item for item in match if item.ambiguous]
    worst_shift = max((abs(item.delta_meV) for item in match), default=0.0)
    return Verdict(
        "vib.partial_against_full", Severity.INFO,
        "the partial Hessian's modes against the full one's, by overlap",
        float(np.median(macs)), "reported, not judged",
        f"{label}: median MAC {np.median(macs):.3f}, {len(poor)} of "
        f"{len(match)} below {MAC_GOOD:g}, {len(ambiguous)} ambiguous; "
        f"largest energy shift {worst_shift:.1f} meV",
        interpretation="Two truncations of one Hessian, compared and not "
                       "ranked -- neither is the reference for the other. "
                       "A low MAC marks a mode the partial Hessian cannot "
                       "represent, usually one delocalized onto the frozen "
                       "atoms; an ambiguous pair means two partial modes "
                       "claim one full mode, so the correspondence is not "
                       "settled by overlap alone. What decides whether any "
                       "of it matters is the free energy the shifts are "
                       "worth, not the MAC.")


def analyze_modes(modes: VibrationalModes, label: str = "vibrations",
                  expected_zero_modes: int | None = None,
                  match: list | None = None, expected_order: int = 0) -> GuardReport:
    """Apply every trust check available from one completed mode result.

    ``expected_order`` -- 1 at a transition state, whose imaginary mode is no failure: they
    are then counted by :func:`~.transition_checks.stationary_order` and not here."""
    report = GuardReport(f"{label} ({modes.plan.kind})")
    report.add(_mode_count(modes, label))
    report.add(_active_region(modes, label))
    if modes.hessian:
        report.add(_hessian_symmetry(modes, label))
        if modes.plan.full:
            report.add(_acoustic_sum_rule(modes, label))
        else:
            report.add(_frozen_coupling(modes, label))
            report.add(_partial_sum(modes, label))
    if modes.n_numerical_zero:
        report.add(_numerical_zero_modes(modes, label))
    if modes.imaginary_energies_eV.size and expected_order == 0:
        report.add(_imaginary_modes(modes, label))
    report.add(_zero_modes(modes, label, expected_zero_modes))
    if match:
        report.add(_partial_against_full(match, label))
    return report


def same_region(a: DisplacementPlan, b: DisplacementPlan,
                label: str = "two states") -> Verdict:
    """Check that two partial Hessians froze the same substrate region."""
    same = (a.active == b.active) and a.natoms == b.natoms
    delta = float(len(set(a.active) ^ set(b.active)))
    return Verdict(
        "vib.same_active_region",
        Severity.PASS if same else Severity.FAIL,
        "the states being compared displaced the same atoms", delta,
        "identical active regions",
        f"{label}: {a.n_active} and {b.n_active} atoms displaced of "
        f"{a.natoms} and {b.natoms}, {int(delta)} not in both; "
        f"delta {a.delta_A:g} and {b.delta_A:g} A",
        interpretation=None if same else
        "The frozen substrate cancels between two states only if it is the same "
        "frozen substrate. Whatever the mismatched atoms contribute stays in "
        "the difference.",
        blind_to="a region that matches but was frozen at different positions "
                 "-- same indices, different substrate geometry, which this "
                 "does not compare")


def reference_is_stationary(fmax_eV_per_A: float, hessian: dict, label: str,
                            cost_limit_meV: float = 1.0) -> Verdict:
    """Is the structure a Hessian expands about at a minimum?  Judged as an
    energy, ``F^2 / 2k``: the largest residual force ``fmax_eV_per_A`` against
    the stiffness ``diagonal_eV_per_A2`` of ``hessian``."""
    fmax = float(fmax_eV_per_A)
    k = float(hessian.get("diagonal_eV_per_A2", 0.0))
    cost = (fmax ** 2 / (2.0 * k) / MEV) if k > 0.0 else None
    bad = cost is not None and cost > cost_limit_meV
    return Verdict(
        "vib.reference_is_stationary",
        Severity.WARN if bad else Severity.PASS,
        "the structure the Hessian expands about is a minimum",
        cost, f"< {cost_limit_meV:g} meV as F^2/2k",
        f"{label}: largest residual force {fmax:.4g} eV/A against a stiffness of "
        f"{k:.4g} eV/A^2, worth "
        + ("unknown" if cost is None else f"{cost:.3g} meV"),
        interpretation=None if not bad else
        "A harmonic free energy expanded about a non-stationary point has a "
        "linear term the harmonic partition function cannot represent. Relax "
        "further before differentiating -- and relax with the same potential, "
        "since a structure minimized for another one is not stationary for "
        "this.",
        blind_to="a structure at a saddle: the residual force is zero there "
                 "too, and only the imaginary modes show it")
