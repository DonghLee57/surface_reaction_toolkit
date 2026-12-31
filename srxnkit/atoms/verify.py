"""The evidence a search result is judged by, gathered independently of it.

Two measurements, neither of which the search itself made:

* a finite-difference **vibrational analysis** at the stationary point, through
  :func:`srxnkit.atoms.vibrations.modes_from_calculator`, which counts the imaginary modes;
* a **descent** from a saddle along its unstable mode, both ways, and a
  comparison of the two minima it reaches with the endpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import bond_graph_mapping, molecule_bonds
from ..numerics.units import MEV, THZ_EV
from ..saddles.curvature import project_rigid_hessian
from ..saddles.following import FollowingSettings, descend_from_saddle
from ..saddles.objective import CountedObjective, RigidProjector
from ..validation import mode_checks as vibration_guards
from ..validation import modes as vib_est
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import GuardReport, Severity, Verdict
from .end_relations import end_relations
from .objective import largest_displacement, zero_modes
from .vibrations import modes_from_calculator

if TYPE_CHECKING:
    from ..saddles.results import SaddleResult
    from .objective import AtomsObjective

__all__ = [
    "CM1_PER_MEV",
    "IDENTITIES",
    "MATCH_TOLERANCE_A",
    "classify_stationary_point",
    "descend_and_match",
    "same_bonds",
    "same_minimum",
]

#: Two relaxed configurations closer than this (largest single-atom distance)
#: are the same minimum.  Two relaxations into one basin agree to ~1e-2 A; two
#: adjacent minima of an atomic hop differ by the hop, ~1 A or more.
MATCH_TOLERANCE_A = 0.2
#: how two minima are told apart: by where the atoms are, or by which are bonded
IDENTITIES = ("positions", "bond_graph")
#: the descent off a saddle stops below this fraction of the force at its first
#: point, ``|curvature| x displacement``: on a shallow saddle a fixed force
#: tolerance is met right where the push leaves it, and nothing is descended
DESCENT_FORCE_FRACTION = 0.2

#: Verdicts :func:`srxnkit.validation.mode_checks.analyze_modes` derives from the
#: modes, and so repeats after a projection; some appear only when they fire.
_MODE_CHECKS = frozenset({
    "vib.mode_count", "vib.active_region", "vib.hessian_symmetry",
    "vib.frozen_coupling", "vib.translational_invariance",
    "vib.numerical_zero_modes", "vib.imaginary_modes", "vib.zero_modes",
    "vib.partial_against_full"})

#: 1 meV in cm^-1.
CM1_PER_MEV = 8.065543937


def classify_stationary_point(objective: AtomsObjective, x: np.ndarray, *,
                              expected_order: int, rigid: str, delta_A: float = 0.01,
                              floor_meV: float = transition_guards.IMAGINARY_FLOOR_MEV,
                              label: str = "structure") -> dict:
    """Count the imaginary modes at ``x`` and judge them against ``expected_order``.

    The vibration guard's own ``vib.imaginary_modes`` fails any imaginary mode, which is
    right for a minimum.  For a saddle it is not asked, and
    ``transition.stationary_order`` alone judges the count.
    """
    # the frozen atoms keep their FixAtoms, so the residual force the vibration
    # guard judges is the one on the atoms that were free to relax
    atoms = objective.structure(x)
    atoms.calc = objective.atoms.calc
    expected_zero = zero_modes(atoms, objective.active, rigid)
    got = modes_from_calculator(atoms, active=objective.active.tolist(),
                                delta_A=delta_A, expected_zero_modes=expected_zero,
                                label=label, expected_order=expected_order)
    modes, verdicts = got["modes"], list(got["report"].verdicts)
    if rigid != "none":
        # Eckart projection, then the mode checks again on what is left; the
        # checks that do not look at modes (residual force, symmetry
        # reconstruction) are kept from the first pass
        raw = modes
        hessian = dict(got["hessian"])
        hessian["hessian_eV_per_A2"] = project_rigid_hessian(
            got["hessian"]["hessian_eV_per_A2"],
            atoms.get_positions()[objective.active], raw.masses_amu, rigid)
        modes = vib_est.modes_from_hessian(hessian["hessian_eV_per_A2"],
                                           raw.masses_amu, raw.plan, hessian)
        projected = vibration_guards.analyze_modes(
            modes, label, expected_zero_modes=expected_zero, expected_order=expected_order)
        verdicts = [v for v in verdicts if v.id not in _MODE_CHECKS] + projected.verdicts
        verdicts.append(Verdict(
            "transition.rigid_projection", Severity.INFO,
            "rigid-body motion is projected out of the Hessian",
            float(expected_zero), f"{expected_zero} rigid motions ({rigid})",
            f"{label}: before projection the {expected_zero} softest modes "
            f"were {np.round(np.sort(raw.energies('meV'))[:expected_zero], 3).tolist()}"
            " meV (negative = imaginary)",
            interpretation="Away from an exact stationary point the Hessian of "
                           "a rotationally invariant energy is not rotation "
                           "invariant, so free rotations come out at a few meV "
                           "with either sign. Projecting them in mass-weighted "
                           "coordinates (Eckart) leaves them at zero.",
            blind_to="a structure that is not free to rotate, where the "
                     "projection would remove a real mode: rigid is chosen "
                     "from the boundary conditions, or given"))
    imaginary = np.sort(modes.imaginary_energies_eV / MEV)[::-1]
    report = GuardReport(f"{label} stationary point")
    report.extend(verdicts)
    report.add(transition_guards.stationary_order(imaginary, expected_order,
                                                  label, floor_meV))
    if expected_order == 1:
        report.add(transition_guards.no_flat_direction(
            modes.energies("meV"), expected_zero, label))
    order = int(np.count_nonzero(imaginary > floor_meV))
    top = float(imaginary[0]) if imaginary.size else None
    return dict(
        order=order, expected_order=expected_order,
        imaginary_meV=[float(v) for v in imaginary],
        imaginary_floor_meV=floor_meV,
        imaginary_frequency_THz=None if top is None else top * MEV / THZ_EV,
        imaginary_wavenumber_cm1=None if top is None else top * CM1_PER_MEV,
        mode_energies_meV=[float(v) for v in modes.energies("meV")],
        expected_zero_modes=expected_zero, delta_A=delta_A,
        force_calls=int(got["force_evaluations"]),
        report=report, modes=modes)


def same_bonds(objective: AtomsObjective) -> Callable:
    """``same(a, b)``: whether two sets of bonded pairs of ``objective``'s
    structure are one state -- the same pairs, or the same bonds on exchanged
    active atoms of one element
    (:func:`~srxnkit.graphs.bonds.bond_graph_mapping`). Atoms outside
    ``objective.active`` keep their labels, so a slab's frozen layers pin the
    surface: an adsorbate on another, equivalent site stays another state."""
    symbols = objective.atoms.get_chemical_symbols()
    fixed = sorted(set(range(len(symbols))) - {int(i) for i in objective.active})

    def same(a, b):
        return a == b or bond_graph_mapping(symbols, a, symbols, b,
                                            fixed=fixed) is not None
    return same


def same_minimum(objective: AtomsObjective, identity: str, rigid: str) -> Callable:
    """``same(x, atoms)``: whether active coordinates ``x`` and the structure
    ``atoms`` are the same minimum.

    ``"positions"``: the largest atom displacement (after rotating a free
    molecule onto the other) is at most ``MATCH_TOLERANCE_A``. Conformers and
    fragment orientations count as different minima.
    ``"bond_graph"``: the same bonds
    (:func:`~srxnkit.graphs.bonds.molecule_bonds`), on the same atoms or
    on exchanged active atoms of one element (:func:`same_bonds`).
    Conformers, rotamers and the orientation of the fragments of a complex
    count as one minimum: the state a reaction step leaves, rather than the
    point it reaches. So do the product an equivalent hydrogen makes and a
    group moved onto an equivalent atom: a saddle between two such minima (a
    degenerate rearrangement) descends to one minimum both ways. Two minima with the same bonds and different energies
    are then one state, so the barrier of a step is measured from whichever
    member was found first.
    """
    if identity not in IDENTITIES:
        raise ValueError(f"identity must be one of {IDENTITIES}")
    if identity == "bond_graph":
        match = same_bonds(objective)

        def same(x, atoms):
            return match(molecule_bonds(objective.structure(x)), molecule_bonds(atoms))
        return same

    def same(x, atoms):
        return largest_displacement(
            atoms.get_positions()[objective.active], np.asarray(x).reshape(-1, 3),
            objective.atoms.cell, objective.atoms.pbc,
            align=rigid == "all") <= MATCH_TOLERANCE_A
    return same


def descend_and_match(objective: AtomsObjective, saddle: SaddleResult, *, rigid: str,
                      endpoints: dict | None, displacement_A: float = 0.1,
                      fmax: float = 0.01, max_steps: int = 5000,
                      true_minima: bool = True, identity: str = "positions",
                      endpoint_energies: dict | None = None,
                      settings: FollowingSettings | None = None) -> dict:
    """Relax off ``saddle`` both ways and name the minima that were reached.

    ``endpoints`` maps ``"initial"``/``"final"`` to atoms objects; a side that
    reaches neither is ``None``, and one that is the same as both, by their bonds, is
    named after the nearer; ``identity`` is how a side is compared with
    them (:func:`same_minimum`).  ``fmax`` is tightened to
    ``DESCENT_FORCE_FRACTION`` of the force a push of ``displacement_A`` meets
    on the saddle's curvature, so a shallow saddle -- an adatom's hop of a few
    meV -- is descended rather than declared a minimum where it starts.
    ``true_minima`` tests the lowest curvature where each side stops and
    leaves any negative one (:func:`~srxnkit.saddles.descend_from_saddle`),
    so a descent that kept a mirror plane of the saddle does not end on a
    stationary point of the torsion out of it.

    With both ends given each side also has its ``relation`` to the end it is
    ``related_to``, and ``step`` says whether the reaction of the ends happens between the
    sides (:func:`~.end_relations.end_relations`); neither changes what is ``reached``, but
    the verdict passes for ends that one symmetry operation has moved.
    ``endpoint_energies`` gives each side its energy over that end.
    ``settings``, in place of ``fmax`` and ``max_steps``, says how each side goes down and
    how its lowest curvature is found.
    """
    settings = settings or FollowingSettings(fmax=fmax, max_relax_steps=max_steps)
    fmax = settings.fmax
    same = same_minimum(objective, identity, rigid)
    curvature = abs(float(getattr(saddle, "curvature_eV_A2", float("nan"))))
    if np.isfinite(curvature) and curvature > 0.0:
        fmax = min(fmax, DESCENT_FORCE_FRACTION * curvature * displacement_A)
    settings = replace(settings, fmax=fmax)
    counted = CountedObjective(objective, RigidProjector(rigid))
    sides = descend_from_saddle(counted, saddle.x, saddle.mode,
                                displacement_A=displacement_A, fmax=fmax,
                                max_steps=settings.max_relax_steps,
                                max_step=settings.max_step, rigid=rigid,
                                optimizer=settings.optimizer,
                                true_minima=settings if true_minima else None)
    matches = None
    if endpoints:
        matches = {}
        for side, result in sides.items():
            alike = [name for name, atoms in endpoints.items() if same(result.x, atoms)]
            # ends with the same bonds, as of an atom that hops, differ in where the atoms are
            matches[side] = alike[0] if len(alike) == 1 else min(
                alike, key=lambda name: largest_displacement(
                    endpoints[name].get_positions()[objective.active],
                    np.asarray(result.x).reshape(-1, 3), objective.atoms.cell,
                    objective.atoms.pbc, align=rigid == "all"), default=None)
    record = {side: dict(energy_eV=result.energy_eV, fmax=result.fmax,
                         converged=result.converged, force_calls=result.force_calls,
                         barrier_eV=saddle.energy_eV - result.energy_eV,
                         descent_fmax=fmax, escaped_saddles=result.escaped_saddles,
                         reached=None if matches is None else matches[side],
                         positions_A=objective.positions(result.x).tolist())
              for side, result in sides.items()}
    if endpoints and set(endpoints) == {"initial", "final"}:
        found = end_relations(
            endpoints, {side: objective.structure(r.x) for side, r in sides.items()}, matches,
            objective.active, tolerance_A=MATCH_TOLERANCE_A, by_bonds=identity == "bond_graph")
        step = found["step"] if all(r.converged for r in sides.values()) else "undecided"
        for side, said in found["sides"].items():
            energy = (endpoint_energies or {}).get(said["to"])
            record[side].update(
                relation=said["relation"], related_to=said["to"],
                energy_over_end_eV=None if energy is None
                else record[side]["energy_eV"] - energy)
    else:
        found = step = None
    verdict = transition_guards.connects_endpoints(
        matches, endpoints=endpoints or (), step=step,
        relations=None if found is None else
        {side: (said["relation"], said["to"]) for side, said in found["sides"].items()})
    return dict(sides=record, results=sides, matches=matches, step=step, verdict=verdict)
