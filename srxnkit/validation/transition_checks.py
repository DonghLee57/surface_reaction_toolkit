"""Is it a minimum, is it a first-order saddle, and is it the right one?

A saddle search reports success when its own force criterion is met, and that
says only that the point is *stationary*.  A minimizer meets the same
criterion on a saddle, a dimer meets it on a second-order saddle it slid onto,
and a band meets it on a path whose maximum is an endpoint.  So every result
here is judged again from evidence the search did not produce:

* the **order** of the stationary point, counted from an independent
  finite-difference vibrational analysis (imaginary modes above a floor);
* the **connection**: the two minima a descent from the saddle reaches, against
  the endpoints the barrier is quoted between;
* the **band's shape**: an interior maximum, and no intermediate minimum that
  would make one barrier two.

The checks are blind to whether a *lower* saddle exists between the same
minima.  No local search can see that; only more searches can.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..numerics.units import MEV
from .verdicts import Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from typing import Any

    from numpy.typing import ArrayLike

__all__ = [
    "FLAT_MODE_MEV",
    "IMAGINARY_FLOOR_MEV",
    "band_has_interior_maximum",
    "band_intermediate_minima",
    "band_start_sound",
    "connects_endpoints",
    "no_flat_direction",
    "refinement_stayed_on_band",
    "saddle_above_ends",
    "search_converged",
    "stationary_order",
]

#: An imaginary mode softer than this is counted as zero rather than as an
#: instability, meV.  Rigid rotations of a molecule in a finite-difference
#: Hessian come out at a few tenths of a meV either side of zero.  A reaction
#: coordinate is usually tens of meV, but not always: the hop of a Au adatom on
#: Al(100) (EMT) has a 4.2 meV imaginary mode, because the moving atom is heavy
#: and the saddle is flat -- so the floor is set low, and every imaginary mode
#: under it is still listed by value.
IMAGINARY_FLOOR_MEV = 1.0

#: a mode below this has no curvature at all, meV: even for a hydrogen atom it
#: is a force constant of 2e-6 eV/A^2, far below that of any soft vibration
FLAT_MODE_MEV = 0.1


def search_converged(method: str, converged: bool, fmax: float, target: float,
                     force_calls: int, reason: str = "",
                     label: str = "search") -> Verdict:
    """Whether a search came down to the force it was asked for."""
    return Verdict(
        "transition.search_converged",
        Severity.PASS if converged else Severity.FAIL,
        "the search met its own convergence criterion", float(fmax),
        f"fmax <= {target:g} eV/A",
        f"{label}: {method}, fmax {fmax:.3g} eV/A after {force_calls} force "
        f"calls" + (f"; stopped: {reason}" if reason else ""),
        interpretation="" if converged else
        "The point is not stationary, so neither its energy nor its modes "
        "describe a saddle or a minimum. A search that lost its negative "
        "curvature fell back into a basin: start closer (from a climbing "
        "image), or push in another direction.",
        blind_to="whether the stationary point is the intended kind -- see "
                 "transition.stationary_order")


def stationary_order(imaginary_meV: ArrayLike, expected: int, label: str = "structure",
                     floor_meV: float = IMAGINARY_FLOOR_MEV) -> Verdict:
    """``expected`` 0 for a minimum, 1 for a transition state."""
    values = sorted((float(v) for v in imaginary_meV), reverse=True)
    counted = [v for v in values if v > floor_meV]
    soft = [v for v in values if v <= floor_meV]
    order = len(counted)
    ok = order == expected
    kind = "minimum" if expected == 0 else "first-order saddle"
    if ok:
        interpretation = ""
    elif expected == 1 and order == 0:
        interpretation = ("No unstable mode: the search ended on a minimum, "
                          "usually because it lost the negative curvature and "
                          "slid back. Its energy is not a barrier.")
    elif expected == 1:
        interpretation = (f"{order} unstable modes: a saddle of order {order}, "
                          "which no thermally activated path crosses. A "
                          "symmetric start is the usual cause; follow the "
                          "second mode down (eigenvector following from this "
                          "point with the reaction mode as hint).")
    else:
        interpretation = ("The structure is a saddle, not a minimum, and a "
                          "harmonic free energy about it is undefined. "
                          "Relax with mode following.")
    return Verdict(
        "transition.stationary_order",
        Severity.PASS if ok else Severity.FAIL,
        f"the stationary point is a {kind}", float(order),
        f"{expected} imaginary mode(s) above {floor_meV:g} meV",
        f"{label}: imaginary modes {[round(v, 2) for v in counted]} meV"
        + (f"; {len(soft)} below the floor counted as zero "
           f"({[round(v, 3) for v in soft]} meV)" if soft else ""),
        interpretation=interpretation,
        blind_to="instabilities the active coordinates cannot express: a "
                 "frozen region, a fixed cell, or a supercell incommensurate "
                 "with the unstable phonon")


def no_flat_direction(energies_meV: ArrayLike, expected_zero: int,
                      label: str = "saddle",
                      flat_meV: float = FLAT_MODE_MEV) -> Verdict:
    """A saddle point is a point: no direction but the ``expected_zero`` rigid
    motions leaves the energy as it is.  ``energies_meV`` -- all modes, the
    imaginary ones negative."""
    flat = sum(abs(float(e)) < flat_meV for e in energies_meV)
    ok = flat <= expected_zero
    return Verdict(
        "transition.no_flat_direction",
        Severity.PASS if ok else Severity.FAIL,
        "the saddle is a point, not part of a ridge", float(flat - expected_zero),
        f"0 modes below {flat_meV:g} meV beyond the {expected_zero} rigid motions",
        f"{label}: {flat} mode(s) below {flat_meV:g} meV, {expected_zero} expected",
        interpretation="" if ok else
        "The energy does not change along a direction that is no rigid motion: "
        "every point of the ridge is as good a saddle, the harmonic rate over it "
        "is undefined, and the point found is the one the search happened to "
        "stop at. If the potential does not depend on that atom or that "
        "direction, freeze it; if the structure as a whole is free to move, "
        "say so with rigid.",
        blind_to="a ridge so nearly flat that the noise of the forces gives it "
                 "a curvature")


#: what a side that is not the end it was meant for is to it, in words
_MISSED = {
    "symmetric": "the {end} state moved by a symmetry of the held atoms",
    "turned": "the {end} state with a group turned, such as a methyl: only atoms at the ends "
              "of its molecules lie elsewhere",
    "same_sites": "the {end} state on other, like sites: the ends lie one more move apart",
    "same_bonds": "bound to the substrate in another way than the {end} state: a minimum "
                  "lies between them, and the path has more than one step",
    "detached": "the molecules of the {end} state with one that has left the substrate: a "
                "shallow well, and its adsorption is a step of its own",
    "undecided": "not to be told from the {end} state by its bonds"}


def _missed_ends(relations: Mapping[str, tuple]) -> str:
    said = [f"{'+' if side == 'plus' else '-'}mode ends in " + _MISSED[relation].format(end=end)
            for side, (relation, end) in relations.items() if relation in _MISSED]
    return ("By its bonds or by symmetry this saddle is of the step asked for, but it "
            "does not join the two structures given; " + "; ".join(said) + ".")


def connects_endpoints(matches: dict | None, label: str = "saddle",
                       endpoints: Iterable[str] = ("initial", "final"), *,
                       step: str | None = None,
                       relations: Mapping[str, tuple] | None = None) -> Verdict:
    """``matches``: ``{"plus": name or None, "minus": name or None}``; ``endpoints``: the
    names of those that were given, both or one.

    ``None`` for the whole mapping means there were no endpoints to compare
    with, which is recorded rather than judged.

    ``step`` and ``relations``, ``{side: (relation, end)}``, are what
    :func:`srxnkit.atoms.end_relations.end_relations` found.  An end counts as reached when
    its side is ``"symmetric"`` to it and the other side is the other end or ``"symmetric"``
    to that: one operation has moved both, so the step and its barrier are the same.  It does
    so however ends are compared, by positions or by bonds, as an operation changes neither
    the energy nor the shape.  Beyond that ``relations`` only word the interpretation.
    """
    if matches is None:
        return Verdict(
            "transition.connects_endpoints", Severity.INFO,
            "the saddle joins the endpoints the barrier is quoted between",
            None, "endpoints supplied",
            f"{label}: no endpoints were given; the two minima the descent "
            "reached are recorded instead",
            blind_to="everything: nothing was compared")
    wanted, sides = set(endpoints), [matches.get("plus"), matches.get("minus")]
    found = wanted & set(sides)
    moved = {side: end for side, (relation, end) in (relations or {}).items()
             if relation == "symmetric"}
    by_symmetry = (bool(moved) and step == "yes"
                   and {end for _, end in relations.values()} == wanted
                   and all(relation in ("same", "symmetric")
                           for relation, _ in relations.values()))
    ok = found == wanted or by_symmetry
    if by_symmetry:
        found = wanted
        interpretation = (
            "Passed by symmetry: one operation of the held atoms lays both ends on the two "
            f"sides, and the {' and the '.join(sorted(moved.values()))} state was reached as "
            "its image. The barrier is that of the step asked for, but the saddle does not "
            "lie between the two structures given: do not join their coordinates.")
    elif ok:
        interpretation = ""
    elif step == "yes" and relations:
        interpretation = _missed_ends(relations)
    elif step == "no" and relations and len(one := {end for _, end in relations.values()}) == 1 \
            and None not in one:
        interpretation = (f"Both sides are the {one.pop()} state, there or on like sites: the "
                          "bonds the step asked for changes stay as they are across this "
                          "saddle, and its energy is not this reaction's barrier.")
    elif not found:
        interpretation = ("Neither side reaches an endpoint: this saddle belongs to a "
                          "different event, and its energy is not this reaction's barrier.")
    elif sides[0] == sides[1]:
        interpretation = (f"Both sides reach the {sides[0]} state: the saddle joins it to "
                          "itself, and its energy is not this reaction's barrier.")
    else:
        interpretation = ("Only one side reaches an endpoint: the path has an intermediate "
                          "minimum, so the process is two steps and this barrier is one of "
                          "them; or that descent stopped before its minimum, or in the same "
                          "state on another site.")
    named = {side: f"an image of {moved[side]}" if by_symmetry and side in moved
             else matches.get(side) or "another minimum" for side in ("plus", "minus")}
    return Verdict(
        "transition.connects_endpoints",
        Severity.PASS if ok else Severity.FAIL,
        "the saddle joins the endpoints the barrier is quoted between",
        float(len(found)),
        "both endpoints, one per side" if len(wanted) > 1 else "the one endpoint given",
        f"{label}: descending +mode reached {named['plus']}, "
        f"-mode reached {named['minus']}",
        interpretation=interpretation,
        blind_to="a lower saddle between the same minima"
                 + ("" if len(wanted) > 1 else "; the minimum on the other side"))


def saddle_above_ends(barriers_eV: dict, label: str = "saddle") -> Verdict:
    """Whether the saddle is above each end: ``{"initial": eV, "final": eV}``, its height over
    each.  Downhill from a saddle nothing is higher, so one below an end does not join it."""
    low = min(barriers_eV, key=barriers_eV.get)
    ok = barriers_eV[low] > -LEVEL_EV
    return Verdict(
        "transition.saddle_above_ends", Severity.PASS if ok else Severity.FAIL,
        "the saddle is higher than both ends", float(barriers_eV[low]), "> 0 eV",
        f"{label}: {', '.join(f'{v:+.3f} eV over the {k}' for k, v in barriers_eV.items())}",
        interpretation="" if ok else
        f"This saddle lies below the {low} minimum and cannot be on the way out of it: the "
        "search ended on another step's saddle. Its height is no barrier.",
        blind_to="a saddle of another step that is higher than both")


def band_has_interior_maximum(energies: ArrayLike, label: str = "band") -> Verdict:
    """Whether the highest image is not an end: otherwise the band has no saddle."""
    peak = max(range(len(energies)), key=lambda i: energies[i])
    ok = 0 < peak < len(energies) - 1
    return Verdict(
        "transition.band_interior_maximum",
        Severity.PASS if ok else Severity.FAIL,
        "the highest image lies between the endpoints", float(peak),
        f"0 < index < {len(energies) - 1}",
        f"{label}: highest of {len(energies)} images is #{peak} at "
        f"{(energies[peak] - energies[0]) / MEV:.1f} meV above the initial state",
        interpretation="" if ok else
        "The energy rises monotonically to an endpoint: either the process "
        "has no barrier on this path or an endpoint is not a minimum. Relax "
        "the endpoints with mode following first.")


def band_resolves_bonds(resolved: bool, bands: int, jumps: Iterable[tuple] = (),
                        rise_eV: float = 0.0, label: str = "band") -> Verdict:
    """Whether the bonds that break and form change gradually beside the top.

    ``bands`` -- how many were run, the first included; ``jumps`` -- the
    intervals of the last one, away from its top, that a bond jumps across;
    ``rise_eV`` -- how far the last top is above the first band's."""
    detail = (f"{label}: {bands} bands, the last one's top {1000 * rise_eV:+.1f} meV from "
              "the first one's")
    if jumps:
        detail += f"; a bond jumps across intervals {list(jumps)}, away from the top"
    return Verdict(
        "transition.band_resolves_bonds",
        Severity.INFO if resolved else Severity.WARN,
        "the bonds that break and form change gradually on both sides of the top",
        float(bands), "one band, or more between the images a bond jumps across", detail,
        interpretation="" if resolved else
        "A bond is whole in one image and gone in the next beside the highest "
        "one, so the saddle is between two images and the top is a lower bound. "
        "Allow more bands, or more images per band.",
        blind_to="a second barrier inside an interval a bond jumps across away "
                 "from the top")


#: closest contact in a band's first images, as a fraction of the two
#: covalent radii, below which two atoms are taken to pass through each other
START_CONTACT_FRACTION = 0.5
#: a bond both endpoints share stretched past this fraction of its longer
#: endpoint length in the first images is taken as torn
START_STRETCH_FRACTION = 1.5
#: and shortened below this fraction of its shorter one, as crushed: a methyl
#: flattened because two of its hydrogens are numbered the other way round
START_SHRINK_FRACTION = 0.75
#: a saddle this little below an end is level with it, eV: what the forces a search
#: stops at leave open
LEVEL_EV = 0.002


def band_start_sound(report: Any, start: str, label: str = "band") -> Verdict:
    """The band's first images keep atoms apart and shared bonds whole.

    ``report`` measures the images
    (:class:`~srxnkit.paths.ligand_motion.ImageReport`): the closest two atoms
    come (``closest``, of their covalent radii), the most a shared bond is
    stretched (``stretch``, of its longer endpoint length) and shortened
    (``squeeze``, of its shorter one), the pair and bonds these belong to, and
    whether every coordinate is ``finite``.  ``start`` names how the images
    were made.
    """
    if not report.finite:
        return Verdict(
            "transition.band_start", Severity.FAIL,
            "the band's first images are finite, keep atoms apart and bonds whole",
            None, "finite coordinates", f"{label}: {start} start has NaN coordinates",
            interpretation="The interpolation divided by a zero distance: two "
            "atoms coincide on the straight line between the endpoints (a half "
            "turn, a flip, or equivalent ligands exchanged). Relabel the final "
            "state or start from images that take the ligands around the metal "
            "(interpolation='fragments').")
    contact, stretch, squeeze = report.closest, report.stretch, report.squeeze
    overlap = contact < START_CONTACT_FRACTION
    torn = stretch > START_STRETCH_FRACTION
    crushed = squeeze < START_SHRINK_FRACTION
    severity = Severity.FAIL if overlap else Severity.WARN if torn or crushed else Severity.PASS
    detail = (f"{label}: {start} start, closest contact "
              f"{contact:.2f} of the covalent radii "
              f"{report.closest_pair}, shared bonds stretched up to "
              f"{stretch:.2f}x {report.stretch_bond or ''}")
    if crushed:
        detail += f", shortened to {squeeze:.2f}x {report.squeeze_bond}"
    return Verdict(
        "transition.band_start", severity,
        "the band's first images are finite, keep atoms apart and bonds whole",
        float(contact) if report.closest_pair else None,
        f"contact >= {START_CONTACT_FRACTION:g}, stretch <= {START_STRETCH_FRACTION:g}, "
        f"shortening >= {START_SHRINK_FRACTION:g}",
        detail,
        interpretation="" if severity is Severity.PASS else
        ("Atoms pass through each other in the starting band: a ligand is "
         "dragged across the metal or the surface." if overlap else
         "A bond both endpoints share is crushed in the starting band: a group "
         "turns inside out, two of its atoms numbered the other way round." if
         not torn else
         "A bond both endpoints share is pulled apart in the starting band: "
         "atoms of different ligands are exchanged, or a ligand is torn on the "
         "way round.") + " A band relaxed from such a start can keep the "
        "detour. Start with interpolation='fragments', and if the endpoints "
        "were numbered separately, relabel the final state "
        "(minimum_energy_path relabels them by default, relabel='auto').")


def band_intermediate_minima(energies: ArrayLike, tolerance_eV: float = 1.0e-3,
                             label: str = "band") -> Verdict:
    """Whether the band dips between its ends by more than ``tolerance_eV``: then it
    is more than one step.
    """
    interior = [i for i in range(1, len(energies) - 1)
                if energies[i] < energies[i - 1] - tolerance_eV
                and energies[i] < energies[i + 1] - tolerance_eV]
    return Verdict(
        "transition.band_intermediate_minima",
        Severity.PASS if not interior else Severity.WARN,
        "the band has a single barrier", float(len(interior)),
        "no interior image lower than both neighbors",
        f"{label}: interior local minima at images {interior}" if interior
        else f"{label}: no interior local minimum",
        interpretation="" if not interior else
        "An intermediate minimum splits the process into elementary steps. "
        "Relax that image to a minimum and run one band per step; a climbing "
        "image finds only the highest saddle.")


def refinement_stayed_on_band(distance_A: float, energy_change_eV: float,
                              tolerance_A: float = 0.3,
                              label: str = "refinement") -> Verdict:
    """Whether the saddle refined from the top image is still the top of that band."""
    ok = distance_A <= tolerance_A
    return Verdict(
        "transition.refinement_on_band",
        Severity.PASS if ok else Severity.WARN,
        "refining the climbing image converged near it", float(distance_A),
        f"largest atom move <= {tolerance_A:g} A",
        f"{label}: refined saddle {distance_A:.3f} A (largest atom) and "
        f"{energy_change_eV / MEV:+.1f} meV from the climbing image",
        interpretation="" if ok else
        "The refinement walked away from the band's saddle and may have "
        "converged on a different one. Check the descent before quoting it.")
