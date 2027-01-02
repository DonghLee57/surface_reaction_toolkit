"""What a path search says in plain numbers: :func:`path_fields` its energies, modes and
checks, :func:`judged` whether it is trusted and why not, :func:`calls_by_part` what it cost,
:func:`sides_of` where its saddle leads.

Every record of a barrier, of a step by itself or of an edge of a network, takes its
``trusted``, ``failure`` and ``failed_checks`` from here, and its force calls.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import molecule_bonds
from ..numerics import minimum_image
from ..validation.verdicts import Severity
from .verify import CM1_PER_MEV

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["FAILURES", "calls_by_part", "counted_calls", "ends_alike", "failed_checks",
           "failure_of", "judged", "path_fields", "sides_of"]

#: why a record is not trusted.  ``needs_saddle``: none was searched for, the barrier is the
#: top of a band.  ``calculator_error``: an exception stopped it.  ``failed_check``: one that has
#: no name of its own here; ``failed_checks`` of the record says which
FAILURES = ("wrong_saddle_order", "disconnected_descent", "barrierless", "steric_overlap",
            "step_limit", "role_violation", "needs_saddle", "same_minimum",
            "other_step", "calculator_error", "failed_check")
#: what a failed check means for the step, the first of those that failed
MEANING = (("transition.stationary_order", "wrong_saddle_order"),
           ("connected_path.saddles_first_order", "wrong_saddle_order"),
           ("transition.connects_endpoints", "disconnected_descent"),
           ("network.refined_ends", "other_step"),
           ("network.role_integrity", "role_violation"),
           ("transition.search_converged", "step_limit"),
           ("transition.band_start", "steric_overlap"))
#: a top no higher than this over the higher end is level with it
SAME_eV = 1e-3
#: atoms nearer than this to where they were have not moved to another minimum
SAME_A = 0.3


def ends_alike(initial: Atoms, final: Atoms) -> bool:
    """Whether two relaxed structures are one minimum, between which there is no step: no atom
    is :data:`SAME_A` from where it was, and the molecules have the same bonds."""
    apart = minimum_image(final.positions - initial.positions, initial.cell[:], initial.pbc)
    return bool(np.linalg.norm(apart, axis=1).max() < SAME_A
                and molecule_bonds(initial) == molecule_bonds(final))


def failed_checks(verdicts: Iterable) -> list[str]:
    """The names of the ``verdicts`` that failed, as objects or as an artifact has them."""
    said = ((v["id"], v["severity"]) if isinstance(v, Mapping) else (v.id, v.severity.name)
            for v in verdicts)
    return sorted({name for name, severity in said
                   if severity in (Severity.FAIL.name, Severity.LAW.name)})


def _failed(path: Mapping) -> list[str]:
    return failed_checks((path.get("guards") or {}).get("verdicts", ()))


def _meaning(failed: Iterable[str]) -> str:
    known = set(failed)
    return next((name for check, name in MEANING if check in known), "failed_check")


def failure_of(path: Mapping) -> str | None:
    """Which of :data:`FAILURES` a path search ended with, ``None`` for a trusted one."""
    if path["trusted"]:
        return None
    ends = (path.get("endpoint_energies_eV") or {}).values()
    top = (path.get("saddle") or {}).get("energy_eV")
    if len(ends) == 2 and top is not None and top - max(ends) < SAME_eV:
        return "barrierless"
    seen = path.get("verification") or {}
    if seen.get("order", 1) != seen.get("expected_order", 1):
        return "wrong_saddle_order"
    return _meaning(_failed(path))


def judged(path: Mapping, ends: Iterable[str] = ()) -> dict:
    """``trusted``, ``failure`` and ``failed_checks`` of a step whose barrier ``path`` gives, a
    path search or a chain of steps; ``ends`` -- the checks its two minima failed before."""
    ends = list(ends)
    failure = _meaning(ends) if ends else failure_of(path)
    return dict(trusted=failure is None, failure=failure,
                failed_checks=sorted({*ends, *_failed(path)}))


def sides_of(path: Mapping) -> dict:
    """``saddle_sides`` of a record: where the saddle a path search found leads, from which a
    refused step can be judged again without a force call; nothing without descents.

    ``step_of_ends`` and ``imaginary_modes`` are the search's, ``None`` where it did not look;
    ``saddle`` and ``mode``, by active atom, are its saddle, or the band's top without
    ``refine``; where a chain of steps or the top of the band gave the barrier, its structure
    is another one.  ``descent`` has for each side what it ``reached``, its ``relation`` to the end it is ``related_to``, ``energy_over_end_eV``,
    ``converged``, ``fmax`` and the ``atoms``."""
    if not path.get("descent"):
        return {}
    found, seen = path["saddle"], path.get("verification") or {}

    def side(run):
        atoms = path["atoms"].copy()
        atoms.positions = run["positions_A"]
        kept = ("reached", "relation", "related_to", "energy_over_end_eV", "converged", "fmax")
        return dict({k: run.get(k) for k in kept}, atoms=atoms)

    return dict(saddle_sides=dict(
        step_of_ends=found.get("step_of_ends"), imaginary_modes=seen.get("order"),
        saddle=path["atoms"].copy(), mode=found.get("mode"),
        descent={name: side(run) for name, run in path["descent"].items()}))


def calls_by_part(path: Mapping) -> dict[str, int]:
    """The force calls of a path search: ``search``, its bands and the saddle, and
    ``verification``, the modes and both descents."""
    band = path.get("band") or {}
    parts = dict(search=[band, *((band.get("resolution") or {}).get("bands") or ()),
                         path["saddle"]],
                 verification=[path.get("verification"), *(path.get("descent") or {}).values()])
    return {name: int(sum((part or {}).get("force_calls") or 0 for part in some))
            for name, some in parts.items()}


def counted_calls(relaxation: int = 0, search: int = 0, verification: int = 0) -> dict:
    """``force_calls`` of a record, those of the search and its verification, and
    ``force_calls_by_part`` with the relaxation of the two ends beside them."""
    return dict(force_calls=int(search + verification), force_calls_by_part=dict(
        relaxation=int(relaxation), search=int(search), verification=int(verification)))


def _wavenumbers(verification: Mapping | None) -> list | None:
    """Every mode in cm^-1, imaginary ones negative; the rigid motions left out."""
    if verification is None:
        return None
    modes = sorted((float(v) for v in verification["mode_energies_meV"]), key=abs)
    return sorted(v * CM1_PER_MEV for v in modes[verification["expected_zero_modes"]:])


def _zero_point_eV(wavenumbers: list) -> float:
    return sum(v for v in wavenumbers if v > 0) / CM1_PER_MEV / 2000.0


def path_fields(path: Mapping, initial: Mapping, final: Mapping) -> dict:
    """What a request takes from :func:`srxnkit.atoms.minimum_energy_path` or
    :func:`~srxnkit.atoms.refine_barrier_with_calculator` and the two relaxed ends
    (:func:`~srxnkit.atoms.relax_to_minimum`), all of one potential.  What was not computed,
    as with ``verify=False``, is ``None``.  The descents connect the ends also when they ended on
    one symmetric copy of both, as the verdict ``transition.connects_endpoints`` decides."""
    waves = [_wavenumbers(run["verification"]) for run in (initial, path, final)]
    known = waves[0] is not None and waves[1] is not None
    sides = [side["reached"] for side in (path["descent"] or {}).values()]
    start, end = initial["atoms"], final["atoms"]
    changed = sorted(molecule_bonds(start) ^ molecule_bonds(end))
    floor = (path["verification"] or {}).get("imaginary_floor_meV")
    judged = [v["severity"] for v in (path.get("guards") or {}).get("verdicts", ())
              if v["id"] == "transition.connects_endpoints"]
    return dict(
        **({} if floor is None else {"imaginary_floor_cm_inv": floor * CM1_PER_MEV}),
        reactant_species=[start.get_chemical_formula()], gas_byproducts=[],
        product_species=[end.get_chemical_formula()],
        E_elec_is_eV=path["endpoint_energies_eV"]["initial"],
        E_elec_ts_eV=path["saddle"]["energy_eV"],
        E_elec_fs_eV=path["endpoint_energies_eV"]["final"],
        dZPE_eV=_zero_point_eV(waves[1]) - _zero_point_eV(waves[0]) if known else None,
        vib_is_cm_inv=waves[0], vib_ts_cm_inv=waves[1], vib_fs_cm_inv=waves[2],
        saddle_fmax_eV_A=path["saddle"]["fmax"],
        connectivity_ok=(judged[-1] == Severity.PASS.name if judged else
                         sorted(map(str, sides)) == ["final", "initial"]),
        endpoint_relaxed=bool(initial["converged"] and final["converged"]),
        changed_bonds=[list(map(int, b)) for b in changed] or None)
