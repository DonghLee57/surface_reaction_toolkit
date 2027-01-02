"""What a path search says in plain numbers: :func:`path_fields` its energies, modes and
checks, :func:`failure_of` why it is not trusted."""

from __future__ import annotations

from collections.abc import Mapping

from ..graphs.bonds import molecule_bonds
from ..validation.verdicts import Severity
from .verify import CM1_PER_MEV

__all__ = ["FAILURES", "failure_of", "path_fields"]

#: why a record is not trusted; ``needs_saddle`` is only in stores from before approaches were searched
FAILURES = ("wrong_saddle_order", "disconnected_descent", "barrierless", "steric_overlap",
            "step_limit", "role_violation", "needs_saddle", "same_minimum",
            "other_step")


def failure_of(path: Mapping) -> str | None:
    """Which of :data:`FAILURES` a path search ended with, ``None`` for a trusted one."""
    if path["trusted"]:
        return None
    seen = path.get("verification") or {}
    if seen.get("order", 1) != seen.get("expected_order", 1):
        return "wrong_saddle_order"
    sides = [side["reached"] for side in (path.get("descent") or {}).values()]
    if sides and sorted(map(str, sides)) != ["final", "initial"]:
        return "disconnected_descent"
    return "step_limit"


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
