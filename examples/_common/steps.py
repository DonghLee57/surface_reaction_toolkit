"""One step between two given ends, computed and checked: a band with a fast potential, the
saddle and the modes of all three states with an accurate one."""

from __future__ import annotations

import time
from pathlib import Path

from ase import Atoms
from ase.io import read, write

from srxnkit.atoms import (
    load_umlip,
    minimum_energy_path,
    path_fields,
    refine_barrier_with_calculator,
    relax_to_minimum,
)
from srxnkit.export.msdep_handoff import step_record
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.paths import NEBSettings
from srxnkit.saddles import EigenvectorFollowingSettings, FollowingSettings

FAST, FINE = "sevennet:7net-nano", "sevennet:7net-omni"
#: the training set of molecules at wB97M-V, for the potential that has several
MODAL = {FINE: "omol25_high"}


def calculator(spec: str, threads: int):
    """The potential ``spec`` on ``threads`` threads."""
    if spec != "emt":
        import torch
        torch.set_num_threads(threads)
    options = {"modal": MODAL[spec]} if spec in MODAL else {}
    return load_umlip(spec, device="cpu", **options)


def level_of_theory(spec: str) -> str:
    """The potential and its task."""
    return f"{spec} ({MODAL[spec]})" if spec in MODAL else spec


def without_false_saddle(request: dict, folder: Path) -> dict:
    """``request`` without its saddle where that is none of this step: the two ends relaxed
    to the same bonds, so that nothing lies between them, or it lies below one of them.  An
    energy left in the file would read as a barrier."""
    name = request["step_id"]
    ends = [Path(folder) / f"{name}_{state}.extxyz" for state in ("reactant", "product")]
    drop = ("E_elec_ts_eV", "vib_ts_cm_inv", "ts_xyz_path", "dZPE_eV", "saddle_fmax_eV_A",
            "connectivity_ok", "changed_bonds")
    if all(f.is_file() for f in ends):
        before, after = (molecule_bonds(read(f)) for f in ends)
        if before == after:
            # what is left is the product: the reactant is no minimum of this potential
            kept = {k: v for k, v in request.items()
                    if k not in (*drop, "E_elec_is_eV", "vib_is_cm_inv", "reactant_xyz")}
            return dict(kept, endpoint_relaxed=False, not_computed_reason=(
                "no barrier: the reactant of the fast potential relaxes to the bonds of the "
                "product with the accurate one, so there is no saddle"))
    energies = [request.get(f"E_elec_{k}_eV") for k in ("is", "ts", "fs")]
    if None in energies or energies[1] > max(energies[0], energies[2]):
        return request
    return dict({k: v for k, v in request.items() if k not in drop}, not_computed_reason=(
        f"the search for the saddle ended {max(energies[0], energies[2]) - energies[1]:.2f} eV "
        "below a minimum: no saddle of this step was found"))


def computed_step(initial: Atoms, final: Atoms, named: dict, folder: Path, *,
                  fast: str = FAST, fine: str = FINE, threads: int = 3) -> tuple:
    """``(request, record, more)``: the step as a hand-off file asks for it, what the file
    says of it, and the comparison of the two potentials.  ``named`` has the names of the
    step; its structures go to ``folder``.  A step that cannot be computed is one that did
    not converge, with the error as its reason."""
    began, name, folder = time.perf_counter(), named["step_id"], Path(folder)
    named = dict(named, level_of_theory=level_of_theory(fine))
    search = EigenvectorFollowingSettings(fmax=0.03)
    relax = FollowingSettings(fmax=0.02)
    try:
        quick = calculator(fast, threads)
        initial, final = (relax_to_minimum(a, quick.calculator, settings=relax,
                                           verify=False)["atoms"] for a in (initial, final))
        band = minimum_energy_path(
            initial, final, quick.calculator, identity="bond_graph", relabel=False, tag=name,
            settings=NEBSettings(n_images=9, fmax=0.05, max_steps=600), refine="eigenvector",
            refine_settings=search)
        accurate = calculator(fine, threads)
        if band["saddle"]["energy_eV"] <= max(band["endpoint_energies_eV"].values()):
            # nothing to refine: the two minima are what there is to know
            ends = [relax_to_minimum(a, accurate.calculator, settings=relax)
                    for a in (initial, final)]
            request = dict(named, E_elec_is_eV=ends[0]["energy_eV"],
                           E_elec_fs_eV=ends[1]["energy_eV"],
                           endpoint_relaxed=all(e["converged"] for e in ends),
                           not_computed_reason="no saddle above both minima on the band of the "
                                               "fast potential: downhill, or not converged")
            for state, end in zip(("reactant", "product"), ends):
                write(folder / f"{name}_{state}.extxyz", end["atoms"], format="extxyz")
            request = without_false_saddle(request, folder)
            return request, step_record(request, folder), dict(
                wall_time_s=round(time.perf_counter() - began, 1))
        path = refine_barrier_with_calculator(
            band, accurate, fast_calculator=quick, identity="bond_graph", settings=search,
            tag=name, relax_settings=relax)
        ends = [relax_to_minimum(path["images"][n], accurate.calculator, settings=relax)
                for n in (0, -1)]
        for state, atoms in (("reactant", ends[0]["atoms"]), ("ts", path["atoms"]),
                             ("product", ends[1]["atoms"])):
            write(folder / f"{name}_{state}.extxyz", atoms, format="extxyz")
        request = {**path_fields(path, *ends), **named,
                   "reactant_xyz": f"{name}_reactant.extxyz", "ts_xyz_path": f"{name}_ts.extxyz"}
        request = without_false_saddle(request, folder)
        more = dict(comparison=path["comparison"], potential=accurate.provenance)
    except (RuntimeError, ValueError, ArithmeticError) as error:
        reason = " ".join(str(error).split())
        request = dict(named, not_computed_reason=f"{type(error).__name__}: {reason}"[:600])
        more = {}
    more["wall_time_s"] = round(time.perf_counter() - began, 1)
    return request, step_record(request, folder), more
