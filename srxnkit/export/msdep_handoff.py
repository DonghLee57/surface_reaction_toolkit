"""One file that hands computed surface steps and the room of surface species to ``msdep``.

A *request* names the steps and the species, with the files and the numbers already
computed.  :func:`build_handoff` adds what only the structures and the bond graphs say:
the number of imaginary modes, whether each barrier passes its checks, how many equivalent
ways a step has, and the room each species takes.  Nothing is computed with a potential,
and nothing is filled in: a number that was not given stays ``None``, and its step does
not converge.

    python -m srxnkit.export.msdep_handoff request.json -o handoff.json

A step is **converged** when all of these hold: energies and wavenumbers of the three
states are there, the transition state has one imaginary mode, its largest force is at
most :data:`MAX_SADDLE_FORCE_EV_A`, both descents from it reach the two minima, those are
relaxed, and the barrier back is above :data:`MIN_REVERSE_EV`.

The steps are listed twice, as ``reactions`` and under their older name ``steps``, and the
room of the species as ``steric_primitives``, by name, and as the list ``species_sterics``:
readers of either are served, and :func:`validate_handoff` holds the two together.

Times, temperatures and pressures do not enter; what is made of these numbers is for the
reader of the file.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from itertools import combinations
from math import prod
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from ..atoms.verify import CM1_PER_MEV
from ..graphs.bonds import bond_graph_isomorphisms, bonded_neighbors, molecule_bonds
from ..graphs.identity import refined_colors
from ..numerics import ordered_pairs
from ..surfaces.steric_fit import Body
from ..surfaces.sterics import (
    adsorption_footprint,
    approach_solid_angle,
    buried_volume,
    pairwise_exclusion_radius,
)
from ..validation.verdicts import Severity, Verdict

__all__ = ["CHANNELS", "MECHANISMS", "SCHEMA_VERSION", "STEP_FIELDS", "build_handoff",
           "mechanism_fields", "path_degeneracy", "path_fields", "species_room", "step_record", "validate_handoff", "write_handoff"]

SCHEMA_VERSION = "srxnkit-msdep-handoff/1.0"
CHANNELS = ("a_exchange", "b_clean", "decomp", "impurity_burn", "adsorption",
            "desorption", "diffusion")
#: ``other`` is for a mechanism without a name here; ``mechanism_detail`` then says which
MECHANISMS = ("protonolysis", "beta_h_imine", "gamma_h_alkene", "alpha_h_carbide",
              "metallaziridine", "cn_co_cleavage", "homolysis", "tfmc_discovered", "other")
IMPURITY_ELEMENTS = ("C", "N", "H", "Cl")
#: wavenumbers below minus this are imaginary modes, above it noise of soft motions, unless the step gives
#: ``imaginary_floor_cm_inv``, the floor its saddle was verified with: a heavy atom hops with a softer one
IMAGINARY_CM_INV = 50.0
MAX_SADDLE_FORCE_EV_A = 0.05
MIN_REVERSE_EV = 0.05
#: given for a step between sites, or one that has no saddle; a step without them has no such key
SITE_FIELDS = ("barrierless", "origin_site", "target_site", "jump_vector_A")

_TEXT = ("step_id", "channel", "mechanism_tag", "level_of_theory", "provenance")
_LISTS = ("reactant_species", "product_species", "gas_byproducts")
_NUMBERS = ("E_elec_is_eV", "E_elec_ts_eV", "E_elec_fs_eV", "dZPE_eV")
_VIBRATIONS = ("vib_is_cm_inv", "vib_ts_cm_inv", "vib_fs_cm_inv")
#: every field of a step record
STEP_FIELDS = (*_TEXT, "mechanism_detail", *_LISTS, "surface_bond_state", "impurity_atoms", *_NUMBERS,
               "Ea_fwd_eV", "Ea_rev_eV", *_VIBRATIONS, "n_imag_ts", "degeneracy_sigma",
               "ts_xyz_path", "verdict", "converged")
#: what a file says of the system as a whole; ``None`` where a request left it out
HEADER = ("system", "precursor", "reactant", "surface_model", "level_of_theory", "provenance")


def mechanism_fields(name: str) -> dict:
    """``mechanism_tag`` and ``mechanism_detail`` of a mechanism of any name, such as that of
    a reaction family: the tag is ``other`` for one that is not in :data:`MECHANISMS`."""
    return dict(mechanism_tag=name if name in MECHANISMS else "other", mechanism_detail=name)


def path_degeneracy(reactant: Atoms, changed_bonds: Iterable) -> int:
    """The number of equivalent ways of a step: the distinct images of the bonds it breaks
    or makes under the automorphisms of the reactant's bond graph.

    ``changed_bonds`` -- pairs of atom numbers of the reactant.  Only the labels that a
    bond graph cannot tell apart are counted; which side of a molecule is free is not seen.
    """
    pairs = sorted(ordered_pairs(changed_bonds))
    if not pairs:
        raise ValueError("no changed bond")
    symbols = reactant.get_chemical_symbols()
    bonds = molecule_bonds(reactant)
    neighbors = bonded_neighbors(range(len(symbols)), bonds)

    def marked(chosen: list) -> list:
        return [sym + "".join(f"#{k}" for k, pair in enumerate(chosen) if i in pair)
                for i, sym in enumerate(symbols)]

    def exists(chosen: list) -> bool:
        """An automorphism that carries the first ``len(chosen)`` changed bonds onto ``chosen``."""
        maps = bond_graph_isomorphisms(marked(pairs[: len(chosen)]), bonds, marked(chosen), bonds)
        return next(maps, None) is not None

    def images_of_next(held: list) -> int:
        """The images of the bond after ``held`` under the automorphisms that keep those."""
        color = refined_colors(dict(enumerate(marked(held))), neighbors)
        i, j = pairs[len(held)]
        wanted, bonded = {color[i], color[j]}, (i, j) in bonds
        return sum({color[k], color[m]} == wanted and ((k, m) in bonds) == bonded
                   and exists([*held, (k, m)])
                   for k, m in (bonds if bonded else combinations(range(len(symbols)), 2)))

    def onto_themselves(chosen: list) -> int:
        """The orders of the changed bonds, begun with ``chosen``, that automorphisms give."""
        if len(chosen) == len(pairs):
            return 1
        return sum(onto_themselves([*chosen, pair]) for pair in pairs
                   if pair not in chosen
                   and ([*chosen, pair] == pairs[: len(chosen) + 1] or exists([*chosen, pair])))

    # the group has a factorial number of members (every methyl permutes) and the images are many: they are
    # counted, not listed.  In a given order they are the product of the images of each bond while the ones
    # before it are held (orbit and stabilizer), and each set of bonds comes in as many orders as the first
    ways = prod(images_of_next(pairs[:k]) for k in range(len(pairs))) // onto_themselves([])
    if ways > 1000:
        raise ValueError("more than 1000 equivalent ways: give the bonds that change")
    return ways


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


def _check(name: str, ok: bool, summary: str, value=None, expected: str = "") -> Verdict:
    return Verdict(f"handoff.{name}", Severity.PASS if ok else Severity.FAIL, summary,
                   None if value is None else float(value), expected)


def _path_checks(given: dict, out: dict, barrierless: bool) -> list:
    """The checks of the way between the two states; one without a barrier has no saddle."""
    relaxed = _check("endpoint_relaxed", given.get("endpoint_relaxed") is True,
                     "the minima are relaxed")
    if barrierless:
        return [relaxed, _check("no_saddle", out["vib_ts_cm_inv"] is None,
                                "a step without a barrier has no saddle")]
    force, back = given.get("saddle_fmax_eV_A"), out["Ea_rev_eV"]
    # a hop between sites is often this shallow; the bound is for products that fall back
    least = 0.0 if out["channel"] == "diffusion" else MIN_REVERSE_EV
    return [_check("saddle_force", force is not None and force <= MAX_SADDLE_FORCE_EV_A,
                   "largest force at the saddle", force, f"<= {MAX_SADDLE_FORCE_EV_A}"),
            _check("connectivity_ok", given.get("connectivity_ok") is True,
                   "both descents reach the two minima"), relaxed,
            _check("reverse_barrier", back is not None and back > least, "barrier back", back,
                   f"> {least}")]


def step_record(given: dict, base: str | Path = ".") -> dict:
    """The record of one step from its request; ``base`` -- the folder of its files."""
    for name in _TEXT:
        if not given.get(name):
            raise ValueError(f"a step needs {name}")
    if given["channel"] not in CHANNELS:
        raise ValueError(f"channel is one of {CHANNELS}, not {given['channel']!r}")
    if given["mechanism_tag"] not in MECHANISMS:
        raise ValueError(f"mechanism_tag is one of {MECHANISMS}, not {given['mechanism_tag']!r}; "
                         "mechanism_fields gives it for any name")
    out = {name: given.get(name) for name in STEP_FIELDS}
    out.update({name: given[name] for name in SITE_FIELDS if given.get(name) is not None})
    barrierless = out.get("barrierless") is True
    out["ts_xyz_path"] = given.get("ts_xyz_path") or given.get("ts_xyz")
    for name in _LISTS:
        out[name] = list(given.get(name) or [])
    impurity = given.get("impurity_atoms") or {}
    out["impurity_atoms"] = {e: int(impurity.get(e, 0)) for e in IMPURITY_ELEMENTS}

    if barrierless and None not in (out["E_elec_is_eV"], out["E_elec_fs_eV"]):
        # the highest point of the way is its higher end
        out["E_elec_ts_eV"] = max(out["E_elec_is_eV"], out["E_elec_fs_eV"])
    energy = [out[n] for n in _NUMBERS[:3]]
    out["Ea_fwd_eV"] = None if None in energy[:2] else energy[1] - energy[0]
    out["Ea_rev_eV"] = None if None in energy[1:] else energy[1] - energy[2]
    ts = out["vib_ts_cm_inv"]
    out["n_imag_ts"] = None if ts is None else int(sum(
        v < -given.get("imaginary_floor_cm_inv", IMAGINARY_CM_INV) for v in ts))

    waves = ("vib_is_cm_inv", "vib_fs_cm_inv") if barrierless else _VIBRATIONS
    computed = None not in energy and all(out[n] is not None for n in (*waves, "dZPE_eV"))
    checks = [_check("data", computed, "energies and wavenumbers of the states"
                     if computed else given.get("not_computed_reason") or "data are missing")]
    if out["n_imag_ts"] is not None:
        checks.append(_check("n_imag", out["n_imag_ts"] == 1, "imaginary modes of the saddle",
                             out["n_imag_ts"], "1"))
    checks += _path_checks(given, out, barrierless)
    converged = all(v.severity is Severity.PASS for v in checks)
    out["verdict"] = {
        "converged": converged,
        "status": ("passed" if converged else
                   "not_computed" if out["E_elec_ts_eV"] is None else "failed"),
        "checks": [{"id": v.id, "passed": v.severity is Severity.PASS, "summary": v.summary,
                    "value": v.value, "expected": v.expected} for v in checks]}
    out["converged"] = converged
    changed = given.get("changed_bonds")
    if given.get("degeneracy_sigma") is not None:     # counted by who made the step, as for a hop
        out["degeneracy_sigma"] = int(given["degeneracy_sigma"])
    elif changed and given.get("reactant_xyz"):
        out["degeneracy_sigma"] = path_degeneracy(read(Path(base) / given["reactant_xyz"]),
                                                  changed)
    else:
        out["degeneracy_sigma"] = None
    return out


def species_room(name: str, atoms: Atoms, binding: int = 0, *, n_orientations: int = 500,
                 seed: int = 0) -> dict:
    """How much room a surface species takes, held by atom ``binding`` with the rest of it
    away from the surface.

    ``R_eff_A`` -- :func:`~srxnkit.surfaces.sterics.pairwise_exclusion_radius` of two of
    them; ``V_bur_pct`` -- the buried volume about the binding atom; ``footprint_nm2`` --
    the shadow on the surface; ``open_solid_angle_sr`` -- the directions of the upper half
    space from which a probe reaches the binding atom past the species itself.
    """
    body = Body.of(atoms, binding)
    standing = Atoms(body.symbols, body.x)
    # a species of one atom hides nothing of itself and buries nothing about itself
    radius = pairwise_exclusion_radius(atoms, binding_a=binding,
                                       n_orientations=n_orientations, seed=seed)
    cone = approach_solid_angle(standing, int(binding))
    return {"name": name, "n_atoms": len(atoms),
            "formula": atoms.get_chemical_formula(),
            "R_eff_A": float(radius.effective_radius_A),
            "V_bur_pct": float(buried_volume(standing, int(binding)).percent_buried),
            "footprint_nm2": float(
                adsorption_footprint(atoms, binding).projected_area_A2) / 100.0,
            "open_solid_angle_sr": float(cone.open_solid_angle_sr)}


def build_handoff(request: dict, base: str | Path = ".") -> dict:
    """The hand-off of a request: ``system``, ``level_of_theory``, ``provenance``,
    ``steps`` and ``species``, and if given ``precursor``, ``reactant`` and
    ``surface_model``; files are looked for under ``base``."""
    base = Path(base)
    steps = [step_record({"level_of_theory": request.get("level_of_theory"), **s}, base)
             for s in request["steps"]]
    species = []
    for one in request.get("species", ()):
        atoms = read(base / one["xyz"])
        if one.get("atoms") is not None:
            atoms = atoms[[int(i) for i in one["atoms"]]]
        species.append(species_room(one["name"], atoms, int(one.get("binding", 0))))
    for name in ("system", "level_of_theory", "provenance"):
        if not request.get(name):
            raise ValueError(f"a request needs {name}")
    out = {"schema_version": SCHEMA_VERSION, **{name: request.get(name) for name in HEADER},
           "steric_primitives": {one["name"]: one for one in species}, "reactions": steps,
           "steps": steps, "species_sterics": species}
    problems = validate_handoff(out)
    if problems:
        raise ValueError("; ".join(problems))
    return out


def validate_handoff(handoff: dict) -> list:
    """What is wrong with a hand-off, as sentences; empty when nothing is."""
    out = []
    if handoff.get("schema_version") != SCHEMA_VERSION:
        out.append(f"schema_version is not {SCHEMA_VERSION}")
    for name in (*HEADER, "steric_primitives", "reactions", "steps", "species_sterics"):
        if name not in handoff:
            out.append(f"{name} is missing")
    if handoff.get("steps") != handoff.get("reactions"):
        out.append("steps and reactions differ")
    if handoff.get("species_sterics") != list((handoff.get("steric_primitives") or {}).values()):
        out.append("species_sterics and steric_primitives differ")
    seen = set()
    for step in handoff.get("reactions", ()):
        key = step.get("step_id")
        missing = [n for n in STEP_FIELDS if n not in step]
        if missing:
            out.append(f"{key}: missing {', '.join(missing)}")
            continue
        if key in seen:
            out.append(f"{key}: two steps of one name")
        seen.add(key)
        if step["channel"] not in CHANNELS:
            out.append(f"{key}: unknown channel {step['channel']!r}")
        if step["mechanism_tag"] not in MECHANISMS:
            out.append(f"{key}: unknown mechanism {step['mechanism_tag']!r}")
        if step["converged"] is not step["verdict"]["converged"]:
            out.append(f"{key}: converged is not what its verdict says")
        if step["converged"] and not all(c["passed"] for c in step["verdict"]["checks"]):
            out.append(f"{key}: converged with a check that failed")
        if step["verdict"]["converged"]:
            if step["n_imag_ts"] != (None if step.get("barrierless") else 1):
                out.append(f"{key}: converged with n_imag_ts {step['n_imag_ts']}")
            if not all(isinstance(step[n], (int, float)) and np.isfinite(step[n])
                       for n in (*_NUMBERS, "Ea_fwd_eV", "Ea_rev_eV")):
                out.append(f"{key}: converged without its numbers")
            elif abs(step["Ea_fwd_eV"] - step["Ea_rev_eV"]
                     - step["E_elec_fs_eV"] + step["E_elec_is_eV"]) > 1e-6:
                out.append(f"{key}: the two barriers do not differ by the reaction energy")
        ways = step["degeneracy_sigma"]
        if ways is not None and (not isinstance(ways, int) or ways < 1):
            out.append(f"{key}: degeneracy_sigma {ways!r} is not a positive number")
        out += [f"{key}: a diffusion step needs {name}" for name in SITE_FIELDS[1:]
                if step["channel"] == "diffusion" and step.get(name) is None]
    return out


def write_handoff(request_path: str | Path, out_path: str | Path,
                  base: str | Path | None = None) -> dict:
    """Read a request, write its hand-off; ``base`` defaults to the request's folder."""
    request_path = Path(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    handoff = build_handoff(request, request_path.parent if base is None else base)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(handoff, indent=1, allow_nan=False), encoding="utf-8")
    return handoff


def main(argv: list | None = None) -> None:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request")
    parser.add_argument("-o", "--out", required=True)
    parser.add_argument("--base", help="folder the files of the request are relative to")
    args = parser.parse_args(argv)
    handoff = write_handoff(args.request, args.out, args.base)
    done = sum(s["converged"] for s in handoff["reactions"])
    print(f"{Path(args.out).resolve()}: {done} of {len(handoff['reactions'])} steps converged")


if __name__ == "__main__":
    main()
