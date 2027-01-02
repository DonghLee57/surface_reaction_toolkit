"""The hand-off to msdep: what a step must carry to converge, the equivalent ways of a
step, and the room of a species."""

import json
import math

import pytest
from ase import Atoms
from ase.build import molecule
from ase.io import write
from every_case import every

from srxnkit.export.msdep_handoff import (
    MECHANISMS,
    SCHEMA_VERSION,
    STEP_FIELDS,
    build_handoff,
    main,
    mechanism_fields,
    species_room,
    step_record,
    validate_handoff,
)
from srxnkit.graphs.bonds import bond_graph_isomorphisms, molecule_bonds
from srxnkit.graphs.degeneracy import path_degeneracy

STEP = dict(step_id="s1", channel="decomp", mechanism_tag="gamma_h_alkene",
            level_of_theory="uMLIP:test", provenance="made up for a test",
            E_elec_is_eV=0.0, E_elec_ts_eV=1.2, E_elec_fs_eV=0.3, dZPE_eV=-0.1,
            vib_is_cm_inv=[100.0, 200.0, 3000.0], vib_ts_cm_inv=[-900.0, -20.0, 200.0],
            vib_fs_cm_inv=[100.0, 250.0, 2900.0], saddle_fmax_eV_A=0.02,
            connectivity_ok=True, endpoint_relaxed=True,
            impurity_atoms={"C": 4, "H": 8})


def test_a_complete_step_converges_and_carries_every_field():
    out = step_record(STEP)
    assert set(STEP_FIELDS) <= set(out) and out["verdict"]["status"] == "passed"
    assert out["n_imag_ts"] == 1                       # -20 cm^-1 is noise
    assert out["Ea_fwd_eV"] == pytest.approx(1.2) and out["Ea_rev_eV"] == pytest.approx(0.9)
    assert out["impurity_atoms"] == {"C": 4, "N": 0, "H": 8, "Cl": 0}


@pytest.mark.parametrize("change", [
    dict(vib_ts_cm_inv=[-900.0, -300.0, 200.0]), dict(vib_ts_cm_inv=[10.0, 20.0, 30.0]),
    dict(saddle_fmax_eV_A=0.2), dict(connectivity_ok=False), dict(endpoint_relaxed=None),
    dict(E_elec_fs_eV=1.19), dict(dZPE_eV=None)])
def test_a_step_that_misses_one_check_does_not_converge(change):
    out = step_record({**STEP, **change})
    assert not out["verdict"]["converged"]
    assert any(not c["passed"] for c in out["verdict"]["checks"])


def test_a_step_without_data_stays_empty():
    bare = {k: STEP[k] for k in ("step_id", "channel", "mechanism_tag", "level_of_theory",
                                 "provenance")}
    out = step_record({**bare, "not_computed_reason": "no saddle search"})
    assert out["verdict"]["status"] == "not_computed"
    assert out["Ea_fwd_eV"] is None and out["n_imag_ts"] is None and out["dZPE_eV"] is None


def test_equivalent_ways():
    methane = molecule("CH4")                          # C first
    assert path_degeneracy(methane, [(0, 1)]) == 4
    ethane = molecule("C2H6")
    carbon_hydrogen = next(i for i, s in enumerate(ethane.get_chemical_symbols()) if s == "H")
    near = min((0, 1), key=lambda c: ethane.get_distance(c, carbon_hydrogen))
    assert path_degeneracy(ethane, [(near, carbon_hydrogen)]) == 6
    with pytest.raises(ValueError):
        path_degeneracy(methane, [])


@every("name, changed", [("CH4", [(0, 1), (2, 3)]), ("C2H4", [(0, 1), (2, 5)]),
                         ("CH3CH2OH", [(1, 0), (0, 1), (3, 8), (4, 5)])])
def test_the_ways_are_the_images_under_every_automorphism(name, changed):
    atoms = molecule(name)
    same = [atoms.get_chemical_symbols(), molecule_bonds(atoms)] * 2
    assert path_degeneracy(atoms, changed) == len({
        frozenset(frozenset((m[i], m[j])) for i, j in changed)
        for m in bond_graph_isomorphisms(*same)})


def test_the_room_of_a_species():
    atom = species_room("Cl", Atoms("Cl"), n_orientations=200)
    assert atom["open_solid_angle_sr"] == pytest.approx(2 * math.pi)
    group = species_room("CH3", molecule("CH3"), n_orientations=200)
    assert 0.0 < group["open_solid_angle_sr"] <= 2 * math.pi
    assert group["R_eff_A"] > 0 and 0 < group["V_bur_pct"] < 100 and group["footprint_nm2"] > 0


def test_a_request_becomes_a_file(tmp_path):
    write(tmp_path / "methane.xyz", molecule("CH4"))
    request = dict(system="test", level_of_theory="uMLIP:test", provenance="test",
                   steps=[{**STEP, "reactant_xyz": "methane.xyz", "changed_bonds": [[0, 1]]}],
                   species=[dict(name="CH3", xyz="methane.xyz", atoms=[0, 1, 2, 3])])
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    main([str(tmp_path / "request.json"), "-o", str(tmp_path / "out.json")])
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out["schema_version"] == SCHEMA_VERSION and not validate_handoff(out)
    assert out["steps"][0]["degeneracy_sigma"] == 4
    assert out["species_sterics"][0]["formula"] == "CH3"
    assert build_handoff(request, tmp_path)["steps"] == out["steps"]


def test_what_is_wrong_is_said():
    good = build_handoff(dict(system="s", level_of_theory="l", provenance="p", steps=[STEP]))
    assert not validate_handoff(good)
    bad = json.loads(json.dumps(good))
    bad["reactions"][0]["n_imag_ts"] = 0
    del bad["system"]
    assert len(validate_handoff(bad)) == 3               # and steps is another list now
    with pytest.raises(ValueError, match="channel"):
        step_record({**STEP, "channel": "other"})
    with pytest.raises(ValueError, match="mechanism_tag"):
        step_record({**STEP, "mechanism_tag": "six_center_elimination"})


def test_the_file_has_the_keys_agreed_on_and_no_flag_is_lost():
    failed = dict(STEP, step_id="s2", vib_ts_cm_inv=[-900.0, -300.0, 200.0])
    bare = dict(step_id="s3", channel="adsorption", provenance="test", **mechanism_fields("fall"))
    made = build_handoff(dict(system="s", level_of_theory="l", provenance="p", precursor="TMA",
                              reactant="O3", surface_model="cluster", steps=[STEP, failed, bare]))
    made = json.loads(json.dumps(made, allow_nan=False))
    assert not validate_handoff(made)
    assert {"schema_version", "system", "precursor", "reactant", "surface_model",
            "level_of_theory", "steric_primitives", "reactions", "provenance"} <= set(made)
    assert [r["converged"] for r in made["reactions"]] == [True, False, False]
    assert [r["n_imag_ts"] for r in made["reactions"]] == [1, 2, None]
    third = made["reactions"][2]
    assert (third["mechanism_tag"], third["mechanism_detail"]) == ("other", "fall")
    assert third["mechanism_tag"] in MECHANISMS and third["Ea_fwd_eV"] is None
    made["reactions"][1]["converged"] = made["reactions"][1]["verdict"]["converged"] = True
    assert any("check that failed" in p for p in validate_handoff(made))


def test_a_heavy_atom_has_a_soft_imaginary_mode():
    """A mode of a verified saddle counts from the floor it was verified with (F164)."""
    step = dict(step_id="hop", channel="diffusion", mechanism_tag="other", level_of_theory="EMT",
                provenance="test", E_elec_is_eV=0.0, E_elec_ts_eV=0.16, E_elec_fs_eV=0.0,
                dZPE_eV=0.0, vib_is_cm_inv=[60.0], vib_ts_cm_inv=[-38.0, 70.0],
                vib_fs_cm_inv=[60.0], saddle_fmax_eV_A=0.01, connectivity_ok=True,
                endpoint_relaxed=True)
    assert step_record({**step, "imaginary_floor_cm_inv": 8.07})["converged"]
    # without the floor of a verification a mode this soft may be noise
    assert step_record(step)["n_imag_ts"] == 0
