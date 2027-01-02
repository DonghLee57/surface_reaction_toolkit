"""Transitions kept in a folder, and the catalog made of the trusted ones."""

import json
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import (
    failure_of,
    find_saddle,
    guessed_saddle,
    path_fields,
    relax_to_minimum,
)
from srxnkit.export import validate_handoff, write_event_catalog
from srxnkit.networks import TransitionStore
from srxnkit.networks.measured_transition import (
    RELAX,
    measure_network,
    measure_transition,
)
from srxnkit.networks.transition_store import slab_name, state_name
from srxnkit.surfaces import diffusion_moves

HOP = dict(calculator="emt", slab="s", initial="a", final="a", channel="diffusion",
           mechanism_detail="hop", sites="fcc>hcp", trusted=True, E_elec_is_eV=0.0,
           E_elec_ts_eV=0.05, E_elec_fs_eV=0.02, Ea_fwd_eV=0.05, dZPE_eV=-0.01,
           vib_is_cm_inv=[90.0], vib_ts_cm_inv=[-80.0], vib_fs_cm_inv=[85.0],
           saddle_fmax_eV_A=0.01, connectivity_ok=True, endpoint_relaxed=True,
           degeneracy_sigma=3, origin_site="fcc", target_site="hcp", jump_vector_A=[1.5, 0.0])
ENDS = {"initial": Atoms("Cu"), "final": Atoms("Cu", [[1.5, 0, 0]])}
HEADER = dict(system="Cu(111)", level_of_theory="EMT", provenance="test")


def test_the_lowest_trusted_record_of_a_transition_counts(tmp_path):
    store = TransitionStore(tmp_path)
    store.add({**HOP, "trusted": False, "failure": "step_limit", "Ea_fwd_eV": 0.01}, ENDS)
    first = store.add({**HOP, "Ea_fwd_eV": 0.07}, ENDS)
    lower = store.add(HOP, {**ENDS, "saddle": Atoms("Cu", [[0.7, 0, 0]])})
    store.add({**HOP, "sites": "fcc>top", "trusted": False, "failure": "barrierless"}, ENDS)
    assert [r["name"] for r in store.transitions()] == [lower] != [first]
    assert len(store.records()) == 4 and len(store.transitions(trusted_only=False)) == 2
    assert store.structures(lower)["saddle"].positions[0, 0] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="or says how it failed"):
        store.add({**HOP, "trusted": False}, ENDS)


def test_a_line_cut_off_does_not_spoil_the_store(tmp_path):
    store = TransitionStore(tmp_path)
    store.add(HOP, ENDS)
    with store.index.open("a", encoding="utf-8") as file:
        file.write('{"calculator": "em')
    store.add({**HOP, "sites": "hcp>fcc"}, ENDS)
    assert [r["sites"] for r in store.records()] == ["fcc>hcp", "hcp>fcc"]


def test_the_catalog_holds_what_passes_and_names_the_rest(tmp_path):
    store = TransitionStore(tmp_path)
    store.add(HOP, ENDS)
    adsorption = {**HOP, "channel": "adsorption", "sites": "gas>fcc", "barrierless": True,
                  "E_elec_ts_eV": None, "vib_ts_cm_inv": None, "E_elec_fs_eV": -2.0}
    store.add(adsorption, ENDS)
    lost = store.add({**HOP, "sites": "x>y", "connectivity_ok": False}, ENDS)
    shallow = store.add({**HOP, "channel": "decomp", "sites": "shallow"}, ENDS)
    left = write_event_catalog(store, tmp_path / "catalog.json", HEADER)
    catalog = json.loads((tmp_path / "catalog.json").read_text(encoding="utf-8"))
    assert left == [lost, shallow] and validate_handoff(catalog) == []
    assert [(one["step_id"], one["reason"]) for one in catalog["left_out"]] == [
        (lost, "failed_check"), (shallow, "small_reverse_barrier")]
    hop, came = catalog["reactions"]
    assert (hop["degeneracy_sigma"], hop["target_site"]) == (3, "hcp")
    assert (came["Ea_fwd_eV"], came["Ea_rev_eV"], came["n_imag_ts"]) == (0.0, 2.0, None)
    hop["degeneracy_sigma"], hop["E_elec_fs_eV"] = 0, 1.0
    del hop["target_site"]
    said = " ".join(validate_handoff(catalog))
    assert "not a positive number" in said and "reaction energy" in said and "target_site" in said


def test_one_symmetric_copy_of_both_ends_connects_them():
    """The verdict of the descents decides, not the names of what they reached (F168)."""
    end = dict(atoms=ENDS["initial"], verification=None, converged=True)
    path = dict(verification=None, endpoint_energies_eV=dict(initial=0.0, final=0.0),
                saddle=dict(energy_eV=0.1, fmax=0.0),
                descent=dict(plus=dict(reached=None), minus=dict(reached="initial")))
    connected = dict(id="transition.connects_endpoints", severity="PASS")
    for severity in ("PASS", "FAIL"):
        path["guards"] = dict(verdicts=[{**connected, "severity": severity}])
        assert path_fields(path, end, end)["connectivity_ok"] is (severity == "PASS")
    assert path_fields({**path, "guards": None}, end, end)["connectivity_ok"] is False


def test_names_do_not_depend_on_the_order_of_the_atoms():
    slab = fcc111("Cu", (2, 2, 3), vacuum=8.0)
    assert slab_name(slab) == slab_name(slab[::-1]) != slab_name(fcc111("Cu", (2, 2, 2), vacuum=8.0))
    water = Atoms("OH2", [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    apart = Atoms("OH2", [[0, 0, 0], [0.96, 0, 0], [-0.24, 3.0, 0]])
    assert state_name(water) == state_name(water[[1, 0, 2]]) != state_name(apart)
    assert failure_of({"trusted": True}) is None
    assert failure_of({"trusted": False, "verification": {"order": 2}}) \
        == "wrong_saddle_order"


def test_a_step_is_what_its_relaxed_ends_say():
    """OH falls apart by itself with EMT: what is left is not the breaking of its bond (F166)."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == 2]))
    move = diffusion_moves(slab, "O")[0]
    n, name = len(slab), {k: HOP[k] for k in ("calculator", "slab", "channel",
                                             "mechanism_detail", "sites")}
    held = [end + Atoms("H", [end.positions[-1] + [0, 0, 0.98]]) for end in
            (move.initial, move.final)]
    for end in held:
        end.set_constraint(slab.constraints)
    record, _ = measure_transition(*held, EMT(), name, breaks=[(n, n + 1)])
    assert (record["trusted"], record["failure"]) == (False, "other_step")
    record, _ = measure_transition(move.initial, move.initial, EMT(), name)
    assert (record["failure"], record["force_calls"]) == ("same_minimum", 0)
    record, found = measure_transition(move.initial, move.final, EMT(), name)
    assert record["trusted"] and record["n_imag_ts"] == 1 and set(found) == {
        "initial", "saddle", "final"}


def test_the_steps_of_a_network_become_records(tmp_path):
    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == 2]))
    move = diffusion_moves(slab, "Pt")[0]
    step = dict(family="hop", edge="S0->S1", initial=move.initial, final=move.final,
                saddle=guessed_saddle(move.initial, move.final))
    bands = {"a": step, "b": {**step, "saddle": None}}
    name = dict(calculator="emt", slab="s")
    assert measure_network(bands, EMT(), name, {"another": "decomp"}) == []
    (record, found), = measure_network(bands, EMT(), name, {"hop": "decomp"}, identity="positions")
    assert record["trusted"] and record["started_from"] == "guess" and not record["fell_back"]
    assert (record["sites"], record["mechanism_detail"]) == ("S0->S1", "hop")
    store = TransitionStore(tmp_path)
    store.add(record, found)
    assert write_event_catalog(store, tmp_path / "c.json", HEADER) == []


def test_every_force_call_of_a_search_is_counted():
    """F170: a search begun at a guess relaxed both ends again and did not say so."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=7.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == 2]))
    move = diffusion_moves(slab, "Cu")[0]

    def calls(work):
        emt = EMT()
        compute, seen = emt.calculate, []
        emt.calculate = lambda *a, **k: (seen.append(1), compute(*a, **k))[1]
        return work(emt), len(seen)

    _, ends = calls(lambda emt: [relax_to_minimum(atoms, emt, settings=RELAX)
                                 for atoms in (move.initial, move.final)])
    for guess in (None, lambda a, b, _: guessed_saddle(a, b)):
        (record, _), every = calls(lambda emt, guess=guess: measure_transition(
            move.initial, move.final, emt, {}, guess=guess))
        assert record["trusted"] and abs(every - ends - record["force_calls"]) <= 2

    # what lies below an end is no saddle on the way to it, whatever its modes are
    high = move.final.copy()
    high.positions[-1, 2] += 1.0
    found = find_saddle(guessed_saddle(move.initial, move.final), EMT(), method="surrogate",
                        initial=move.initial, final=high, stop_below_ends=True)
    assert found["saddle"]["converged"] and not found["trusted"]
    assert found["verification"] is None and found["descent"] is None


class SoftNeighbor(Calculator):
    """An atom hops between two wells; another one, held by next to nothing, leans after it."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        _, (x, *off), (s, *rest) = self.atoms.positions - [[0, 0, 0], [5, 5, 5], [5, 9, 5]]
        off, rest, lean = np.array(off), np.array(rest), s - 0.3 * x
        self.results = dict(
            energy=float(0.3 * (x * x - 1) ** 2 + 0.01 * lean ** 2 + off @ off + rest @ rest),
            forces=-np.array([[0, 0, 0], [1.2 * x * (x * x - 1) - 0.006 * lean, *(2 * off)],
                              [0.02 * lean, *(2 * rest)]]))


def test_descents_go_down_as_far_as_the_ends():
    first, last = (Atoms("ArCuHe", [[0, 0, 0], [5 + x, 5, 5], [5 + 0.3 * x, 9, 5]], pbc=True,
                         cell=[10, 14, 10], constraint=FixAtoms([0])) for x in (-1, 1))
    fine = replace(RELAX, fmax=1e-3)
    record, _ = measure_transition(first, last, SoftNeighbor(), {}, relax=fine,
                                   guess=lambda a, b, _: guessed_saddle(a, b))
    assert record["trusted"] and record["Ea_fwd_eV"] == pytest.approx(0.3, abs=2e-3)
