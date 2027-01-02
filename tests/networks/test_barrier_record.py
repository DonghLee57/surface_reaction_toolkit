"""A step has one record of its barrier, whether it is computed alone or in a network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from every_case import every

from srxnkit.atoms import QUICK_DESCENT, barrier_between, connect, relax_to_minimum
from srxnkit.atoms.path_record import failure_of
from srxnkit.networks import measure_transition
from srxnkit.networks.checkpoints import Checkpoints
from srxnkit.networks.compute_shared import BandEnds, edge_bands
from srxnkit.networks.measured_transition import RELAX
from srxnkit.networks.refined_bands import refine_network_bands
from srxnkit.paths import NEBSettings

SAID = ("trusted", "failure", "failed_checks", "force_calls")


#: what :func:`edge_bands` asks of a network, of the single step A -> B
STATE = SimpleNamespace(bonds=frozenset(), gas_dict={})
ONE_EDGE = SimpleNamespace(
    names={"a": "A", "b": "B"}, states={"a": STATE, "b": STATE},
    edges=[SimpleNamespace(source="a", target="b", family="hop", paths=1, open_shell=False)],
    moves=lambda *_: [(None, "a hop", STATE, STATE)])


def _adatom(hops: float):
    slab = fcc100("Cu", size=(4, 2, 2), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag == 2 for a in slab]))
    side = slab.cell[0, 0] / 4
    add_adsorbate(slab, "Cu", 1.8, position=((0.5 + hops) * side, 0.5 * side))
    return slab


def _in_a_network(first, last, band, **how):
    """The record of the step with the settings of :func:`measure_transition`."""
    kept = SimpleNamespace(atoms=first, survived=True)

    def ends(*_):
        runs = [relax_to_minimum(a, EMT(), settings=RELAX, verify=False) for a in (first, last)]
        return BandEnds(*(r["atoms"] for r in runs), *(r["energy_eV"] for r in runs),
                        force_calls=sum(r["force_calls"] for r in runs))

    settings = dict(neb_settings=band, refine="surrogate", descent_settings=QUICK_DESCENT)
    got = edge_bands(ONE_EDGE, {"a": kept, "b": kept}, how.pop("ends", ends), EMT(),
                     **{**settings, **how})
    return got["bands"]["a", "b"]


@every("hops, steps, failure", [(1, 200, None), (2, 200, "disconnected_descent"),
                                (1, 2, "step_limit"), (0, 200, "same_minimum")])
def test_a_step_is_judged_alike_alone_and_in_a_network(hops, steps, failure):
    band = NEBSettings(n_images=5, max_steps=steps)
    first, last = _adatom(0), _adatom(hops)
    alone, _ = measure_transition(first, last, EMT(), {}, band=band)
    found = _in_a_network(first, last, band)
    assert alone["failure"] == failure
    assert {k: found[k] for k in SAID} == {k: alone[k] for k in SAID}
    for record in (alone, found):
        parts = record["force_calls_by_part"]
        assert parts["relaxation"] > 0
        assert parts["search"] + parts["verification"] == record["force_calls"]
    if failure is None:
        assert found["barrier_eV"] == pytest.approx(alone["Ea_fwd_eV"], abs=1e-6)
        again = refine_network_bands({("a", "b"): found}, EMT())["bands"]["a", "b"]
        assert again["trusted"] and again["failure"] is None and again["force_calls"] > 0


def test_a_refused_step_keeps_where_its_saddle_leads(tmp_path):
    """Two hops in one: the record names the end that was missed and how far off the minimum
    is, after a run is taken up again too, and a refined band has the same."""
    first, last, band = _adatom(0), _adatom(2), NEBSettings(n_images=5)
    run = dict(saved=Checkpoints(tmp_path, resume=True))
    for record in (_in_a_network(first, last, band, **run),
                   _in_a_network(first, last, band, **run)):
        assert record["failure"] == "disconnected_descent"
        sides = record["saddle_sides"]
        assert sides["imaginary_modes"] == 1
        assert len(sides["mode"]) == len(sides["saddle"]) - 8          # the held layer
        missed = [s for s in sides["descent"].values() if s["reached"] is None]
        assert missed and all(s["converged"] for s in sides["descent"].values())
        for side in missed:
            assert side["relation"] != "same"
            assert side["atoms"].get_chemical_symbols() == first.get_chemical_symbols()
            if side["related_to"]:
                assert side["energy_over_end_eV"] == pytest.approx(0.0, abs=0.05)
    hop = _in_a_network(first, _adatom(1), band)
    again = refine_network_bands({("a", "b"): hop}, EMT())["bands"]["a", "b"]
    for record in (hop, again):
        assert {s["reached"] for s in record["saddle_sides"]["descent"].values()} == {
            "initial", "final"}


def test_a_band_without_a_saddle_says_why():
    first, last, band = _adatom(0), _adatom(1), NEBSettings(n_images=5)
    top = _in_a_network(first, last, band, refine=None)
    assert (top["trusted"], top["failure"]) == (False, "needs_saddle")
    assert top["saddle_sides"]["step_of_ends"] == "yes"                # of the band's top

    def broken(*_):
        raise RuntimeError("no SCF")
    stopped = _in_a_network(first, last, band, ends=broken)
    assert (stopped["computed"], stopped["failure"]) == (False, "calculator_error")
    away = _in_a_network(first, last, band, ends=lambda *_: dict(relaxed_into={"product": "C"}))
    assert (away["computed"], away["trusted"], away["failure"]) == (False, False, "other_step")


def test_a_failure_has_the_name_of_the_check_that_failed():
    def path(*failed, saddle=1.0, **more):
        return dict(trusted=False, saddle=dict(energy_eV=saddle),
                    endpoint_energies_eV=dict(initial=0.0, final=0.5),
                    guards=dict(verdicts=[dict(id=k, severity="FAIL") for k in failed]), **more)
    for failed, said in (("transition.search_converged", "step_limit"),
                         ("transition.stationary_order", "wrong_saddle_order"),
                         ("transition.connects_endpoints", "disconnected_descent"),
                         ("transition.band_start", "steric_overlap"),
                         ("transition.saddle_above_ends", "failed_check")):
        assert failure_of(path(failed)) == said
    assert failure_of(path("transition.saddle_above_ends", saddle=0.5)) == "barrierless"
    # an end reached by symmetry has no name of its own, and is not what went wrong
    image = {side: dict(reached=None) for side in "+-"}
    assert failure_of(path("transition.search_converged", descent=image)) == "step_limit"


def test_the_barrier_of_a_trusted_step_is_its_saddle(monkeypatch):
    """An end reached by symmetry: the step is not elementary, and was given the band's top."""
    atoms = _adatom(0)
    path = dict(trusted=True, guards=dict(verdicts=[]), atoms=atoms, images=[atoms] * 3,
                initial_barrier_eV=0.42, saddle=dict(energy_eV=0.42, force_calls=3),
                band=dict(converged=True, peak_index=1, forward_barrier_eV=0.40, force_calls=5),
                descent={"+": dict(reached=None, force_calls=7), "-": dict(reached=None)},
                verification=dict(order=1, expected_order=1, force_calls=11))
    monkeypatch.setattr(connect, "minimum_energy_path", lambda *_a, **_k: path)
    step = barrier_between(atoms, atoms, EMT())
    assert (step["barrier_eV"], step["trusted"], step["elementary"]) == (0.42, True, False)
    assert step["force_calls_by_part"] == dict(relaxation=0, search=8, verification=18)
