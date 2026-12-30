"""A network goes on past an item that raises, and a run that stopped is taken up again.

The network is that of :mod:`test_compute_surface`: what is tested is which items are computed
and which are read, and that a run in pieces ends as one without a stop."""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("ase")

from ase.io import read
from pair_morse import PairMorse
from test_compute_gas import RELAX, TICL4, WATER, network
from test_compute_surface import HCL, _hydroxylated

import srxnkit.atoms as transitions
from srxnkit.networks import (
    SurfaceBandSettings,
    compute_gas,
    compute_surface,
    explore_network,
    half_reaction_network,
    read_bands,
    realize_gas_network,
)
from srxnkit.networks.checkpoints import Checkpoints
from srxnkit.paths import NEBSettings
from srxnkit.validation.verdicts import Severity

RUN_KEYS = ("barrier_eV", "reaction_energy_eV", "initial", "saddle", "final", "images")


def _said(out) -> dict:
    """The verdicts by name, the last of each."""
    return {v.id: v for v in out["guards"].verdicts}


def _raising(monkeypatch, module, name, error, where):
    """``module.name`` raises ``error`` when its tag ends with ``where``."""
    real = getattr(module, name)

    def patched(*args, **kw):
        tag = kw.get("tag") or args[-1]
        if tag.endswith(where):
            raise error
        return real(*args, **kw)
    monkeypatch.setattr(module, name, patched)


@pytest.mark.slow
def test_a_run_in_pieces_ends_as_one_without_a_stop(tmp_path, monkeypatch):
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=2)

    def explore(**how):
        return explore_network(
            net, slab, {"Cl4Ti": TICL4, "ClH": HCL}, PairMorse(), max_step_eV=10.0,
            refine=None, neb_settings=NEBSettings(n_images=3, fmax=0.1, max_steps=5),
            settings=RELAX, tag="toy", **how)

    whole = explore()
    first, second = (b["edge"] for b in whole["bands"].values())
    lost = second.split("->")[0]                     # the state the second band starts from

    # stopped in the first band; a state had raised before, and the one built from it waits
    with monkeypatch.context() as m:
        _raising(m, compute_surface, "relaxed_copy", RuntimeError("no SCF"), lost)
        _raising(m, transitions, "barrier_between", KeyboardInterrupt(), first)
        with pytest.raises(KeyboardInterrupt):
            explore(workdir=tmp_path)
    # taken up: the state is tried again; now one band raises, and the other is computed
    with monkeypatch.context() as m:
        _raising(m, transitions, "barrier_between", RuntimeError("no SCF"), first)
        part = explore(workdir=tmp_path, resume=True)
    assert part["realized"]["levels_eV"] == whole["realized"]["levels_eV"]
    by_edge = {b["edge"]: b for b in part["bands"].values()}
    assert not by_edge[first]["computed"] and by_edge[first]["error"] == "RuntimeError: no SCF"
    assert by_edge[second]["computed"]
    assert _said(part)["network.computed"].severity is Severity.FAIL
    assert not part["guards"].trusted

    explore(workdir=tmp_path, resume=True)
    with monkeypatch.context() as m:                 # nothing is left to compute
        m.setattr(PairMorse, "calculate", lambda *_a, **_k: pytest.fail("computed again"))
        done = explore(workdir=tmp_path, resume=True)
    assert done["realized"]["levels_eV"] == whole["realized"]["levels_eV"]
    kept = read_bands(tmp_path)
    assert set(kept) == set(done["bands"]) == set(whole["bands"])
    for pair, band in whole["bands"].items():
        for name in RUN_KEYS:
            assert done["bands"][pair][name] == kept[pair][name] == band[name]
    assert [v.id for v in done["guards"].verdicts if v.id != "network.resumed"] \
        == [v.id for v in whole["guards"].verdicts]
    assert len(list(tmp_path.glob("bands/*/images.extxyz"))) == 2
    assert len(read(next(tmp_path.glob("bands/*/images.extxyz")), index=":")) == 5


@pytest.mark.slow
def test_a_state_that_raises_takes_those_built_from_it_along(monkeypatch):
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=2)
    lost = next(p for p in net.parents.values() if p and p != net.root)
    below = {k for k, p in net.parents.items() if p == lost}
    _raising(monkeypatch, compute_surface, "relaxed_copy", RuntimeError("no SCF"),
             net.names[lost])
    out = compute_surface.realize_network(net, slab, {"Cl4Ti": TICL4, "ClH": HCL}, PairMorse(),
                                          settings=RELAX)
    assert set(net.states) - set(out["states"]) == {lost} | below
    assert all(math.isinf(out["levels_eV"][k]) for k in {lost} | below)
    said = _said(out)["network.computed"]
    assert said.severity is Severity.FAIL and said.value == 1 + len(below)
    assert "no SCF" in said.detail and "not tried" in said.detail
    # nothing has a level without the clean surface: that is raised
    _raising(monkeypatch, compute_surface, "relaxed_copy", RuntimeError("no SCF"), "clean")
    with pytest.raises(RuntimeError, match="no SCF"):
        compute_surface.realize_network(net, slab, {"Cl4Ti": TICL4, "ClH": HCL}, PairMorse())


def test_molecules_of_a_gas_network_are_kept_and_one_that_raises_is_passed(tmp_path, monkeypatch):
    net, given = network(), dict(settings=RELAX, workdir=tmp_path)
    lost = next(k for k in net.states if k != net.root)
    with monkeypatch.context() as m:
        _raising(m, compute_gas, "relaxed_copy", RuntimeError("no SCF"), f"{net.names[lost]} m0")
        part = realize_gas_network(net, [TICL4, WATER], PairMorse(), **given)
    assert set(net.states) - set(part["states"]) == {lost}
    assert _said(part)["network.computed"].severity is Severity.FAIL
    full = realize_gas_network(net, [TICL4, WATER], PairMorse(), resume=True, **given)
    assert set(full["states"]) == set(net.states)
    assert _said(full)["network.resumed"].value == len(full["molecules"]) - 1


def test_a_record_of_other_input_is_computed_again_and_not_lost(tmp_path):
    def item(value, **how):
        return Checkpoints(tmp_path, **how).computed(
            "states", "k", "S1: a*", None, dict(fmax=value), lambda: dict(x=value))

    assert item(1)["origin"] == "computed"
    assert item(1, resume=True) == dict(x=1, origin="read")
    assert item(2, resume=True) == dict(x=2, origin="changed")
    assert len(list(tmp_path.glob("states/*/.history/*"))) == 1
    folder, = tmp_path.glob("states/*")
    kept = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    assert kept.pop("srxnkit")["commit"]
    (folder / "record.json").write_text(json.dumps(kept), encoding="utf-8")    # as before
    assert item(2, resume=True)["origin"] == "read"
    (folder / "record.json").write_text("{", encoding="utf-8")    # cut short
    assert item(2, resume=True)["origin"] == "computed"
    with pytest.raises(ValueError, match="workdir"):
        Checkpoints(resume=True)


def test_the_heights_a_byproduct_is_tried_at():
    assert SurfaceBandSettings().lifts() == [2.5, 5.0, 7.5]
    assert SurfaceBandSettings(lift_A=0.0).lifts() == [0.0, 1.0, 2.0]
    assert SurfaceBandSettings(lift_A=0.0, lift_step_A=0.5, lift_tries=2).lifts() == [0.0, 0.5]
    for wrong in (dict(lift_A=-1.0), dict(lift_step_A=0.0), dict(lift_tries=0),
                  dict(identity="names"), dict(n_workers=0)):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            SurfaceBandSettings(**wrong)
