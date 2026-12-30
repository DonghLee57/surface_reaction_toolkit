"""Settings given as one record are those given as keywords, name for name."""

from __future__ import annotations

import inspect
from dataclasses import fields

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from test_connected_path import TwoChannelRing, _on_ring

from srxnkit.atoms import (
    QUICK_DESCENT,
    ConnectedPathSettings,
    MinimumPathSettings,
    SaddleSearchSettings,
    barrier_between,
    connected_path,
    find_saddle,
    minimum_energy_path,
)
from srxnkit.atoms import verify as atoms_verify
from srxnkit.paths import NEBSettings
from srxnkit.saddles import DimerSettings

BOTH = [(minimum_energy_path, MinimumPathSettings), (connected_path, ConnectedPathSettings)]
ALL = [*BOTH, (find_saddle, SaddleSearchSettings)]
#: what belongs to the structures at hand, or to the run
NO_SETTING = {"initial", "final", "calculator", "active", "rigid", "images", "minima",
              "workdir", "tag", "resume", "options", "atoms", "direction", "push_atoms"}


@every("function, record", ALL)
def test_the_keywords_and_the_record_have_the_same_names_and_defaults(function, record):
    keywords = {name: p.default for name, p in inspect.signature(function).parameters.items()
                if name not in NO_SETTING}
    assert keywords == {f.name: f.default for f in fields(record)}


@every("function, record", BOTH)
def test_the_record_gives_the_result_of_the_keywords(function, record):
    ends = _on_ring(-60), _on_ring(60)
    given = dict(interpolation="linear", settings=NEBSettings(n_images=5, fmax=1e-2),
                 verify=False, refine="eigenvector")
    by_keyword = function(*ends, TwoChannelRing(), rigid="none", **given)
    by_record = function(*ends, TwoChannelRing(), rigid="none", options=record(**given))
    assert by_keyword["provenance"]["args"] == by_record["provenance"]["args"]
    assert by_keyword["guards"] == by_record["guards"]
    xs = [np.array([a.positions for a in out["images" if "images" in out else "atoms"]])
          for out in (by_keyword, by_record)]
    assert np.array_equal(*xs)


def test_the_record_gives_the_saddle_of_the_keywords():
    given = dict(verify=False, identity="bond_graph", settings=DimerSettings(fmax=1e-3))
    start, along = _on_ring(20), _on_ring(21).positions - _on_ring(20).positions
    out = [find_saddle(start, TwoChannelRing(), rigid="none", direction=along, **how)
           for how in (given, dict(options=SaddleSearchSettings(**given)))]
    assert out[0]["saddle"]["converged"]
    assert out[0]["provenance"]["args"] == out[1]["provenance"]["args"]
    assert out[0]["saddle"] == out[1]["saddle"] and out[0]["descent"] == out[1]["descent"]


def test_every_search_descends_as_it_is_told(monkeypatch):
    seen, descend = [], atoms_verify.descend_from_saddle

    def watched(*args, **kwargs):
        seen.append((kwargs["optimizer"], kwargs["true_minima"].curvature_method))
        return descend(*args, **kwargs)

    monkeypatch.setattr(atoms_verify, "descend_from_saddle", watched)
    ends = _on_ring(-60), _on_ring(60)
    band = dict(settings=NEBSettings(n_images=5, fmax=1e-2), refine="eigenvector")
    start, along = _on_ring(20), _on_ring(21).positions - _on_ring(20).positions
    for run in (lambda **how: minimum_energy_path(*ends, TwoChannelRing(), **band, **how),
                lambda **how: connected_path(*ends, TwoChannelRing(), **band, **how),
                lambda **how: barrier_between(*ends, TwoChannelRing(), **band, **how),
                lambda **how: find_saddle(start, TwoChannelRing(), direction=along, **how)):
        for how, expected in (({}, ("fire", "auto")),
                              (dict(descent_settings=QUICK_DESCENT), ("lbfgs", "krylov"))):
            seen.clear()
            run(rigid="none", **how)
            assert seen and set(seen) == {expected}


@every("function, record", BOTH)
def test_a_setting_given_twice_is_refused(function, record):
    ends = _on_ring(-60), _on_ring(60)
    with pytest.raises(ValueError, match="delta_A"):
        function(*ends, TwoChannelRing(), delta_A=0.02, options=record())
    with pytest.raises(TypeError, match="options"):
        function(*ends, TwoChannelRing(), options=dict(delta_A=0.02))
    with pytest.raises(ValueError, match="delta_A"):
        find_saddle(ends[0], TwoChannelRing(), delta_A=0.02, options=SaddleSearchSettings())


@every("record, wrong", [
    (SaddleSearchSettings, dict(method="newton")),
    (SaddleSearchSettings, dict(identity="name")),
    (MinimumPathSettings, dict(max_bands=0)),
    (MinimumPathSettings, dict(interpolation="cubic")),
    (MinimumPathSettings, dict(refine_start="end")),
    (MinimumPathSettings, dict(refine="newton")),
    (ConnectedPathSettings, dict(refine=None)),
    (ConnectedPathSettings, dict(explore_design="grid")),
    (ConnectedPathSettings, dict(max_cycles=-1)),
    (ConnectedPathSettings, dict(identity="name"))])
def test_a_record_refuses_what_the_search_cannot_do(record, wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        record(**wrong)
