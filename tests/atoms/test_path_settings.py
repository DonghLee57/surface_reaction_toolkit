"""Settings given as one record are those given as keywords, name for name."""

from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

pytest.importorskip("ase")

from test_connected_path import TwoChannelRing, _on_ring

from srxnkit.atoms import (
    ConnectedPathSettings,
    MinimumPathSettings,
    connected_path,
    minimum_energy_path,
)
from srxnkit.paths import NEBSettings

BOTH = [(minimum_energy_path, MinimumPathSettings), (connected_path, ConnectedPathSettings)]
#: what belongs to the structures at hand, or to the run
NO_SETTING = {"initial", "final", "calculator", "active", "rigid", "images", "minima",
              "workdir", "tag", "resume", "options"}


@pytest.mark.parametrize("function, record", BOTH)
def test_the_keywords_and_the_record_have_the_same_names_and_defaults(function, record):
    keywords = {name: p.default for name, p in inspect.signature(function).parameters.items()
                if name not in NO_SETTING}
    assert keywords == {f.name: f.default for f in fields(record)}


@pytest.mark.parametrize("function, record", BOTH)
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


@pytest.mark.parametrize("function, record", BOTH)
def test_a_setting_given_twice_is_refused(function, record):
    ends = _on_ring(-60), _on_ring(60)
    with pytest.raises(ValueError, match="delta_A"):
        function(*ends, TwoChannelRing(), delta_A=0.02, options=record())
    with pytest.raises(TypeError, match="options"):
        function(*ends, TwoChannelRing(), options=dict(delta_A=0.02))


@pytest.mark.parametrize("record, wrong", [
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


def test_a_record_does_not_change():
    with pytest.raises(FrozenInstanceError):
        MinimumPathSettings().refine = None
