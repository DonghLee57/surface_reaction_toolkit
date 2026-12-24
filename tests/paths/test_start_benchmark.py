"""Starts from the bond graph against straight lines and IDPP
(:mod:`start_cases`): never worse, and nothing to do where ligands only turn."""

from __future__ import annotations

import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from start_cases import SETTINGS, cases, measured

ONCE = SETTINGS.n_images + 2                   # every image and both ends, once


@pytest.fixture(scope="module")
def by_name():
    return {case.name: case for case in cases()}


@pytest.mark.parametrize("name", [
    "two methyls of it turned by 120",
    pytest.param("Ti(CH3)4 turned by 150 degrees", marks=pytest.mark.slow),
    pytest.param("[Al(CH3)2(OCH3)]2 turned by 150", marks=pytest.mark.slow)])
def test_a_start_that_only_turns_ligands_is_already_the_path(by_name, name):
    found = {how: measured(by_name[name], how) for how in ("straight", "IDPP", "graph")}
    graph = found["graph"]
    assert graph["converged"] and graph["torn"] == 0
    assert graph["bond"] > 0.98 and graph["contact"] > 0.9
    assert graph["calls"] == ONCE                      # converged as it was built
    assert found["straight"]["bond"] < 0.6
    assert min(found["straight"]["calls"], found["IDPP"]["calls"]) > 10 * ONCE


@pytest.mark.slow
def test_ligands_that_trade_places_start_apart_and_cost_less(by_name):
    """Drawn straight their atoms meet, and IDPP has no images to begin with."""
    case = by_name["two methyls of it exchanged"]
    found = {how: measured(case, how) for how in ("straight", "IDPP", "graph")}
    assert found["straight"]["contact"] < 0.2 and found["graph"]["contact"] > 0.8
    assert not found["IDPP"]["converged"]
    assert found["graph"]["converged"] and found["graph"]["torn"] == 0
    assert found["graph"]["calls"] < found["straight"]["calls"] / 2
    assert found["graph"]["top"] == pytest.approx(found["straight"]["top"], abs=0.02)


def test_without_ligands_the_start_is_the_straight_line(by_name):
    case = by_name["Cu adatom on Cu(100), hop"]
    found = [measured(case, how) for how in ("straight", "graph")]
    assert found[0]["calls"] == found[1]["calls"] and found[1]["converged"]
