"""Doses by kinetic Monte Carlo against the kinetics that are known exactly."""

import logging
import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from silylated import ISOPROPYL, hydroxyls, silyl_with, trimethylsilyl

from srxnkit.graphs import read_roles
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.roles import validate_roles
from srxnkit.surfaces import (
    GCMCSpecies,
    KMCSettings,
    ReactiveGroup,
    find_groups,
    run_off_lattice_kmc,
)

FREE = KMCSettings(pulse_time_s=2.0, max_events=10_000, orientation_tries=1,
                   contact_scale=0.0)
A, B = GCMCSpecies("A", Atoms("Cl")), GCMCSpecies("B", Atoms("F"))


@pytest.fixture(autouse=True)
def quiet(caplog):
    caplog.set_level(logging.ERROR, logger="srxnkit")


def _groups(slab):
    return find_groups(slab, "O-H", operations=())


def _doses(species, rate_fn, runs, settings=FREE, slab=None, **more):
    slab = hydroxyls(8) if slab is None else slab
    return [run_off_lattice_kmc(slab, species, sites=_groups(slab), rate_fn=rate_fn,
                                settings=replace(settings, seed=k), **more)
            for k in range(runs)]


def test_independent_sites_fill_exponentially():
    k, runs = 0.8, 12
    found = _doses(A, lambda *_: k, runs)
    times = np.array([0.3, 0.8, 1.5, 2.0])
    area = 64 / found[0].coverage_at([0.0, 2.0])[1] * found[0].counts["A"] / 64
    free = 1 - np.mean([r.coverage_at(times) for r in found], axis=0) * area / 64
    exact = np.exp(-k * times)
    assert np.all(np.abs(free - exact) < 3.5 * np.sqrt(exact * (1 - exact) / (64 * runs)))
    for r in found:
        assert r.stopped == "pulse_time" and r.time_s == 2.0 and r.verdicts.trusted
        t = [h["time_s"] for h in r.history]
        assert t == sorted(t) and t[0] == 0.0 and r.history[0]["event"] is None
        assert [h["n_adsorbed"] for h in r.history] == list(range(len(t)))


def test_two_channels_share_by_their_rates():
    rates, runs = {"A": 1.2, "B": 0.4}, 10
    found = _doses([A, B], lambda site, species, *_: rates[species.name], runs)
    n = {name: sum(r.counts[name] for r in found) for name in rates}
    total, share = 64 * runs, 1.2 / 1.6
    assert abs(n["A"] / (n["A"] + n["B"]) - share) < 3.5 * math.sqrt(
        share * (1 - share) / (n["A"] + n["B"]))
    left = math.exp(-1.6 * 2.0)
    assert abs(1 - (n["A"] + n["B"]) / total - left) < 3.5 * math.sqrt(
        left * (1 - left) / total)


def test_coming_and_going_reach_the_langmuir_coverage():
    """And on the way there the exact relaxation, 1 - exp(-(k + k') t)."""
    slab = hydroxyls(6)
    found = _doses(A, lambda *_: 3.0, 6, replace(FREE, pulse_time_s=4.0), slab,
                   removal_rate_fn=lambda *_: 1.0)
    per_site = 1 / (found[0].coverage_nm2 / found[0].counts["A"]) / 36
    times = np.linspace(2.0, 4.0, 30)
    late = np.mean([r.coverage_at(times) for r in found]) * per_site
    assert late == pytest.approx(0.75, abs=0.04)
    early = np.mean([r.coverage_at([0.2])[0] for r in found]) * per_site
    assert early == pytest.approx(0.75 * (1 - math.exp(-0.8)), abs=0.1)
    assert {h["event"] for h in found[0].history} == {None, "adsorb", "desorb"}


def test_no_room_slows_a_dose_and_ends_it():
    slab, k = hydroxyls(5, 4.5), 1.0
    settings = KMCSettings(200.0, 1000)
    alone, small, large = (
        run_off_lattice_kmc(slab, GCMCSpecies("TMS", trimethylsilyl(), whole),
                            sites=_groups(slab), settings=settings,
                            rate_fn=lambda site, species, clear, state: k * clear)
        for whole in (None, silyl_with("Cl"), silyl_with([ISOPROPYL] * 2)))
    for r in (alone, small, large):
        assert r.stopped == "no_event" and r.time_s == 200.0
        assert r.history[-1]["time_s"] < 100.0 and r.free_sites
        assert r.blocked_places["TMS"] == len(r.free_sites) == len(r.open_sites)
        assert r.verdicts.trusted
        roles = read_roles(r.atoms)
        assert validate_roles(roles, len(r.atoms), molecule_bonds(r.atoms)).ok
    assert large.fractional_coverage < small.fractional_coverage <= alone.fractional_coverage
    # slower than sites that do not see each other, more so later on
    for t in (1.0, 3.0):
        here = float(small.coverage_at([t])[0]) / small.coverage_nm2 \
            * small.fractional_coverage
        assert here < 1 - math.exp(-k * t)


def test_a_rate_sees_the_site_and_the_state():
    """One site at a time, from left to right: the rate says so."""
    slab, seen = hydroxyls(3), []

    def rate(site, species, clear, state):
        assert clear == 1.0 and species is A
        seen.append((state.n_events, state.counts["A"], len(state.atoms)))
        return 1.0 if site.atom == 9 + state.n_events else 0.0
    r = run_off_lattice_kmc(slab, A, sites=_groups(slab), rate_fn=rate,
                            settings=replace(FREE, max_events=4, pulse_time_s=1e6))
    assert r.stopped == "max_events" and "WARN" in {v.severity.name for v in r.verdicts.verdicts}
    assert [h["site_index"] for h in r.history] == [None, 0, 1, 2, 3]
    assert r.occupied_sites == (0, 1, 2, 3) and r.time_s == r.history[-1]["time_s"]
    assert {(n, n, 27) for n in range(4)} == set(seen)


def test_a_molecule_on_two_sites_takes_both():
    slab = hydroxyls(4, 3.1)
    bridge = GCMCSpecies("bridge", Atoms("AlC", [[0, 0, 0], [0, 0, 1.96]]), denticity=2)
    got = []

    def rate(site, species, clear, state):
        got.append(len(site) if isinstance(site, tuple) else 1)
        return 1.0
    r = run_off_lattice_kmc(slab, [bridge, A], sites=_groups(slab), rate_fn=rate,
                            settings=replace(FREE, pulse_time_s=50.0))
    assert set(got) == {1, 2} and r.stopped == "no_event" and not r.free_sites
    assert 2 * r.counts["bridge"] + r.counts["A"] == 16 and r.counts["bridge"]


def test_one_seed_is_one_run_and_what_is_refused():
    slab = hydroxyls(3)
    a, b, c = (run_off_lattice_kmc(slab, A, sites=_groups(slab), rate_fn=lambda *_: 1.0,
                                   settings=replace(FREE, seed=s)) for s in (0, 0, 1))
    assert a.history == b.history != c.history
    assert np.array_equal(a.atoms.positions, b.atoms.positions)
    for wrong in (dict(pulse_time_s=0.0), dict(max_events=0), dict(max_events=1.5),
                  dict(contact_scale=-1.0), dict(max_tilt_deg=200.0)):
        with pytest.raises(ValueError):
            replace(FREE, **wrong)
    with pytest.raises(ValueError, match="no sites"):
        run_off_lattice_kmc(slab, A, sites=[], rate_fn=lambda *_: 1.0, settings=FREE)
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="rate"):
            run_off_lattice_kmc(slab, A, sites=_groups(slab), rate_fn=lambda *_, r=bad: r,
                                settings=FREE)
    with pytest.raises(ValueError, match="run is from"):
        a.coverage_at([3.0])
    assert isinstance(a.open_sites[0] if a.open_sites else _groups(slab)[0], ReactiveGroup)
