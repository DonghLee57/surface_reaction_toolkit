"""The ways of telling minima apart, resuming and refusing of
:func:`connected_path`, on one-atom surfaces and small molecules."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms
from ase.build import molecule
from ase.calculators.emt import EMT
from ase.calculators.morse import MorsePotential
from test_connected_path import MullerBrown, TwoChannelRing, _on_ring, _point

from srxnkit.atoms import AtomsObjective, connected_path
from srxnkit.atoms.connection_database import metrics
from srxnkit.numerics import rotation_about
from srxnkit.paths import NEBSettings
from srxnkit.saddles import ARTnSettings

RING = dict(rigid="none", interpolation="linear", tolerance_A=0.05,
            settings=NEBSettings(n_images=7, fmax=1e-3), verify=False)


@every("wrong, message", [
    (dict(refine="newton"), "refine"), (dict(explore_design="grid"), "explore_design"),
    (dict(max_cycles=-1), "max_cycles"), (dict(max_candidates=0), "max_candidates"),
    (dict(resume=True), "workdir"), (dict(identity="name"), "identity")])
def test_a_setting_that_does_not_exist_is_refused_before_any_band(wrong, message):
    ends = _point(-0.558, 1.442), _point(0.623, 0.028)
    with pytest.raises(ValueError, match=message):
        connected_path(*ends, MullerBrown(), rigid="none", **wrong)


def _tetrahedron(order=(0, 1, 2, 3)):
    x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]) / np.sqrt(8)
    return Atoms("Ar4", x[list(order)])


def test_two_atoms_exchanged_are_another_minimum_only_if_they_have_names():
    """Exchanging two corners of a tetrahedron is a reflection, no rotation."""
    ends = _tetrahedron(), _tetrahedron((1, 0, 2, 3))
    named = connected_path(*ends, MorsePotential(), max_cycles=0, verify=False)
    assert len(named["database"]["minima"]) == 2
    with pytest.raises(ValueError, match="same minimum"):
        connected_path(*ends, MorsePotential(), max_cycles=0, permutation_invariant=True)


def test_an_exchange_that_is_a_reflection_is_seen_whatever_the_round_off():
    """No one rotation fits best there, so round-off picks among several; nor
    does it matter how the second minimum is turned."""
    objective = AtomsObjective(_tetrahedron(), MorsePotential())
    distance, _, _ = metrics(objective, "all", permutation_invariant=True)
    a, b = _tetrahedron().positions, _tetrahedron((1, 0, 2, 3)).positions
    rng = np.random.default_rng(0)
    for _ in range(100):
        noise = rng.normal(scale=1e-15, size=(2, *a.shape))
        turned = b @ rotation_about(rng.normal(size=3), rng.uniform(0, np.pi)).T
        assert distance((a + noise[0]).ravel(), (turned + noise[1]).ravel()) < 1e-6


def test_rotamers_are_one_state_by_their_bonds():
    """Methanol with its hydroxyl turned: another place, the same bonds."""
    initial = molecule("CH3OH")
    carbon, oxygen = (initial.get_chemical_symbols().index(s) for s in "CO")
    distance = initial.get_distances(oxygen, range(6))
    h = next(k for k in np.argsort(distance) if initial[k].symbol == "H")
    final = initial.copy()
    axis = initial.positions[oxygen] - initial.positions[carbon]
    turned = initial.copy()
    turned.rotate(60, axis, center=initial.positions[oxygen])
    final.positions[h] = turned.positions[h]
    kwargs = dict(max_cycles=0, relabel=False, verify=False)
    out = connected_path(initial, final, EMT(), **kwargs)
    assert len(out["database"]["minima"]) == 2
    with pytest.raises(ValueError, match="same minimum"):
        connected_path(initial, final, EMT(), identity="bond_graph", **kwargs)


class CountedRing(TwoChannelRing):
    calls = 0

    def calculate(self, *args, **kwargs):
        self.calls += 1
        super().calculate(*args, **kwargs)


def test_an_exploration_is_not_repeated_when_resumed(tmp_path):
    """And resuming where nothing was stored starts from the beginning."""
    ends = _on_ring(-60), _on_ring(60)
    kwargs = dict(RING, explore=2, explore_design="adaptive", max_cycles=0,
                  explore_settings=ARTnSettings(stiffening="record", stalling="record"),
                  workdir=tmp_path, tag="ring", resume=True)
    first = connected_path(*ends, TwoChannelRing(), **kwargs)
    rows = first["exploration"]
    assert len(rows) == 4 and first["chain"] is not None
    for row in rows:
        assert len(row["activation_curvature_eV_A2"]) == len(row["activation_force_calls"])
        assert row["convergence_fmax"][-1] == min(row["convergence_fmax"])
    counted = CountedRing()
    again = connected_path(*ends, counted, **kwargs)
    assert len(again["exploration"]) == 4
    assert counted.calls < 5
    assert again["chain"]["energies_eV"] == pytest.approx(first["chain"]["energies_eV"])


def test_a_band_that_cannot_start_is_recorded_and_the_next_one_tried(monkeypatch):
    from srxnkit.atoms import connect
    real, calls = connect.starting_images, []

    def fails_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("no images between these ends")
        return real(*args, **kwargs)
    monkeypatch.setattr(connect, "starting_images", fails_once)
    out = connected_path(_on_ring(-60), _on_ring(60), TwoChannelRing(), **RING)
    assert out["cycles"][0]["error"] == "no images between these ends"
    assert len(out["cycles"]) == 2 and out["complete"]


def test_a_saddle_search_that_fails_adds_nothing(monkeypatch):
    from dataclasses import replace

    from srxnkit.atoms import connect
    real = connect.refine_band_maximum
    monkeypatch.setattr(connect, "refine_band_maximum", lambda *a, **k: replace(
        real(*a, **k), converged=False, reason="stopped"))
    out = connected_path(_on_ring(-60), _on_ring(60), TwoChannelRing(), max_attempts=1,
                         max_cycles=1, **RING)
    assert out["cycles"][0]["candidates"][0]["reason"] == "stopped"
    assert out["database"]["saddles"] == [] and not out["trusted"]
    assert out["chain"] is None
