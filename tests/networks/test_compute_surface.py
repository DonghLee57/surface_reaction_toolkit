"""A generated network computed, on a toy reactive potential.

TiCl4 on two hydroxyls of a frozen Al slab with :mod:`pair_morse` (Morse pairs
and a valence penalty); the numbers mean
nothing beyond the test.  What is tested: every state is built from its graph
and relaxed, a state whose graph does not survive relaxation gets an infinite
level and is pruned, the band of a kept ligand exchange runs between the
source and the by-product lifted off, a step that releases a molecule gets a
barrier and no guessed rate, and ARTn minima outside the network are reported.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from pair_morse import PairMorse
from test_compute_gas import Bursting

from srxnkit.networks import (
    BandRecord,
    NetworkArtifact,
    RealizedNetworkArtifact,
    compute_surface,
    explore_network,
    half_reaction_network,
)
from srxnkit.paths import NEBSettings
from srxnkit.saddles import FollowingSettings
from srxnkit.validation.verdicts import GuardReport, Severity


def harmonic_rate(initial, saddle, final, calculator, *, tag="rate"):
    """A stand-in for a step's rate: none of these steps may take one, so it
    must not be called."""
    raise AssertionError(f"{tag}: a rate was asked for a step that cannot take one")

TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [1.27, 1.27, 1.27], [-1.27, -1.27, 1.27],
                                  [-1.27, 1.27, -1.27], [1.27, -1.27, -1.27]])


HCL = Atoms("HCl", positions=[[0, 0, 0], [0, 0, 1.27]])


RELAX = FollowingSettings(fmax=0.03)


def _hydroxylated():
    slab = fcc111("Al", size=(3, 3, 2), vacuum=8.0)
    x = slab.get_positions()
    tops = [i for i in range(len(slab)) if x[i, 2] > x[:, 2].max() - 0.1]
    n0 = len(slab)
    for i in (tops[0], tops[4]):
        slab += Atoms("OH", positions=[x[i] + [0, 0, 1.9], x[i] + [0, 0, 2.87]])
    slab.set_constraint(FixAtoms(indices=list(range(n0)) + [n0, n0 + 2]))
    return slab


def test_levels_over_a_surface_that_changed_are_not_trusted():
    slab = _hydroxylated()
    net = replace(half_reaction_network(slab, TICL4, max_depth=1))
    net.states, net.edges = {net.root: net.states[net.root]}, []  # the clean surface is enough
    real = compute_surface.realize_network(net, slab, {}, Bursting(), settings=RELAX)
    said, = (v for v in real["guards"].verdicts if v.id == "network.clean_surface")
    assert said.severity is Severity.FAIL and not real["guards"].trusted


def test_a_network_of_the_lower_face_is_computed_below(monkeypatch):
    """The slab upside down and ``side="bottom"``: the levels and heights of the top."""
    seen, bands = [], compute_surface.edge_bands

    def watched(network, *args, inputs, **kwargs):
        seen.append(inputs[2])
        return bands(network, *args, inputs=inputs, **kwargs)

    monkeypatch.setattr(compute_surface, "edge_bands", watched)
    made = {}
    for side, up in (("top", 1.0), ("bottom", -1.0)):
        slab = _hydroxylated()
        slab.positions[:, 2] *= up
        net = half_reaction_network(slab, TICL4, max_depth=1, side=side)
        assert net.normal == up
        out = explore_network(net, slab, {"Cl4Ti": TICL4, "ClH": HCL}, PairMorse(),
                              max_step_eV=-99.0, settings=RELAX)      # no edge is kept
        assert seen.pop() == up and out["pruned"].normal == up
        real = out["realized"]
        # the two groups are alike, and TiCl4 lies on them in one of two ways: compare as sets
        made[side] = sorted((real["levels_eV"][k], up * float(r.atoms.positions[
            r.atoms.symbols == "Ti", 2][0] - slab.positions[0, 2]))
            for k, r in real["states"].items() if r.survived and k != net.root)
    assert made["top"]
    for top, bottom in zip(made["top"], made["bottom"], strict=True):
        assert bottom == pytest.approx(top, abs=0.05)


@pytest.fixture(scope="module")
def explored():
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=2)
    out = explore_network(net, slab, {"Cl4Ti": TICL4, "ClH": HCL}, PairMorse(),
                          max_step_eV=10.0, rate=harmonic_rate, refine=None,
                          neb_settings=NEBSettings(n_images=3, fmax=0.1, max_steps=100),
                          settings=RELAX, tag="toy")
    return slab, net, out


@pytest.mark.xdist_group("explored")
@pytest.mark.slow
def test_states_are_built_from_graphs_and_checked_after_relaxation(explored):
    _slab, net, out = explored
    real = out["realized"]
    states = real["states"]
    assert set(states) == set(net.states)
    # an adduct and the exchange products survive; whatever relaxed into
    # another graph has an infinite level
    survived = [k for k, r in states.items() if r.survived and k != net.root]
    assert survived
    assert any(net.states[k].gas_dict == {"Cl4Ti": -1, "ClH": 1} for k in survived)
    for k, r in states.items():
        assert math.isfinite(real["levels_eV"][k]) == r.survived
        assert [a.symbol for a in r.atoms] == [net.states[k].symbols[i] for i in r.ids]
    ids = {v.id for v in out["guards"].verdicts}
    assert {"law.atom_balance", "network.embedding", "network.relaxed_graph",
            "network.pruned"} <= ids


@pytest.mark.xdist_group("explored")
@pytest.mark.slow
def test_the_records_have_the_keys_their_types_name(explored):
    _, _, out = explored
    assert set(out) == NetworkArtifact.__required_keys__
    real = out["realized"]
    assert set(real) >= RealizedNetworkArtifact.__required_keys__
    assert set(real) <= set(RealizedNetworkArtifact.__annotations__)
    assert out["bands"]
    for band in out["bands"].values():
        assert BandRecord.__required_keys__ <= set(band) <= set(BandRecord.__annotations__)


@pytest.mark.xdist_group("explored")
def test_pruned_edges_never_get_a_band(explored):
    _, _net, out = explored
    kept = out["pruned"]
    assert all(math.isfinite(out["realized"]["levels_eV"][k]) for k in kept.states)
    names = {f"{kept.names[e.source]}->{kept.names[e.target]}" for e in kept.edges}
    assert {b["edge"] for b in out["bands"].values()} <= names


@pytest.mark.xdist_group("explored")
@pytest.mark.slow
def test_the_exchange_band_and_no_guessed_gas_rate(explored):
    _, _net, out = explored
    computed = [b for b in out["bands"].values() if b["computed"]]
    assert computed
    b = computed[0]
    assert b["family"] == "ligand_exchange" and b["gas_exchanged"] == {"ClH": 1}
    assert b["barrier_eV"] >= b["reaction_energy_eV"] - 1e-6
    assert "rate" not in b
    assert any(v.id == "network.gas_step_rate" for v in out["guards"].verdicts)


@pytest.mark.xdist_group("explored")
@pytest.mark.slow
def test_artn_minima_outside_the_network_are_reported(explored, monkeypatch):
    """The saddle search is replaced by one returning, as its saddle, the
    adsorbed precursor bridging both hydroxyls: a minimum of the toy potential
    that no family generates (the adduct relaxes into it)."""
    _slab, net, out = explored
    states = out["realized"]["states"]
    away = next(k for k, r in states.items() if r.relaxed_to is not None
                and r.relaxed_to not in net.states)
    bridge = states[away].atoms
    n = len(bridge)

    def fake_saddle(atoms, calculator=None, **kw):
        return {"saddle": {"converged": True, "mode": [[0.0, 0.0, 1.0]] * n},
                "atoms": bridge.copy(), "active": list(range(n))}

    import srxnkit.atoms as transitions
    monkeypatch.setattr(transitions, "find_saddle", fake_saddle)
    got = compute_surface.artn_exploration(net, states, away, PairMorse(), searches=1,
                                       relax_settings=RELAX)
    (v,) = got["guards"].verdicts
    assert v.id == "network.artn_coverage" and v.severity == Severity.WARN
    (minimum,) = got["minima"]
    assert not minimum["in_network"]
    assert minimum["key"] == states[away].relaxed_to
    assert "not generated" in minimum["description"]


@pytest.mark.slow
def test_coadsorbed_network_realizes_end_to_end():
    """coadsorbed_network with TiCl4 + H2O realizes and prunes cleanly through
    explore_network on PairMorse without breaking slab bonds."""
    from srxnkit.networks import coadsorbed_network
    slab = _hydroxylated()
    water = Atoms("OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]])
    net = coadsorbed_network(
        slab, [TICL4, water], max_depth=2, reach=4, reach_A=5.0,
        include_decomposition=False, max_states=24,
    )
    assert net.verdicts[0].severity == Severity.PASS
    mols = {"Cl4Ti": TICL4, "H2O": water, "ClH": HCL}
    out = explore_network(net, slab, mols, PairMorse(), max_step_eV=10.0,
                          bands=False, settings=RELAX, tag="coads")
    assert out["guards"].verdicts[0].id == "law.atom_balance"
    assert out["guards"].verdicts[0].severity == Severity.PASS
    assert any(r.survived and k != net.root
               for k, r in out["realized"]["states"].items())


def test_the_relaxation_settings_reach_the_descents_of_artn(monkeypatch):
    slab = _hydroxylated()
    net = half_reaction_network(slab, TICL4, max_depth=1)
    given = {}

    def realized(*args, **kwargs):
        return dict(states={}, levels_eV=dict.fromkeys(net.states, 0.0),
                    guards=GuardReport("none"))

    def explored_from(*args, **kwargs):
        given.update(kwargs)
        return dict(guards=GuardReport("none"))

    monkeypatch.setattr(compute_surface, "realize_network", realized)
    monkeypatch.setattr(compute_surface, "artn_exploration", explored_from)
    explore_network(net, slab, {}, None, bands=False, artn_states=[net.root],
                    settings=RELAX)
    assert given["relax_settings"] is RELAX
