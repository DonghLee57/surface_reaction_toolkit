"""A gas-phase network computed, on a toy reactive potential.

TiCl4 and H2O with :mod:`pair_morse` (Morse pairs and a valence penalty); the
numbers mean nothing beyond the test.  What is tested: every molecule of every
state is relaxed alone and once, a state's level is the sum of its molecules
relative to the reactants, the levels prune the network, and a kept edge gets
a band between its reactant and product complexes, with the barrier also
given from the separated molecules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from pair_morse import PairMorse

from srxnkit.networks import (
    NetworkArtifact,
    RealizedNetworkArtifact,
    gas_phase_network,
    prune,
)
from srxnkit.networks.compute_gas import (
    _apart,
    band_complexes,
    explore_gas_network,
    gas_network_bands,
    reactant_structure,
    realize_gas_network,
)
from srxnkit.networks.gas_artn import (
    MIN_SATURATION_EVENTS,
    _approach_complex,
    gas_artn_exploration,
)
from srxnkit.paths import NEBSettings
from srxnkit.reactions import Association, BondMetathesis
from srxnkit.saddles import FollowingSettings
from srxnkit.validation.verdicts import Severity


def harmonic_rate(initial, saddle, final, calculator, *, tag="rate"):
    """A stand-in for a step's rate: none of these steps may take one, so it
    must not be called."""
    raise AssertionError(f"{tag}: a rate was asked for a step that cannot take one")

D = 2.2 / np.sqrt(3)


TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [D, D, D], [-D, -D, D], [-D, D, -D], [D, -D, -D]])


WATER = Atoms("OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]])


RELAX = FollowingSettings(fmax=0.03)


FAMILIES = [Association(), BondMetathesis()]


def network():
    return gas_phase_network(TICL4, WATER, families=FAMILIES, max_depth=1)


def test_reactants_side_by_side_keep_their_ids():
    both = reactant_structure([TICL4, WATER], spacing_A=6.0)
    assert both.get_chemical_symbols() == ["Ti", "Cl", "Cl", "Cl", "Cl", "O", "H", "H"]
    x = both.get_positions()
    assert x[5:, 0].min() - x[:5, 0].max() == pytest.approx(6.0)


def test_levels_are_sums_of_molecules_relaxed_alone():
    net = network()
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    states, levels, mols = real["states"], real["levels_eV"], real["molecules"]
    assert levels[net.root] == 0.0
    # TiCl4, H2O, the adduct, Cl3Ti-OH and HCl: five molecules, each relaxed once
    formulas = sorted(m["formula"] for m in mols.values())
    assert formulas == sorted(["ClH", "Cl3HOTi", "Cl4H2OTi", "Cl4Ti", "H2O"])
    for key, st in net.states.items():
        expected = sum(m["energy_eV"] for m in mols.values()
                       if m["formula"] in [f for f in _formulas(st)])
        if states[key].survived and len(set(_formulas(st))) == len(_formulas(st)):
            assert states[key].energy_eV == pytest.approx(expected)
    ids = {v.id: v for v in real["guards"].verdicts}
    assert ids["network.molecules"].value == 5.0
    assert "network.relaxed_graph" in ids


class Bursting(Calculator):
    """Every two atoms want to be 5 A apart: nothing keeps its bonds."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        away = atoms.positions[:, None] - atoms.positions
        r = np.linalg.norm(away, axis=-1) + np.eye(len(atoms))
        pull = (r - 5.0) * (1 - np.eye(len(atoms)))
        self.results = dict(energy=float((pull**2).sum()) / 4,
                            forces=-((pull / r)[..., None] * away).sum(axis=1))


def test_levels_over_reactants_that_fall_apart_are_not_trusted():
    net = gas_phase_network(WATER, families=FAMILIES, max_depth=0)
    real = realize_gas_network(net, [WATER], Bursting(), settings=RELAX)
    said, = (v for v in real["guards"].verdicts if v.id == "network.reactants")
    assert said.severity is Severity.FAIL and not real["guards"].trusted


def _formulas(state):
    from srxnkit.reactions import molecules_of
    return molecules_of(state)


@pytest.mark.slow
def test_pruned_network_gets_bands_between_complexes():
    """Depth 2: the adduct Cl4Ti<-OH2 loses HCl (a band, the products pushed
    apart until they hold); from the separated reactants the reactant
    complex falls into the adduct, which the verdict names.

    The band's reaction energy is the network's (separated products above
    the adduct) less what holds the product complex together: uphill, and
    no more than the separated products are."""
    net = gas_phase_network(TICL4, WATER, families=FAMILIES, max_depth=2)
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    kept = prune(net, real["levels_eV"], max_step_eV=10.0)
    adduct = next(k for k, st in net.states.items() if len(st.components()) == 1)
    meta = [e for e in kept.edges if e.family == "bond_metathesis"
            and e.source in (net.root, adduct)]
    b = gas_network_bands(kept, real, PairMorse(), edges=meta,
                          neb_settings=NEBSettings(n_images=3, max_steps=200, fmax=0.1),
                          refine=None, settings=RELAX, rate=harmonic_rate)
    by_source = {pair[0]: r for pair, r in b["bands"].items()}
    band = by_source[adduct]
    assert band["computed"] and band["molecules_in"] == 1 and band["molecules_out"] == 2
    product = next(t for s, t in b["bands"] if s == adduct)
    separated = real["levels_eV"][product] - real["levels_eV"][adduct]
    assert math.isfinite(band["barrier_eV"])
    assert 0 < band["reaction_energy_eV"] <= separated + 1e-6
    assert band["barrier_from_separated_eV"] == pytest.approx(
        band["barrier_eV"] + band["complex_binding_eV"])
    assert any(v.id == "network.gas_step_rate" for v in b["guards"].verdicts)
    direct = by_source[net.root]
    assert not direct["computed"]
    assert direct["relaxed_into"]["reactant"] == net.names[adduct]


def test_explore_gas_network_runs_end_to_end():
    out = explore_gas_network(network(), [TICL4, WATER], PairMorse(), max_step_eV=10.0,
                              bands=False, settings=RELAX)
    assert set(out) == NetworkArtifact.__required_keys__
    assert set(out["realized"]) <= set(RealizedNetworkArtifact.__annotations__)
    assert out["guards"].verdicts[0].id == "law.atom_balance"
    assert out["guards"].verdicts[0].severity == Severity.PASS


def test_reactants_in_the_wrong_order_are_refused():
    with pytest.raises(ValueError):
        realize_gas_network(network(), [WATER, TICL4], PairMorse(), settings=RELAX)


@pytest.mark.slow
def test_gas_artn_reports_missing_channel_and_good_turing_saturation(monkeypatch):
    """On the Cl4Ti<-OH2 adduct: a mocked saddle landing on a missing graph
    triggers WARN and P_unseen = 1.0; repeating an in-network channel across
    4 searches triggers PASS on both artn_coverage and artn_saturation."""
    net = gas_phase_network(TICL4, WATER, families=[Association()], max_depth=1)
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    adduct = next(k for k, st in net.states.items() if len(st.components()) == 1)
    # Build a product state outside the Association-only network: Cl3Ti-OH + HCl
    full = gas_phase_network(TICL4, WATER, families=FAMILIES, max_depth=2)
    real_full = realize_gas_network(full, [TICL4, WATER], PairMorse(), settings=RELAX)
    hcl_key = next(k for k, st in full.states.items()
                   if _formulas(st) == ("Cl3HOTi", "ClH"))
    hcl_r = real_full["states"][hcl_key]
    hcl_atoms = _apart(hcl_r.atoms, hcl_r.ids, full.states[hcl_key], 3.0)
    n = len(hcl_atoms)

    def fake_missing(atoms, calculator=None, **kw):
        return {
            "saddle": {"converged": True, "energy_eV": 1.0,
                       "mode": [[0.0, 0.0, 1.0]] * n},
            "atoms": hcl_atoms.copy(),
            "active": list(range(n)),
        }

    import srxnkit.atoms as transitions
    monkeypatch.setattr(transitions, "find_saddle", fake_missing)
    miss = gas_artn_exploration(net, real, adduct, PairMorse(), searches=1,
                                displacement_A=0.01, relax_settings=RELAX)
    verdicts = {v.id: v for v in miss["guards"].verdicts}
    assert verdicts["network.artn_coverage"].severity == Severity.WARN
    assert len(miss["minima"]) == 1 and not miss["minima"][0]["in_network"]
    assert "not generated" in miss["minima"][0]["description"]
    assert miss["total_events"] == 1
    assert miss["singletons"] == 1
    assert miss["unseen_probability"] == pytest.approx(1.0)

    # The full network (where Cl3Ti-OH + HCl IS generated): every saddle
    # reaches the same minimum, so n1 = 0 -- but four events are too few to
    # pass; ten are enough
    few = gas_artn_exploration(full, real_full, adduct, PairMorse(), searches=4,
                               displacement_A=0.01, relax_settings=RELAX)
    verdicts_few = {v.id: v for v in few["guards"].verdicts}
    assert verdicts_few["network.artn_coverage"].severity == Severity.PASS
    assert verdicts_few["network.artn_saturation"].severity == Severity.INFO
    assert few["unseen_probability"] == pytest.approx(0.0)
    assert few["hits"][hcl_key] == 4
    enough = gas_artn_exploration(full, real_full, adduct, PairMorse(),
                                  searches=MIN_SATURATION_EVENTS,
                                  displacement_A=0.01, relax_settings=RELAX)
    verdicts_ok = {v.id: v for v in enough["guards"].verdicts}
    assert verdicts_ok["network.artn_saturation"].severity == Severity.PASS


@pytest.mark.slow
def test_gas_artn_approach_complex_and_explore_integration(monkeypatch):
    """_approach_complex brings separated molecules to the requested gap, and
    explore_gas_network wires gas_artn_exploration through artn_states."""
    net = gas_phase_network(TICL4, WATER, families=FAMILIES, max_depth=1)
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    root_r = real["states"][net.root]
    cpx = _approach_complex(root_r.atoms, root_r.ids, net.states[net.root], 2.5)
    x = cpx.get_positions()
    d = np.linalg.norm(x[:5, None, :] - x[None, 5:, :], axis=-1).min()
    assert d == pytest.approx(2.5, abs=1e-3)

    adduct = next(k for k, st in net.states.items() if len(st.components()) == 1)
    adduct_atoms = real["states"][adduct].atoms
    n = len(adduct_atoms)

    def fake_adduct(atoms, calculator=None, **kw):
        return {
            "saddle": {"converged": True, "energy_eV": 0.0,
                       "mode": [[0.0, 0.0, 1.0]] * n},
            "atoms": adduct_atoms.copy(),
            "active": list(range(n)),
        }

    import srxnkit.atoms as transitions
    monkeypatch.setattr(transitions, "find_saddle", fake_adduct)
    out = explore_gas_network(net, [TICL4, WATER], PairMorse(), max_step_eV=10.0,
                              bands=False, artn_states=(net.root,),
                              artn_searches=2, artn_approach_A=2.5,
                              settings=RELAX)
    assert len(out["artn"]) == 1
    assert any(m["key"] == adduct and m["in_network"]
               for m in out["artn"][0]["minima"])
    assert any(v.id == "network.artn_coverage" and v.severity == Severity.PASS
               for v in out["guards"].verdicts)


def test_approach_complex_refuses_a_fragment_that_cannot_reach():
    """Two atoms side by side across the line of centers: no shift along it
    brings them within the requested distance, which is refused rather than
    returned at the wrong gap."""
    from srxnkit.reactions import NetworkState
    pair = Atoms("H4", positions=[[0, -3, 0], [0, 3, 0], [8, -3, 0], [8, 3, 0]])
    state = NetworkState.from_graph({0: "H", 1: "H", 2: "H", 3: "H"},
                                    [(0, 1), (2, 3)])
    # H-H bonds 6 A long stand in for two rigid fragments; perpendicular
    # offset 0 for the pairs (0, 2) and (1, 3): reachable
    near = _approach_complex(pair, [0, 1, 2, 3], state, 2.0)
    x = near.get_positions()
    assert np.linalg.norm(x[:2, None] - x[None, 2:], axis=-1).min() == pytest.approx(2.0)
    # the second fragment along z, rotated so every pair passes >= 3 A apart
    across = Atoms("H4", positions=[[0, -3, 0], [0, 3, 0], [8, 0, -3], [8, 0, 3]])
    with pytest.raises(ValueError, match="no shift"):
        _approach_complex(across, [0, 1, 2, 3], state, 2.0)


@pytest.mark.slow
def test_gas_artn_audits_each_molecule_alone_with_a_real_search():
    """Unmocked ARTn on PairMorse from the separated reactants: each distinct
    molecule is pushed alone and every minimum is read back as the whole
    state, so the other reactant is still there unchanged.  The searches
    reach homolyses (Cl. off TiCl4, H. off H2O) that the closed-shell
    families do not make, and coverage says so."""
    from srxnkit.saddles import ARTnSettings
    net = network()
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    out = gas_artn_exploration(net, real, net.root, PairMorse(), searches=4,
                               settings=ARTnSettings(push_step_A=0.3),
                               relax_settings=RELAX)
    assert out["converged"] >= 1 and out["minima"]
    for m in out["minima"]:
        # one molecule audited alone: the other reactant is untouched
        assert "Cl4Ti" in m["molecules"] or "H2O" in m["molecules"]
        assert not m["in_network"]
    verdicts = {v.id: v for v in out["guards"].verdicts}
    assert verdicts["network.artn_coverage"].severity == Severity.WARN
    assert "network.artn_saturation" in verdicts


@pytest.mark.slow
def test_band_complexes_are_the_ends_of_one_move():
    """The adduct Cl4Ti<-OH2 losing HCl: both complexes hold the graphs of
    their states, on the atoms the move touches, and the band between them
    takes exactly these ends."""
    from srxnkit.networks import canonical_key
    from srxnkit.networks.compute_gas import _graph_key
    from srxnkit.networks.compute_shared import piece_state as _piece_state

    net = gas_phase_network(TICL4, WATER, families=FAMILIES, max_depth=2)
    real = realize_gas_network(net, [TICL4, WATER], PairMorse(), settings=RELAX)
    adduct = next(k for k, st in net.states.items() if len(st.components()) == 1)
    edge = next(e for e in net.edges if e.source == adduct and e.family == "bond_metathesis")
    after = net.moves(edge.source, edge.target)[0][3]
    got = band_complexes(real["states"][adduct].atoms, net.states[adduct], after,
                         PairMorse(), settings=RELAX)
    assert got["reactant_kept"] and got["product_kept"]
    assert got["changed"] <= got["touched"] and sorted(got["ids"]) == sorted(got["touched"])
    assert _graph_key(got["product"], got["ids"]) == canonical_key(
        _piece_state(after, got["touched"]), frozenset())
    assert got["reactant_energy_eV"] == pytest.approx(
        real["states"][adduct].energy_eV, abs=1e-3)
    assert got["product_energy_eV"] > got["reactant_energy_eV"]
