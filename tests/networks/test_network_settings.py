"""Settings of the network functions given as one record are those given as
keywords, name for name."""

from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, fields

import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT

from srxnkit.networks import (
    CoadsorptionSettings,
    CoreactantSettings,
    EnumerationSettings,
    GasBandSettings,
    GasExplorationSettings,
    HalfReactionSettings,
    SurfaceBandSettings,
    SurfaceExplorationSettings,
    coadsorbed_network,
    coreactant_network,
    enumerate_network,
    explore_gas_network,
    explore_network,
    gas_network_bands,
    gas_phase_network,
    half_reaction_network,
    network_bands,
)

BOTH = [(enumerate_network, EnumerationSettings),
        (half_reaction_network, HalfReactionSettings),
        (coreactant_network, CoreactantSettings),
        (coadsorbed_network, CoadsorptionSettings),
        (network_bands, SurfaceBandSettings),
        (gas_network_bands, GasBandSettings),
        (explore_network, SurfaceExplorationSettings),
        (explore_gas_network, GasExplorationSettings)]
#: what belongs to the structures or the network at hand, or to the run
NO_SETTING = {"root", "templates", "framework", "permutations", "reactive", "proximity",
              "slab", "precursor", "coreactant", "molecules", "centers", "network",
              "touching_atoms", "exchanges", "realized", "calculator", "edges", "normal", "artn_states", "tag", "options",
              "roles", "workdir", "resume"}


@every("function, record", BOTH)
def test_the_keywords_and_the_record_have_the_same_names_and_defaults(function, record):
    """``center`` is a setting where it names an element, and an atom's index in
    a half-reaction."""
    apart = NO_SETTING | ({"center"} if record is HalfReactionSettings else set())
    keywords = {name: p.default for name, p in inspect.signature(function).parameters.items()
                if name not in apart}
    assert keywords == {f.name: f.default for f in fields(record)}


def _hydroxyls():
    """Two Si-O-H beside each other in a periodic plane."""
    x = [(0, 0, 0), (0, 0, 1.65), (0, 0.9, 1.95), (3.0, 0, 0), (3.0, 0, 1.65), (3.0, 0.9, 1.95)]
    return Atoms("SiOHSiOH", positions=x, cell=[9, 9, 20], pbc=[True, True, False])


def _methylated():
    """A methyl on one atom of two layers of aluminum."""
    slab = fcc111("Al", size=(2, 2, 2), vacuum=8.0)
    c = slab.positions[-1] + [0, 0, 1.97]
    return slab + Atoms("CH3", positions=[c, c + [1.03, 0, 0.36], c + [-0.51, 0.89, 0.36],
                                          c + [-0.51, -0.89, 0.36]])


@every("function, record, structures, given", [
    (half_reaction_network, HalfReactionSettings,
     lambda: (_hydroxyls(), molecule("SiCl4")), dict(max_depth=1, reach_A=4.0)),
    (coreactant_network, CoreactantSettings,
     lambda: (_methylated(), molecule("H2O")), dict(max_depth=1, symmetry=False)),
    (coadsorbed_network, CoadsorptionSettings,
     lambda: (_hydroxyls(), [molecule("SiCl4"), molecule("H2O")]),
     dict(max_depth=2, include_decomposition=False, verify_keys=True))])
def test_the_record_gives_the_network_of_the_keywords(function, record, structures, given):
    by_keyword = function(*structures(), **given)
    by_record = function(*structures(), options=record(**given))
    by_default = function(*structures())
    assert len(by_keyword.states) > 1
    assert by_keyword.states == by_record.states and by_keyword.edges == by_record.edges
    assert by_keyword.verdicts == by_record.verdicts
    assert by_default.states != by_record.states          # the settings do something


def test_the_record_explores_a_network_as_the_keywords_do():
    network = gas_phase_network(molecule("H2O"), max_depth=0)
    given = dict(bands=False, max_step_eV=1.0)
    outs = [explore_gas_network(network, [molecule("H2O")], EMT(), **how)
            for how in (given, dict(options=GasExplorationSettings(**given)))]
    levels = [out["realized"]["levels_eV"] for out in outs]
    assert levels[0] == levels[1] and outs[0].get("bands") is None


@every("explore, stage, record, bands", [
    (explore_network, "compute_surface.network_bands", SurfaceExplorationSettings,
     SurfaceBandSettings),
    (explore_gas_network, "compute_gas.gas_network_bands", GasExplorationSettings,
     GasBandSettings)])
def test_exploring_gives_its_bands_every_setting(monkeypatch, explore, stage, record, bands):
    """No setting of the bands is lost on the way to them."""
    module = f"srxnkit.networks.{stage.partition('.')[0]}"
    given = dict(families=("other",), refine=None, identity="bond_graph", n_workers=2)
    given |= (dict(separation_A=2.5, separation_tries=5) if bands is GasBandSettings else
              dict(lift_A=0.5, lift_tries=2))
    seen = []
    monkeypatch.setattr(f"srxnkit.networks.{stage}", lambda *args, options, **run: seen.append(options))
    monkeypatch.setattr(f"{module}.explored", lambda network, realize, run_bands, *args, **run:
                        run_bands(network, dict(states={})))
    explore(None, None, *[{}] * (explore is explore_network), None, **given)
    assert issubclass(record, bands) and isinstance(seen[0], bands)
    assert {name: getattr(seen[0], name) for name in given} == given


@every("record", [r for _, r in BOTH])
def test_a_record_refuses_what_cannot_be_done_and_does_not_change(record):
    names = {f.name for f in fields(record)}
    wrong = dict(max_depth=-1) if "max_depth" in names else dict(refine="newton")
    with pytest.raises(ValueError, match=next(iter(wrong))):
        record(**wrong)
    with pytest.raises(FrozenInstanceError):
        setattr(record(), next(iter(names)), None)
