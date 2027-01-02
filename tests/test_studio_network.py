"""The steps of a workflow about reaction networks, on toy potentials."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.io import read, write
from every_case import every
from pair_morse import PairMorse

from srxnkit import networks
from srxnkit.export.msdep_handoff import validate_handoff
from srxnkit.geometry.state_structures import species_of
from srxnkit.networks import half_reaction_network, released_molecules
from srxnkit.studio import network as studio_network
from srxnkit.studio import runner as studio_runner
from srxnkit.studio import workflow as studio_workflow
from srxnkit.studio.workflow import validated_workflow

TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [1.27, 1.27, 1.27], [-1.27, -1.27, 1.27],
                                  [-1.27, 1.27, -1.27], [1.27, -1.27, -1.27]])
HALIDES = {("Cl", "H"): (4.4, 2.0, 1.27), ("Br", "H"): (4.2, 1.9, 1.41)}


def workflow(*steps):
    return dict(schema_version="srxnkit.workflow.v1", name="network", out_dir="runs/made",
                steps=[dict(task=t, parameters=p) for t, p in steps])


def hydroxylated():
    slab = fcc111("Al", size=(3, 3, 2), vacuum=8.0)
    slab.info = {}
    tops = np.flatnonzero(slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1)
    for i in (tops[0], tops[4]):
        x = slab.positions[i]
        slab += Atoms("OH", positions=[x + [0, 0, 1.9], x + [0, 0, 2.87]])
    return slab


def test_what_a_step_releases_gets_a_structure():
    network = half_reaction_network(hydroxylated(), TICL4, max_depth=2)
    found = released_molecules(network, hydroxylated(), {"Cl4Ti": TICL4})
    ledger = {k for s in network.states.values() for k in s.ledger}
    assert set(found) == {"Cl4Ti", "ClH"} and {species_of(m) for m in found.values()} == ledger
    assert found["ClH"].get_distance(0, 1) == pytest.approx(1.3, abs=0.1)
    assert not found["ClH"].pbc.any()


def test_a_network_on_the_lower_side_is_built_below(tmp_path):
    slab = hydroxylated()
    slab.positions[:, 2] *= -1
    write(tmp_path / "slab.extxyz", slab)
    write(tmp_path / "ticl4.extxyz", TICL4)
    assert studio_runner.run_workflow(workflow(("reaction_network", dict(
        mode="half_reaction", slab="slab.extxyz", molecule="ticl4.extxyz", side="bottom"))),
        tmp_path)
    states = read(tmp_path / "runs/made/structures/step0_structures.extxyz", ":")[1:]
    assert states and all(a.positions[a.symbols == "Ti", 2] < slab.positions[:18, 2].min()
                          for a in states)


@pytest.fixture
def exchange(tmp_path, monkeypatch):
    """HCl + Br -> HBr + Cl on Morse pairs: runs the network and its barriers."""
    write(tmp_path / "hcl.extxyz", Atoms("HCl", [(0, 0, 0), (0, 0, 1.27)]))
    write(tmp_path / "br.extxyz", Atoms("Br", [(0, 0, 0)]))

    def loaded(files, spec, device):
        files.potentials.append(dict(name=spec))
        return SimpleNamespace(calculator=PairMorse(
            HALIDES, {"H": 1, "Cl": 1, "Br": 1}, k_valence=5.0))
    monkeypatch.setattr(studio_network, "loaded_calculator", loaded)
    monkeypatch.setattr(studio_workflow, "_installed", lambda package: True)

    def run(**given):
        steps = [("reaction_network", dict(
                    mode="gas_phase", molecule="hcl.extxyz", second_molecule="br.extxyz",
                    families="bond_change", include_radicals=True)),
                 ("network_barriers", dict(calculator="emt", n_images=5, **given)),
                 ("export_handoff", dict(system="HCl + Br"))]
        assert studio_runner.run_workflow(workflow(*steps), tmp_path)
        out = tmp_path / "runs/made"
        made = [json.loads((out / f"data/{n}.json").read_text(encoding="utf-8"))
                for n in ("results", "handoff")]
        said = {v["id"]: v for v in made[0]["verdicts"]}
        return out, made[0]["steps"][1], said["network.barriers"], made[1]
    return run


def test_each_step_has_its_barrier_or_the_reason(exchange):
    out, found, said, handoff = exchange(identity="bond_graph", connect_intermediates=True)
    dissociated, exchanged, bound = found["steps"]
    assert "uphill" in dissociated["outcome"] and "no minimum" in bound["outcome"]
    assert dissociated["barrier_eV"] is None and not dissociated["trusted"]
    assert exchanged["trusted"] and exchanged["outcome"] == "several steps, the highest saddle"
    assert exchanged["barrier_eV"] == pytest.approx(1.6, abs=0.1)
    assert exchanged["reverse_barrier_eV"] == pytest.approx(1.4, abs=0.1)
    assert (found["bands"], found["trusted"], said["severity"]) == (1, 1, "PASS")
    saddle, = read(out / "structures/step1_saddles.extxyz", ":")
    assert saddle.info["barrier_eV"] == pytest.approx(exchanged["barrier_eV"])
    assert len(read(out / "structures/step1_states.extxyz", ":")) == 3
    # once in the hand-off file, with the energies, and not passed without the wavenumbers
    assert not validate_handoff(handoff) and len(handoff["reactions"]) == 3
    step = handoff["reactions"][1]
    assert step["Ea_fwd_eV"] == pytest.approx(exchanged["barrier_eV"], abs=1e-6)
    assert not step["converged"]


def test_a_refined_step_is_of_the_accurate_calculator(exchange, monkeypatch):
    refine = networks.refine_network_bands

    def as_one_step(bands, *args, **options):
        return refine({k: dict(b, elementary=True) for k, b in bands.items()}, *args, **options)
    monkeypatch.setattr(networks, "refine_network_bands", as_one_step)
    _, found, _, _ = exchange(refine_calculator="mace:medium")
    assert [r["calculator"] for r in found["steps"]] == ["emt", "mace:medium", "emt"]
    assert [c["name"] for c in found["calculators"]] == ["emt", "mace:medium"]
    assert found["steps"][1]["barrier_eV"] == pytest.approx(1.6, abs=0.1)


def test_the_top_of_a_band_is_no_barrier(exchange):
    """The saddle leads to a complex that turned: not the ends asked for."""
    out, found, said, handoff = exchange()
    row = found["steps"][1]
    assert row["barrier_eV"] and not row["trusted"] and row["failure"] and row["outcome"].startswith("not one step")
    assert said["severity"] == "WARN" and "*->S2" in said["detail"]
    assert not (out / "structures/step1_saddles.extxyz").exists()
    assert handoff["reactions"][1]["Ea_fwd_eV"] is None


@every("steps, message", [
    ([], "made by the steps before"),
    ([("step", 0)], "made by that step"),
    ([("step", 7)], "made by that step"),
])
def test_barriers_need_a_network(steps, message, tmp_path):
    slab = ("generate_slabs", dict(element="Cu", crystal="fcc", a_A=3.6))
    with pytest.raises(ValueError, match=message):
        validated_workflow(workflow(slab, ("network_barriers", dict(steps))), tmp_path)
