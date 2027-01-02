"""Potentials by name, what is said when spin or a package is missing, and a barrier taken
from one calculator to another.  No machine-learned potential is loaded."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")

from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from bound_precursors import TMA, bound

from srxnkit.atoms import (
    QUICK_DESCENT,
    RefinedPathArtifact,
    find_saddle,
    load_umlip,
    refine_barrier_with_calculator,
    relax_to_minimum,
    spin_coverage,
)
from srxnkit.networks import (
    compute_shared,
    decomposition_network,
    read_bands,
    refine_network_bands,
    refined_bands,
)
from srxnkit.networks.compute_shared import BandEnds, edge_bands, spin_verdicts
from srxnkit.numerics import calculator_parallel_safe, calculator_workers
from srxnkit.saddles import EigenvectorFollowingSettings
from srxnkit.validation.provenance import calculator_record
from srxnkit.validation.transition_checks import connects_endpoints
from srxnkit.validation.verdicts import GuardReport, Severity, Verdict


class LiftedEMT(Calculator):
    """EMT and a spring that pulls the last atom to a height: another surface, with the
    saddle and the barrier elsewhere."""

    implemented_properties = ("energy", "forces")

    def __init__(self, device="cpu", stiffness=0.0, height_A=0.0):
        super().__init__()
        self.device, self.stiffness, self.height_A = device, stiffness, height_A
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        plain = atoms.copy()
        plain.calc = EMT()
        off = atoms.positions[-1, 2] - self.height_A
        forces = plain.get_forces(apply_constraint=False)
        forces[-1, 2] -= self.stiffness * off
        self.results = dict(energy=plain.get_potential_energy() + self.stiffness * off**2 / 2,
                            forces=forces)


def not_a_calculator_with_a_device():
    return EMT()


# --- by name -------------------------------------------------------------------

def test_emt_and_a_calculator_of_ones_own():
    handle = load_umlip("emt")
    assert (handle.backend, handle.device, handle.spin_polarized) == ("emt", "cpu", False)
    assert calculator_record(handle.calculator)["model"] == handle.provenance
    assert json.dumps(handle.provenance) and handle.provenance["package"] == "ase"
    own = load_umlip(f"{__name__}:LiftedEMT", stiffness=0.5)
    assert own.calculator.stiffness == 0.5 and own.provenance["settings"] == {"stiffness": 0.5}
    assert own.model == "LiftedEMT" and own.device == "cpu"


@every("spec, error, says", [
    ("nothing", ValueError, "no potential 'nothing'"),
    ("emt:medium", ValueError, "one model"),
    ("no_such_package.calc:Potential", ImportError, "no_such_package"),
    (f"{__name__}:Missing", TypeError, "nothing callable"),
])
def test_what_cannot_be_loaded(spec, error, says):
    with pytest.raises(error, match=says):
        load_umlip(spec)


def test_a_device_nothing_takes():
    with pytest.raises(ValueError, match="takes no device"):
        load_umlip(f"{__name__}:not_a_calculator_with_a_device", device="cuda")


def _installed(monkeypatch, **modules):
    """Stand-ins for packages, ``{module with __ for a dot: what is in it}``."""
    for name, inside in modules.items():
        dotted = name.replace("__", ".")
        for k in range(1, dotted.count(".") + 2):
            part = ".".join(dotted.split(".")[:k])
            module = sys.modules.get(part)
            if not isinstance(module, ModuleType) or not hasattr(module, "stand_in"):
                module = ModuleType(part)
                module.stand_in, module.__path__, module.__version__ = True, [], "1.2"
                monkeypatch.setitem(sys.modules, part, module)
        vars(sys.modules[dotted]).update(inside)


class Given(Calculator):
    """Keeps what it was made with."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.given = args, kwargs


def test_what_each_package_is_given(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True)
    _installed(monkeypatch, torch=dict(cuda=cuda),
               sevenn__calculator=dict(SevenNetCalculator=Given),
               sevenn__util=dict(get_available_pretrained_models=lambda: [
                   "7net-nano-5.5", "7net-nano-6.0", "7net-mf-ompa", "7net-0"]),
               mace__calculators=dict(mace_mp=Given),
               mattersim__forcefield=dict(MatterSimCalculator=Given),
               chgnet__model__dynamics=dict(CHGNetCalculator=Given),
               chgnet__model__model=dict(CHGNet=SimpleNamespace(
                   load=lambda model_name: f"weights of {model_name}")),
               torch_dftd__torch_dftd3_calculator=dict(TorchDFTD3Calculator=Given))
    nano = load_umlip("sevennet:7net-nano")
    assert nano.model == "7net-nano-6.0" and nano.device == "cuda"
    assert nano.provenance["version"] == "1.2" and "modal" not in nano.calculator.given
    several = load_umlip("sevennet:7net-mf-ompa", device="cpu")
    assert several.calculator.given == dict(device="cpu", modal="mpa")
    assert load_umlip("sevennet:7net-mf-ompa", modal="omat24").provenance["settings"] == {
        "modal": "omat24"}
    mace = load_umlip("mace:mp-0b3", device="cpu", default_dtype="float32", dispersion="pbe")
    potential, d3 = mace.calculator.mixer.calcs
    assert potential.given == dict(model="medium-0b3", device="cpu", default_dtype="float32")
    assert d3.given == dict(xc="pbe", damping="bj", device="cpu")
    assert mace.dispersion == "pbe" and mace.provenance["dispersion"] == "pbe"
    assert load_umlip("mattersim:small.pth").calculator.given["load_path"] == "small.pth"
    assert load_umlip("chgnet:0.3.0").calculator.given["model"] == "weights of 0.3.0"


# --- guardrails ----------------------------------------------------------------

@every("device", ["cuda", "cuda:1", "mps", "dml"])
def test_one_process_on_a_graphics_card(device):
    handle = load_umlip(f"{__name__}:LiftedEMT", device=device)
    assert not calculator_parallel_safe(handle.calculator)
    with pytest.warns(UserWarning, match=device):
        assert handle.workers(8) == 1
    # by its record alone, for one that does not say where it runs
    handle.calculator.device = None
    with pytest.warns(UserWarning, match=device):
        assert calculator_workers(handle.calculator, 8) == 1
    assert load_umlip("emt").workers(4) == 4


def test_radicals_without_spin_are_reported():
    network = decomposition_network(bound(TMA), include_radicals=True)
    plain = load_umlip("emt")
    verdict, = spin_verdicts(network, plain.calculator)
    assert verdict.id == "mlip.spin_coverage" and verdict.severity is Severity.FAIL
    assert verdict.blind_to == "spin polarization and radical open-shell electronic states"
    assert "homolysis" in verdict.detail and verdict.value == 1
    with_spin = load_umlip("emt", spin_polarized=True)
    assert spin_verdicts(network, with_spin.calculator)[0].severity is Severity.PASS
    assert spin_verdicts(network, EMT())[0].severity is Severity.INFO
    assert not spin_verdicts(decomposition_network(bound(TMA)), plain.calculator)
    # also where the bands are computed, whether or not a state survived
    survived = {k: SimpleNamespace(survived=True, atoms=None) for k in network.states}
    bands = edge_bands(network, survived, lambda *_: {}, plain.calculator)
    assert [v.id for v in bands["guards"].verdicts] == ["mlip.spin_coverage", "network.computed"]
    assert spin_coverage(plain, []).ok


# --- from a fast calculator to another ------------------------------------------

@pytest.fixture(scope="module")
def hop():
    """Au from hollow to hollow on Al(100), by EMT."""
    slab = fcc100("Al", size=(2, 2, 2))
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.center(axis=2, vacuum=5.0)
    slab.set_constraint(FixAtoms(range(4)))
    half = slab.cell[0, 0] / 2
    initial = relax_to_minimum(slab, EMT(), verify=False)["atoms"]
    moved = initial.copy()
    moved.positions[-1, 0] += half
    top = initial.copy()
    top.positions[-1] += [half / 2, 0.02, 0.4]
    direction = np.zeros((len(slab), 3))
    direction[-1, 0] = 1.0
    return find_saddle(top, EMT(), initial=initial, final=moved, direction=direction,
                       method="eigenvector", verify=False, descend=False), initial, moved


def _pulled(top):
    return LiftedEMT(stiffness=0.8, height_A=top.positions[-1, 2] + 0.5)


def test_a_barrier_is_taken_to_another_calculator(hop, tmp_path):
    step, initial, final = hop
    accurate = _pulled(step["atoms"])
    got = refine_barrier_with_calculator(step, accurate, fast_calculator=EMT(),
                                         initial=initial, final=final, workdir=tmp_path)
    assert got["trusted"] and got["saddle"]["converged"] and got["saddle"]["fmax"] <= 0.03
    assert got["verification"]["order"] == 1
    assert {side["reached"] for side in got["descent"].values()} == {"initial", "final"}
    both = got["comparison"]
    assert both["fast"]["initial_barrier_eV"] == pytest.approx(step["initial_barrier_eV"])
    assert both["refined"]["initial_barrier_eV"] == got["initial_barrier_eV"]
    assert abs(both["change_eV"]["initial_barrier"]) > 0.02 and both["saddle_moved_A"] > 0.02
    assert got["initial_barrier_eV"] == pytest.approx(got["final_barrier_eV"], abs=2e-3)
    assert set(got) == set(RefinedPathArtifact.__annotations__)
    assert len(got["images"]) == len(got["start_images"]) == 3
    assert json.loads((tmp_path / "refined_transition_state.json").read_text(
        encoding="utf-8"))["comparison"]["refined"]["calculator"] == "LiftedEMT"
    # the saddle is one of the accurate calculator, by its own forces
    check = got["atoms"].copy()
    check.calc = _pulled(step["atoms"])
    assert np.linalg.norm(check.get_forces(), axis=1).max() <= 0.03


def test_the_fast_hessian_spares_the_accurate_calculator(hop):
    step, initial, final = hop
    calls = {}
    for name, fast in (("own", None), ("fast", EMT())):
        got = refine_barrier_with_calculator(step, _pulled(step["atoms"]), initial=initial,
                                             final=final, fast_calculator=fast,
                                             descent_settings=QUICK_DESCENT)
        assert got["trusted"] and max(s["force_calls"] for s in got["descent"].values()) < 45
        calls[name] = got["comparison"]["force_calls"], got["initial_barrier_eV"]
    assert calls["fast"][0]["saddle"] < calls["own"][0]["saddle"] / 2
    assert calls["fast"][0]["fast_hessian"] == 30 and calls["own"][0]["fast_hessian"] == 0
    assert calls["fast"][1] == pytest.approx(calls["own"][1], abs=2e-3)


def test_a_search_out_of_steps_begins_again_and_radicals_are_noted(hop):
    step, initial, final = hop
    got = refine_barrier_with_calculator(
        dict(step, images=[initial, step["atoms"], final]), load_umlip("emt"),
        initial_hessian=np.eye(15), open_shell=True,
        settings=EigenvectorFollowingSettings(fmax=1e-4, max_steps=2))
    assert "started again" in got["saddle"]["reason"] or got["saddle"]["converged"]
    spin, = (v for v in got["guards"]["verdicts"] if v["id"] == "mlip.spin_coverage")
    assert "spin" in spin["blind_to"]
    with pytest.raises(ValueError, match="no images"):
        refine_barrier_with_calculator(step, EMT())
    with pytest.raises(ValueError, match="15 active coordinates"):
        refine_barrier_with_calculator(step, EMT(), initial=initial, final=final,
                                       initial_hessian=np.eye(3))


def test_a_band_whose_ends_became_other_states_is_no_barrier_of_its_step(hop, monkeypatch):
    step, initial, final = hop
    band = dict(edge="a->b", family="hop", barrier_eV=0.4, reaction_energy_eV=0.0, initial=initial,
                saddle=step["atoms"], final=final)
    bonded = final.copy()
    bonded += Atoms("H", positions=[final.positions[-1] + [0, 0, 1.5]])
    band["final"] = bonded
    apart = bonded.copy()
    apart.positions[-1, 2] += 2.0
    sound = dict(initial_barrier_eV=0.4,
                 endpoint_energies_eV=dict(initial=0.0, final=0.0), saddle=dict(converged=True),
                 descent={}, trusted=True, comparison=dict(
                     saddle_moved_A=0.0, force_calls=dict(initial=1, final=2)),
                 guards=GuardReport().add(Verdict("x", Severity.PASS, "")).to_dict())
    for last, trusted in ((bonded, True), (apart, False)):
        monkeypatch.setattr("srxnkit.atoms.refine_barrier_with_calculator", lambda *_a, images=(
            initial, step["atoms"], last), **_k: dict(sound, images=images))
        got = refined_bands._computed(EMT(), None, {}, "t", band)
        assert GuardReport("t", got["verdicts"]).trusted is trusted
        assert got["record"]["ends_kept"] is got["record"]["trusted"] is trusted
        assert got["record"]["failure"] == (None if trusted else "other_step")


def test_a_chain_answers_for_a_band_that_missed_the_ends(hop, monkeypatch):
    step, initial, final = hop
    missed = connects_endpoints({"plus": "final", "minus": None})
    chain = GuardReport().add(Verdict("connected_path.joined", Severity.PASS, "")).to_dict()
    edge = SimpleNamespace(source="a", target="b", family="hop", paths=1)
    ends = BandEnds(initial, final, 0.0, 0.0)
    for connected in (False, True):
        found = dict(path=dict(guards=GuardReport("", [missed]).to_dict(), images=[initial, final]),
                     chain=dict(guards=chain, atoms=[initial, final]) if connected else None,
                     connected=connected, barrier_eV=0.4, ts_atoms=step["atoms"], elementary=False,
                     converged=True, steps=[], intermediates_below_endpoints=[],
                     trusted=connected, failure=None if connected else "disconnected_descent",
                     failed_checks=[], force_calls_by_part=dict(search=1, verification=2))
        monkeypatch.setattr("srxnkit.atoms.barrier_between", lambda *_a, found=found, **_k: found)
        got = compute_shared._computed_band(
            {"a": None}, lambda *_: ends, None, {}, None, "t", "a->b", edge, (None, "hop"))
        assert GuardReport("t", got["verdicts"]).trusted is got["record"]["trusted"] is connected
        assert "transition.connects_endpoints" in {v.id for v in got["verdicts"]}


def test_the_bands_of_a_network_are_refined_kept_and_read_again(hop, tmp_path, monkeypatch):
    step, initial, final = hop
    good = dict(edge="a->b", family="hop", computed=True, elementary=True, paths=1,
                barrier_eV=step["initial_barrier_eV"], reaction_energy_eV=0.0,
                initial=initial, saddle=step["atoms"], final=final)
    unknown = step["atoms"].copy()
    unknown.symbols[-1] = "U"                        # EMT has no uranium
    bands = {("a", "b"): good, ("a", "c"): dict(good, edge="a->c", saddle=unknown),
             ("a", "d"): dict(good, edge="a->d", elementary=False),
             ("a", "e"): dict(edge="a->e", family="hop", computed=False)}
    given = dict(fast_calculator=EMT(), identity="positions", workdir=tmp_path)
    out = refine_network_bands(bands, _pulled(step["atoms"]), **given)
    alone = refine_barrier_with_calculator(step, _pulled(step["atoms"]), initial=initial,
                                           final=final, fast_calculator=EMT())
    got = out["bands"]["a", "b"]
    assert got["barrier_eV"] == pytest.approx(alone["initial_barrier_eV"], abs=1e-9)
    assert got["elementary"] and got["converged"] and got["ends_kept"]
    assert got["fast_barrier_eV"] == step["initial_barrier_eV"]
    # one that raises has its error, and those that are no single step are named
    assert not out["bands"]["a", "c"]["computed"] and out["bands"]["a", "c"]["error"]
    said = {v.id: v for v in out["guards"].verdicts}
    assert said["network.computed"].severity is Severity.FAIL
    assert "a->d" in said["network.refined_steps"].detail

    monkeypatch.setattr(LiftedEMT, "calculate", lambda *_a, **_k: pytest.fail("computed again"))
    again = refine_network_bands(bands, _pulled(step["atoms"]), edges=[("a", "b")],
                                 resume=True, **given)["bands"]["a", "b"]
    assert again["barrier_eV"] == got["barrier_eV"] and again["saddle"] == got["saddle"]
    assert read_bands(tmp_path, group="refined")["a", "b"]["images"] == got["images"]
