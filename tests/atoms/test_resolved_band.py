"""A hydrogen passed between two held oxygens while a third atom travels far:
the transfer takes a small part of the path, and a band of few images jumps
over its saddle."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from srxnkit.atoms import (
    barrier_between,
    connected_path,
    minimum_energy_path,
    relax_to_minimum,
)
from srxnkit.paths import NEBSettings
from srxnkit.saddles import EigenvectorFollowingSettings

GAP = 3.2
TRAVEL = 4.0


class Transfer(Calculator):
    """Two O-H Morse wells and an argon held by a weak spring: at one place
    while the hydrogen is on the first oxygen, ``TRAVEL`` away on the second."""

    implemented_properties = ("energy", "forces")

    def _energy(self, x):
        h, far = x[2], x[3, 0]
        wells = sum(4.0 * ((1 - np.exp(-2 * (np.linalg.norm(h - c) - 1))) ** 2 - 1)
                    for c in x[:2])
        passed = 0.5 * (1 + np.tanh((h[0] - 0.5 * GAP) / 0.15))
        spring = 0.5 * ((1 - passed) * 0.16 * far**2 + passed * 0.24 * (far - TRAVEL) ** 2)
        return wells + spring + 0.5 * ((x[3, 1] - 5) ** 2 + x[3, 2] ** 2)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, d = self.atoms.get_positions(), 1e-4
        forces = np.zeros_like(x)
        for i in (2, 3):
            for k in range(3):
                up, down = x.copy(), x.copy()
                up[i, k] += d
                down[i, k] -= d
                forces[i, k] = (self._energy(down) - self._energy(up)) / (2 * d)
        self.results = {"energy": self._energy(x), "forces": forces}


def _end(side):
    h, far = (1.0, 0.0) if side == 0 else (GAP - 1.0, TRAVEL)
    atoms = Atoms("O2HAr", positions=[[0, 0, 0], [GAP, 0, 0], [h, 0.02, 0], [far, 5, 0]],
                  constraint=FixAtoms([0, 1]))
    return relax_to_minimum(atoms, Transfer(), verify=False)["atoms"]


@pytest.fixture(scope="module")
def ends():
    return _end(0), _end(1)


#: the height of the saddle above the first end, eV
SADDLE_EV = 1.018
COARSE = NEBSettings(n_images=4)
FINE = NEBSettings(n_images=7)


def _ids(artifact):
    return {v["id"]: v["severity"] for v in artifact["guards"]["verdicts"]}


def test_a_barrier_is_not_read_from_a_band_that_jumps_over_the_saddle(ends):
    first = barrier_between(*ends, Transfer(), settings=COARSE, refine=None, max_bands=1)
    assert first["barrier_eV"] < 0.5 * SADDLE_EV
    assert first["path"]["band"]["resolution"] is None
    step = barrier_between(*ends, Transfer(), settings=COARSE, refine=None)
    assert step["barrier_eV"] == pytest.approx(SADDLE_EV, abs=0.01)
    assert step["ts_atoms"].info["energy_eV"] == pytest.approx(
        step["path"]["band"]["resolution"]["top_eV"])
    assert _ids(step["path"])["transition.band_resolves_bonds"] == "INFO"


def test_a_band_that_shows_its_bonds_change_is_left_alone(ends):
    path, alone = (minimum_energy_path(*ends, Transfer(), settings=FINE, max_bands=n,
                                       verify=False) for n in (5, 1))
    assert path["band"]["resolution"] is None and path["resolved_images"] is None
    assert path["saddle"]["energy_eV"] == alone["saddle"]["energy_eV"]
    assert "transition.band_resolves_bonds" not in _ids(path)


def test_the_bands_may_run_out(ends):
    path = minimum_energy_path(*ends, Transfer(), settings=NEBSettings(n_images=1, climb=False),
                               max_bands=2, refine=None, verify=False, descend=False)
    assert not path["band"]["resolution"]["resolved"]
    assert _ids(path)["transition.band_resolves_bonds"] == "WARN"


def test_a_chain_is_refined_from_the_resolved_band(ends):
    out = connected_path(*ends, Transfer(), settings=COARSE, verify=False)
    cycle = out["cycles"][0]
    assert cycle["band"]["resolution"]["resolved"] and cycle["candidates"][0]["resolved"]
    assert out["chain"]["overall_barrier_eV"] == pytest.approx(SADDLE_EV, abs=0.01)


def test_a_refinement_that_runs_out_of_steps_starts_again(ends, monkeypatch):
    from srxnkit.atoms import band_search
    short = dict(settings=NEBSettings(n_images=4, climb=False), max_bands=1, verify=False,
                 descend=False, refine="eigenvector", refine_start="image",
                 refine_settings=EigenvectorFollowingSettings(max_steps=4))
    again = minimum_energy_path(*ends, Transfer(), **short)["saddle"]
    assert again["converged"] and "started again" in again["reason"]
    assert again["energy_eV"] - ends[0].info["energy_eV"] == pytest.approx(SADDLE_EV, abs=0.01)
    monkeypatch.setattr(band_search, "MAX_RESTARTS", 0)
    once = minimum_energy_path(*ends, Transfer(), **short)["saddle"]
    assert not once["converged"] and once["steps"] < again["steps"]
