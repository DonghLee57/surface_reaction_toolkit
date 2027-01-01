"""An approach with a barrier gets its saddle, held to what every other step is."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from srxnkit.export import TransitionStore, write_event_catalog
from srxnkit.export.measured_transition import measure_approach

NAME = dict(calculator="toy", slab="s", mechanism_detail="clean", sites="top", degeneracy_sigma=1)


class Entrance(Calculator):
    """Atoms over a surface that is one atom on a spring: wells at 1.5 A, 4 A apart, a saddle of about ``top``
    eV at 3 A, and nothing far off."""

    implemented_properties = ("energy", "forces")

    def __init__(self, top):
        super().__init__()
        self.top = top

    def energy(self, positions):
        off = positions[2:] - positions[1]
        side = ((off[:, :2] - 4 * np.round(off[:, :2] / 4)) ** 2).sum(axis=1)
        z = off[:, 2]
        each = (-2.0 * np.exp(-((z - 1.5) ** 2) / 0.3) + self.top * np.exp(-((z - 3.0) ** 2) / 0.5)
                + side * np.exp(-z / 2))
        return float(each.sum() + 5.0 * (positions[1] ** 2).sum())

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        x, h = atoms.positions, 1e-4
        force = np.zeros_like(x)
        for i in np.ndindex(*x.shape):
            step = np.zeros_like(x)
            step[i] = h
            force[i] = (self.energy(x - step) - self.energy(x + step)) / (2 * h)
        self.results = {"energy": self.energy(x), "forces": force}


BARE = Atoms("Cu2", [[0, 0, -2.5], [0, 0, 0]], cell=[12, 12, 25], pbc=[1, 1, 0],
             constraint=FixAtoms([0]))


def test_a_way_that_rises_is_searched_for_its_saddle(tmp_path):
    adsorbed = BARE + Atoms("H", [[0.05, 0, 1.45]])
    there, back = measure_approach(adsorbed, [2], BARE, Entrance(0.3), NAME)
    record = there[0]
    assert record["trusted"] and record["barrierless"] is False and record["n_imag_ts"] == 1
    assert record["Ea_fwd_eV"] == pytest.approx(0.298, abs=0.004)
    assert back[0]["Ea_fwd_eV"] - back[0]["Ea_rev_eV"] == pytest.approx(-record["dE_eV"])
    assert back[0]["Ea_rev_eV"] == record["Ea_fwd_eV"]
    assert there[1]["saddle"].positions[2, 2] == pytest.approx(3.0, abs=0.1)
    store = TransitionStore(tmp_path)
    for one in (there, back):
        store.add(*one)
    header = dict(system="toy", level_of_theory="toy", provenance="test")
    assert write_event_catalog(store, tmp_path / "c.json", header) == []


def test_what_falls_apart_is_not_lifted_off():
    apart = BARE + Atoms("H2", [[0, 0, 1.5], [4, 0, 1.5]])
    for record, _ in measure_approach(apart, [2, 3], BARE, Entrance(0.0), NAME):
        assert (record["trusted"], record["failure"]) == (False, "other_step")
