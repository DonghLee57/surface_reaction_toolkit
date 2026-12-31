"""An adatom hop with EMT through a surrogate, in both kinds of coordinates, against the
minimized symmetric structure."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.calculators.morse import MorsePotential
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from srxnkit.atoms import QUICK_DESCENT, surrogate_transition_state
from srxnkit.atoms.artifact_types import PathArtifact
from srxnkit.paths import NEBSettings


@pytest.fixture(scope="module")
def hop():
    """``(initial, final, saddle)`` of Cu on two layers of Cu(100): the adatom moves and
    the two atoms of the bridge it crosses, which keeps the mirror plane."""
    slab = fcc100("Cu", (3, 3, 2), vacuum=6.0)
    half = slab.cell[0, 0] / 6
    top = [a.index for a in slab if a.tag == 1]
    x, y, _ = slab.positions[top[4]]
    near = sorted(top, key=lambda i: np.hypot(slab.positions[i, 0] - x,
                                              slab.positions[i, 1] - y - half))[:2]
    slab.set_constraint(FixAtoms([a.index for a in slab if a.index not in near]))
    made = []
    for dx, height in ((half, 1.8), (-half, 1.8), (0.0, 2.0)):
        atoms = slab.copy()
        add_adsorbate(atoms, "Cu", height, position=(x + dx, y + half))
        atoms.calc = EMT()
        BFGS(atoms, logfile=None).run(fmax=1e-3, steps=200)
        made.append(atoms)
    return made


@pytest.mark.parametrize("coordinates, prior", [
    ("cartesian", None), ("inverse_distances", None), ("cartesian", "pair")])
def test_an_adatom_hop_takes_few_calls(hop, coordinates, prior):
    initial, final, symmetric = hop
    cheap = prior and MorsePotential(epsilon=0.35, r0=2.55, rho0=3.6, rcut1=1.6, rcut2=1.9)
    out = surrogate_transition_state(
        initial, final, EMT(), prior_calculator=cheap, coordinates=coordinates,
        band=NEBSettings(n_images=5), interpolation="linear", descend=prior is not None,
        descent_settings=QUICK_DESCENT)
    assert out["trusted"], [v for v in out["guards"]["verdicts"]
                            if v["severity"] in ("WARN", "FAIL")]
    barrier = symmetric.get_potential_energy() - initial.get_potential_energy()
    assert out["initial_barrier_eV"] == pytest.approx(barrier, abs=1e-3)
    assert out["band"]["search_calls"] <= 30
    assert out["verification"]["order"] == 1 and out["verification"]["force_calls"] == 18
    assert set(out) == set(PathArtifact.__annotations__) - {"path", "structures"}
