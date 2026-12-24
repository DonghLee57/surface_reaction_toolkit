"""An adatom on fcc(100) with EMT: the barriers of its hop and its exchange,
against a value found without any saddle search.

At the saddle of a hop the adatom is on the mirror plane between two hollows;
at that of an exchange the two moving atoms are mirror images about the site
one of them leaves.  The forces of a symmetric structure are symmetric, so a
plain minimizer started from one stays symmetric, and what it reaches is the
saddle.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from srxnkit.atoms import minimum_energy_path
from srxnkit.paths import NEBSettings


def _minimized(atoms):
    atoms.calc = EMT()
    BFGS(atoms, logfile=None).run(fmax=1e-3, steps=300)
    return atoms


def _structures(metal, process):
    """``(initial, final, symmetric)``, each minimized."""
    slab = fcc100(metal, (3, 3, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 2 for a in slab]))
    half = slab.cell[0, 0] / 6
    site = [a.index for a in slab if a.tag == 1][4]
    x, y, _ = slab.positions[site]

    def adatom(dx, dy, height=1.8):
        out = slab.copy()
        add_adsorbate(out, metal, height, position=(x + dx, y + dy))
        return out

    initial = adatom(half, half)
    if process == "hop":
        return tuple(map(_minimized, (initial, adatom(-half, half), adatom(0, half, 2.0))))
    # the adatom takes the site, and its atom goes to the opposite hollow
    final = adatom(-half, -half)
    final.positions[[site, -1]] = final.positions[[-1, site]]
    symmetric = adatom(0.8 * half, 0.8 * half, 1.2)
    symmetric.positions[site] = [x - 0.8 * half, y - 0.8 * half, symmetric.positions[-1, 2]]
    return tuple(map(_minimized, (initial, final, symmetric)))


@pytest.mark.slow
@pytest.mark.parametrize("process", ["hop", "exchange"])
@pytest.mark.parametrize("metal", ["Cu", "Al", "Ag", "Pt"])
def test_the_barrier_is_that_of_the_symmetric_structure(metal, process):
    initial, final, symmetric = _structures(metal, process)
    start = initial.get_potential_energy()
    assert final.get_potential_energy() == pytest.approx(start, abs=1e-3)
    out = minimum_energy_path(initial, final, EMT(), settings=NEBSettings(n_images=5))
    assert out["trusted"], [v for v in out["guards"]["verdicts"]
                            if v["severity"] in ("WARN", "FAIL")]
    barrier = out["atoms"].info["energy_eV"] - start
    assert barrier == pytest.approx(symmetric.get_potential_energy() - start, abs=3e-3)
    moved = np.linalg.norm(out["atoms"].positions - symmetric.positions, axis=1)
    assert moved.max() < 0.05
