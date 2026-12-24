"""An adatom on fcc(110) and at the foot of the step of fcc(211), EMT, against
saddles found without the library.

Hops cross a mirror plane, on which a plain minimizer ends at the saddle.  In
an exchange on (110) the symmetric structure, two atoms side by side across the
site one of them leaves, is itself a minimum; the saddle before it has no
symmetry, and is taken from ASE's own band, climbing, to 0.003 eV/A.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc110, fcc211
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

from srxnkit.atoms import minimum_energy_path
from srxnkit.paths import NEBSettings


def _minimized(atoms):
    atoms.calc = EMT()
    BFGS(atoms, logfile=None).run(fmax=1e-3, steps=400)
    return atoms


def _open_facet(metal):
    slab = fcc110(metal, (4, 3, 4), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 2 for a in slab]))
    along, across = slab.cell[0, 0] / 8, slab.cell[1, 1] / 6
    site = [a.index for a in slab if a.tag == 1][5]

    def adatom(p, q, height=1.2):
        out = slab.copy()
        add_adsorbate(out, metal, height, position=(
            slab.positions[site] + [p * along, q * across, 0.0])[:2])
        return out
    return site, adatom


def hop_along_the_rows(metal):
    _, adatom = _open_facet(metal)
    return tuple(map(_minimized, (adatom(1, 1), adatom(-1, 1), adatom(0, 1, 1.4))))


def exchange_through_the_row(metal):
    """To the pair side by side; the saddle by ASE."""
    site, adatom = _open_facet(metal)
    initial, pair = adatom(1, 1), adatom(0.8, 0.8, 0.8)
    middle = initial.positions[site].copy()
    across = pair.positions[-1] - middle
    pair.positions[site] = [*(middle - across)[:2], pair.positions[-1, 2]]
    initial, pair = _minimized(initial), _minimized(pair)
    images = [initial, *(initial.copy() for _ in range(7)), pair]
    band = NEB(images, method="improvedtangent")
    band.interpolate("idpp")
    for image in images[1:-1]:
        image.calc = EMT()
    FIRE(band, logfile=None).run(fmax=0.05, steps=300)
    band.climb = True
    assert FIRE(band, logfile=None).run(fmax=0.003, steps=1500)
    return initial, pair, max(images, key=lambda image: image.get_potential_energy())


def hop_along_the_step(metal):
    """Between the four-fold sites at the foot of the step, one row spacing
    apart along the edge (y): three atoms of the edge and the row below."""
    slab = fcc211(metal, (3, 3, 4), vacuum=6.0)
    z = slab.positions[:, 2]
    slab.set_constraint(FixAtoms(mask=z < np.median(z)))
    spacing = slab.cell[1, 1] / 3
    edge = slab.positions[int(np.argmax(z))]
    foot = slab.positions[np.isclose(z, np.unique(z.round(3))[-3], atol=1e-2)][0]
    beyond = foot + [slab.cell[0, 0], 0.0, 0.0]        # the foot, past the edge
    ideal = (edge + beyond) / 2
    # in the (100) face between edge and foot, half way between their rows
    level = ideal[2] + 0.75 * spacing

    def adatom(steps, lift=0.0):
        out = slab.copy()
        out += type(out)(metal, [[ideal[0] + 0.6, edge[1] + (0.5 + steps) * spacing,
                                  level + lift]])
        return out
    return tuple(map(_minimized, (adatom(0), adatom(1), adatom(0.5, 0.4))))


@pytest.mark.parametrize("process, metal", [
    pytest.param(hop_along_the_step, "Cu", id="211 hop, Cu", marks=pytest.mark.slow),
    pytest.param(hop_along_the_step, "Al", id="211 hop, Al", marks=pytest.mark.slow),
    pytest.param(hop_along_the_rows, "Cu", id="110 hop, Cu", marks=pytest.mark.slow),
    pytest.param(hop_along_the_rows, "Pt", id="110 hop, Pt", marks=pytest.mark.slow),
    pytest.param(exchange_through_the_row, "Cu", id="110 exchange, Cu",
                 marks=pytest.mark.slow),
    pytest.param(exchange_through_the_row, "Ag", id="110 exchange, Ag",
                 marks=pytest.mark.slow),
])
def test_the_barrier_on_a_stepped_surface(process, metal):
    initial, final, saddle = process(metal)
    start = initial.get_potential_energy()
    out = minimum_energy_path(initial, final, EMT(), settings=NEBSettings(n_images=5))
    assert out["trusted"]
    barrier = out["atoms"].info["energy_eV"] - start
    expected = saddle.get_potential_energy() - start
    assert expected > 0.1
    assert barrier == pytest.approx(expected, abs=3e-3)
    assert np.linalg.norm(out["atoms"].positions - saddle.positions, axis=1).max() < 0.05
