"""An adatom on fcc(110) and at the foot of the step of fcc(211), EMT, against
saddles found without the library.

Hops cross a mirror plane, on which a plain minimizer ends at the saddle --
unless the structure on it is itself a minimum.  That is so in an exchange on
(110), two atoms side by side across the site one of them leaves, and at the
step of Ag and Pt(211), where the adatom rests half way.  The saddle before
such a minimum has no symmetry, and is taken from ASE's own band to it,
climbing, to 0.003 eV/A.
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
from srxnkit.saddles import DimerSettings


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
    return initial, pair, _climbed(initial, pair)


def _climbed(initial, final):
    """The top image of ASE's climbing band."""
    images = [initial, *(initial.copy() for _ in range(7)), final]
    band = NEB(images, method="improvedtangent")
    band.interpolate("idpp")
    for image in images[1:-1]:
        image.calc = EMT()
    FIRE(band, logfile=None).run(fmax=0.05, steps=300)
    band.climb = True
    assert FIRE(band, logfile=None).run(fmax=0.003, steps=1500)
    return max(images, key=lambda image: image.get_potential_energy())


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


@pytest.mark.slow
@pytest.mark.parametrize("metal", ["Ag", "Pt"])
def test_a_hop_with_a_rest_half_way_has_a_saddle_on_each_side(metal):
    """Along the step of (211).  The search between the ends may give either
    of the two mirror images, and must say that it is one step of two."""
    initial, final, rest = hop_along_the_step(metal)
    start = initial.get_potential_energy()
    saddles = [_climbed(end, rest) for end in (initial, final)]
    expected = [s.get_potential_energy() - start for s in saddles]
    assert expected[0] == pytest.approx(expected[1], abs=1e-3)
    assert expected[0] > rest.get_potential_energy() - start + 5e-4
    out = minimum_energy_path(initial, final, EMT(), settings=NEBSettings(n_images=5))
    assert not out["trusted"]
    assert out["atoms"].info["energy_eV"] - start == pytest.approx(expected[0], abs=3e-3)
    assert min(np.linalg.norm(out["atoms"].positions - s.positions, axis=1).max()
               for s in saddles) < 0.05
    # and nothing else is wrong with it
    assert [v["id"] for v in out["guards"]["verdicts"] if v["severity"] in ("FAIL", "LAW")] \
        == ["transition.connects_endpoints"]


@pytest.mark.slow
def test_a_flat_saddle_needs_a_tight_convergence():
    """The exchange on Al(110): beside the unstable mode there is one of 0.02
    eV/A^2, so that a force of 0.003 eV/A still leaves the saddle 0.15 A away,
    0.8 meV too high."""
    initial, pair, saddle = exchange_through_the_row("Al")
    start = initial.get_potential_energy()
    out = minimum_energy_path(initial, pair, EMT(), settings=NEBSettings(n_images=5),
                              refine_settings=DimerSettings(fmax=1e-3))
    assert out["trusted"]
    assert out["atoms"].info["energy_eV"] - start == pytest.approx(
        saddle.get_potential_energy() - start, abs=1e-3)
    assert np.linalg.norm(out["atoms"].positions - saddle.positions, axis=1).max() < 0.05
