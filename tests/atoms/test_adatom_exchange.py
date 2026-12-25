"""An Al adatom on Al(100), EMT, moving to the diagonal hollow.

Three routes join the two hollows. Two hops through a side hollow cross
0.230 eV each. One band straight across stays on the mirror line and stops at
0.368 eV over the top of the surface atom between them. Its saddle descends
to both ends but has two imaginary modes: a second-order saddle. An exchange pushes that surface atom into the far hollow and
takes its place, over 0.618 eV. The exchange product is the final state with
two labels swapped, which only a permutation-invariant identity sees.
"""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import connected_path, relax_to_minimum
from srxnkit.paths import NEBSettings

HOP_EV, EXCHANGE_EV = 0.230, 0.618


def _slab():
    slab = fcc100("Al", size=(4, 4, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 2 for atom in slab]))
    return slab


def _relaxed(atoms):
    out = relax_to_minimum(atoms, EMT(), verify=False)["atoms"]
    out.calc = EMT()
    return out


@pytest.fixture(scope="module")
def hollows():
    """The initial and diagonal hollows, the exchange product, the surface
    atom between them and the atoms an ARTn push should move."""
    slab = _slab()
    spacing = slab.get_cell()[0, 0] / 4
    top = [a.index for a in slab if a.tag == 1]
    xy = slab.positions[:, :2]
    between = min(top, key=lambda i: np.hypot(*(xy[i] - 2 * spacing)))
    sx, sy = xy[between]

    def adatom(x, y):
        s = _slab()
        add_adsorbate(s, "Al", 1.9, position=(x, y))
        return s

    initial = _relaxed(adatom(sx - spacing / 2, sy - spacing / 2))
    final = _relaxed(adatom(sx + spacing / 2, sy + spacing / 2))
    swapped = adatom(sx - spacing / 2, sy - spacing / 2)
    positions = swapped.positions.copy()
    positions[-1] = slab.positions[between]
    positions[between] = final.positions[-1]
    swapped.positions = positions
    exchanged = _relaxed(swapped)
    near = [i for i in top
            if np.hypot(*(xy[i] - (sx - spacing / 2, sy - spacing / 2))) < 0.8 * spacing]
    return initial, final, exchanged, [len(initial) - 1, *near]


def test_the_exchange_product_is_the_final_state_relabeled(hollows):
    initial, final, exchanged, _ = hollows
    labeled = connected_path(initial, final, EMT(), minima=[exchanged], max_cycles=0)
    assert len(labeled["database"]["minima"]) == 3
    same = connected_path(initial, final, EMT(), minima=[exchanged], max_cycles=0,
                          permutation_invariant=True)
    assert len(same["database"]["minima"]) == 2
    with pytest.raises(ValueError, match="same minimum"):
        connected_path(final, exchanged, EMT(), permutation_invariant=True)


@pytest.mark.slow
def test_exploration_finds_two_hops_below_the_band_over_the_top(hollows):
    initial, final, _, push = hollows
    out = connected_path(initial, final, EMT(), settings=NEBSettings(n_images=7),
                         explore=2, explore_atoms=push, lower_routes=True,
                         permutation_invariant=True, max_cycles=12)
    assert out["trusted"], [v for v in out["guards"]["verdicts"]
                            if v["severity"] in ("WARN", "FAIL")]
    assert out["lower_routes_exhausted"] is True
    chain = out["chain"]
    assert len(chain["saddles"]) == 2
    assert chain["overall_barrier_eV"] == pytest.approx(HOP_EV, abs=2e-3)
    assert [c["order"] for c in chain["saddle_checks"]] == [1, 1]
    base = out["database"]["minima"][0]["energy_eV"]
    direct = [s["energy_eV"] - base for s in out["database"]["saddles"]
              if sorted(s["minima"]) == [0, 1]]
    # the lower-route band between the endpoints, relabeled, is the exchange
    assert direct and min(direct) == pytest.approx(EXCHANGE_EV, abs=5e-3)
