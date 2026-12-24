"""Two minima joined through their intermediates, where the answer is known.

* The Muller-Brown surface, carried by one atom through an ASE calculator.
  With one candidate refined per band, the band from the deepest minimum to
  the far one gives only the higher saddle. The loop must find the
  intermediate by descent and then join it to the far minimum in a second
  band.
* A ring with two channels between minima at -60 and +60 degrees: the short
  arc over one 1.1 eV saddle, which a band from the chord falls into, and
  the long arc through an intermediate over two 0.6 eV saddles. A band and
  the plain loop give 1.1 eV. With the intermediate given, or found by ARTn
  from the endpoints, and ``lower_routes``, the chain is the long arc.
* A Au adatom on Al(100) with EMT, two hollows apart. One band crosses the
  hollow between them and shows two maxima. Both are refined in the first
  cycle, and the chain is two equal hops of the known 0.374 eV barrier.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import barrier_between, connected_path, relax_to_minimum
from srxnkit.paths import NEBSettings

A = np.array([-200.0, -100.0, -170.0, 15.0])


a = np.array([-1.0, -1.0, -6.5, 0.7])


b = np.array([0.0, 0.0, 11.0, 0.6])


c = np.array([-10.0, -10.0, -6.5, 0.7])


X0 = np.array([1.0, 0.0, -0.5, -1.0])


Y0 = np.array([0.0, 0.5, 1.5, 1.0])


SCALE = 0.01


SADDLE_AB = np.array([-0.82200, 0.62431])


SADDLE_BC = np.array([0.21249, 0.29299])


INTERMEDIATE = np.array([-0.05001, 0.46669])


HOP_BARRIER_EV = 0.374


class MullerBrown(Calculator):
    """The Muller-Brown surface (scaled by 1/100) on one atom's x and y, a
    harmonic well in z."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        X, Y, Z = self.atoms.positions[0]
        t = A * np.exp(a * (X - X0) ** 2 + b * (X - X0) * (Y - Y0) + c * (Y - Y0) ** 2)
        gx = SCALE * np.sum(t * (2 * a * (X - X0) + b * (Y - Y0)))
        gy = SCALE * np.sum(t * (b * (X - X0) + 2 * c * (Y - Y0)))
        self.results = dict(energy=SCALE * t.sum() + 0.5 * Z * Z,
                            forces=-np.array([[gx, gy, Z]]))


def _point(x, y):
    from ase.optimize import BFGS
    atoms = Atoms("H", positions=[[x, y, 0.0]])
    atoms.calc = MullerBrown()
    BFGS(atoms, logfile=None).run(fmax=1e-5)
    return atoms


def _guard(artifact, identifier):
    (verdict,) = [v for v in artifact["guards"]["verdicts"] if v["id"] == identifier]
    return verdict


@pytest.fixture(scope="module")
def muller_brown(tmp_path_factory):
    work = tmp_path_factory.mktemp("mb")
    out = connected_path(_point(-0.558, 1.442), _point(0.623, 0.028), MullerBrown(),
                         rigid="none", interpolation="linear",
                         settings=NEBSettings(n_images=5, fmax=1e-3), verify=False,
                         max_candidates=1, tolerance_A=0.05, workdir=work, tag="mb")
    return out, work


def test_a_second_band_joins_the_intermediate_found_by_descent(muller_brown):
    out, _ = muller_brown
    assert out["trusted"] and out["complete"] and out["stopped"] is None
    assert len(out["cycles"]) == 2
    first, second = out["cycles"]
    assert first["pair"] == [0, 1] and len(first["candidates"]) == 1
    assert second["pair"][1] == 1 and second["pair"][0] >= 2
    path = out["chain"]
    assert len(path["saddles"]) == 2 and path["rate_limiting_step"] == 0
    chain = [frame.positions[0, :2] for frame in out["atoms"]]
    assert np.allclose(chain[1], SADDLE_AB, atol=2e-3)
    # the descent stops at fmax 0.01 eV/A, loose on this soft surface
    assert np.allclose(chain[2], INTERMEDIATE, atol=5e-3)
    assert np.allclose(chain[3], SADDLE_BC, atol=2e-3)
    assert _guard(out, "connected_path.saddles_first_order")["severity"] == "INFO"


def test_the_artifact_resumes_where_it_stopped(muller_brown, tmp_path):
    out, work = muller_brown
    record = json.loads((work / "mb_connected_path.json").read_text(encoding="utf-8"))
    assert record["database"]["minima"][0]["origin"] == "initial"
    assert set(record["structures"]) == {"minima", "saddles", "path"}
    # every cycle's band is kept, all its images with their energies
    from ase.io import read
    for cycle in record["cycles"]:
        frames = read(work / cycle["band"]["images"], ":")
        assert len(frames) == 5 + 2
        assert [f.info["energy_eV"] for f in frames] == pytest.approx(
            cycle["band"]["energies_eV"])
    # a run stopped after one band, then resumed, ends where the full one did
    kwargs = dict(rigid="none", interpolation="linear",
                  settings=NEBSettings(n_images=5, fmax=1e-3), verify=False,
                  max_candidates=1, tolerance_A=0.05, workdir=tmp_path, tag="mb")
    ends = _point(-0.558, 1.442), _point(0.623, 0.028)
    stopped = connected_path(*ends, MullerBrown(), max_cycles=1, **kwargs)
    assert not stopped["trusted"] and stopped["stopped"] == "max_cycles"
    resumed = connected_path(*ends, MullerBrown(), resume=True, **kwargs)
    assert resumed["trusted"] and len(resumed["cycles"]) == 2
    assert resumed["chain"]["energies_eV"] == pytest.approx(out["chain"]["energies_eV"],
                                                           abs=1e-6)


def _adatom_slab(shift=0.0):
    slab = fcc100("Al", size=(4, 2, 3))
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.center(axis=2, vacuum=4.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))
    slab.positions[-1, 0] += shift
    return slab


@pytest.mark.slow
def test_two_hops_are_joined_from_one_band_with_two_maxima(tmp_path):
    spacing = fcc100("Al", size=(2, 2, 3)).get_cell()[0, 0] / 2.0
    initial = relax_to_minimum(_adatom_slab(), EMT(), verify=False)["atoms"]
    final = relax_to_minimum(_adatom_slab(shift=2 * spacing), EMT(), verify=False)["atoms"]
    out = connected_path(initial, final, EMT(), settings=NEBSettings(n_images=9),
                         workdir=tmp_path, tag="two_hops")
    assert out["trusted"], [v for v in out["guards"]["verdicts"]
                            if v["severity"] in ("WARN", "FAIL")]
    assert len(out["cycles"]) == 1
    assert len(out["cycles"][0]["band"]["maxima"]) == 2
    path = out["chain"]
    assert len(path["saddles"]) == 2
    barriers = [step["forward_barrier_eV"] for step in path["steps"]]
    assert barriers == pytest.approx([HOP_BARRIER_EV] * 2, abs=3e-3)
    assert [check["order"] for check in path["saddle_checks"]] == [1, 1]
    assert path["intermediates_below_endpoints"] == []
    middle = out["atoms"][2].positions[-1, 0]
    assert middle == pytest.approx(initial.positions[-1, 0] + spacing, abs=0.05)


@pytest.fixture(scope="module")
def adatom_minima():
    spacing = fcc100("Al", size=(2, 2, 3)).get_cell()[0, 0] / 2.0
    return [relax_to_minimum(_adatom_slab(shift=k * spacing), EMT(), verify=False)["atoms"]
            for k in range(3)]


def test_one_elementary_band_is_not_handed_over(adatom_minima):
    first, second, _ = adatom_minima
    step = barrier_between(first, second, EMT(), settings=NEBSettings(n_images=5),
                           connect=True)
    assert step["elementary"] and step["chain"] is None and not step["connected"]
    assert step["barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)
    assert step["barrier_eV"] == step["path"]["initial_barrier_eV"]


@pytest.mark.slow
def test_a_band_across_an_intermediate_is_joined_step_by_step(adatom_minima):
    first, _, third = adatom_minima
    settings = NEBSettings(n_images=9)
    alone = barrier_between(first, third, EMT(), settings=settings)
    assert not alone["elementary"] and alone["chain"] is None
    assert alone["barrier_eV"] == alone["path"]["band"]["forward_barrier_eV"]
    joined = barrier_between(first, third, EMT(), settings=settings, connect=True)
    assert joined["connected"] and len(joined["steps"]) == 2
    assert joined["barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)
    assert joined["intermediates_below_endpoints"] == []
    assert joined["chain"]["trusted"]
    # the level quoted is the rate-limiting saddle's structure
    rate_limiting = joined["chain"]["chain"]["rate_limiting_step"]
    assert np.allclose(joined["ts_atoms"].positions,
                       joined["chain"]["atoms"][2 * rate_limiting + 1].positions)


def test_a_band_without_a_climbing_image_lies_below_the_saddle():
    """Three images from the deepest Muller-Brown minimum to the far one, no
    climbing image: the top image is well below the higher saddle. The chain
    built from the same band recovers the saddle exactly."""
    exact = (-40.66484 + 146.69951) * SCALE
    step = barrier_between(_point(-0.558, 1.442), _point(0.623, 0.028), MullerBrown(),
                           rigid="none", settings=NEBSettings(n_images=3, climb=False,
                                                              fmax=1e-3),
                           connect=True)
    assert not step["elementary"] and step["connected"] and len(step["steps"]) == 2
    top = step["path"]["band"]["forward_barrier_eV"]
    assert exact - top > 0.1
    assert step["barrier_eV"] == pytest.approx(exact, abs=1e-4)


RING_RADIAL, RING_THREEFOLD, RING_BUMP, RING_BUMP_WIDTH, RING_Z = 5.0, 0.3, 0.5, 0.3, 10.0


class TwoChannelRing(Calculator):
    """One atom on a ring of radius 1 A: three wells at -60, 60 and 180
    degrees (0.3 (1 + cos 3 theta)), and a bump of 0.5 eV over the saddle at
    0 degrees. The short arc crosses 1.1 eV, the long one two 0.6 eV saddles."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[0]
        r, t = np.hypot(x, y), np.arctan2(y, x)
        bump = RING_BUMP * np.exp(-t * t / (2 * RING_BUMP_WIDTH ** 2))
        v = RING_THREEFOLD * (1 + np.cos(3 * t)) + bump
        dv = -3 * RING_THREEFOLD * np.sin(3 * t) - t / RING_BUMP_WIDTH ** 2 * bump
        dr = 2 * RING_RADIAL * (r - 1)
        self.results = dict(
            energy=RING_RADIAL * (r - 1) ** 2 + v + 0.5 * RING_Z * z * z,
            forces=-np.array([[dr * x / r - dv * y / r ** 2,
                               dr * y / r + dv * x / r ** 2, RING_Z * z]]))


def _on_ring(degrees):
    from ase.optimize import BFGS
    t = np.radians(degrees)
    atoms = Atoms("H", positions=[[np.cos(t), np.sin(t), 0.0]])
    atoms.calc = TwoChannelRing()
    BFGS(atoms, logfile=None).run(fmax=1e-6)
    return atoms


@pytest.fixture(scope="module")
def ring():
    initial, final = _on_ring(-60), _on_ring(60)
    base = initial.get_potential_energy()
    kwargs = dict(rigid="none", interpolation="linear", tolerance_A=0.05,
                  settings=NEBSettings(n_images=7, fmax=1e-3))
    return initial, final, kwargs, 1.1 - base, 0.6 - base


def test_a_band_falls_into_the_short_arc_and_the_loop_stays_there(ring):
    initial, final, kwargs, high, _ = ring
    out = connected_path(initial, final, TwoChannelRing(), **kwargs)
    assert len(out["cycles"]) == 1 and out["lower_routes_exhausted"] is None
    assert out["chain"]["overall_barrier_eV"] == pytest.approx(high, abs=1e-4)


def test_a_given_intermediate_opens_the_lower_route(ring):
    initial, final, kwargs, high, low = ring
    out = connected_path(initial, final, TwoChannelRing(), minima=[_on_ring(180)],
                         lower_routes=True, **kwargs)
    assert out["trusted"] and out["lower_routes_exhausted"] is True
    assert [c["purpose"] for c in out["cycles"]] == ["join", "lower", "lower"]
    assert out["cycles"][0]["band"]["forward_barrier_eV"] == pytest.approx(high, abs=2e-3)
    chain = out["chain"]
    assert len(chain["saddles"]) == 2
    assert chain["overall_barrier_eV"] == pytest.approx(low, abs=1e-4)
    assert [c["order"] for c in chain["saddle_checks"]] == [1, 1]
    middle = out["atoms"][2].positions[0]
    assert np.degrees(np.arctan2(middle[1], middle[0])) == pytest.approx(180.0, abs=0.5) or         np.degrees(np.arctan2(middle[1], middle[0])) == pytest.approx(-180.0, abs=0.5)


def test_artn_from_the_endpoints_finds_the_lower_route_without_a_band(ring, tmp_path):
    initial, final, kwargs, _, low = ring
    out = connected_path(initial, final, TwoChannelRing(), explore=8, lower_routes=True,
                         workdir=tmp_path, tag="ring", **kwargs)
    assert out["trusted"] and out["cycles"] == []
    assert len(out["exploration"]) == 16
    assert out["chain"]["overall_barrier_eV"] == pytest.approx(low, abs=1e-4)
    record = json.loads((tmp_path / "ring_connected_path.json").read_text(encoding="utf-8"))
    assert record["exploration"] and record["provenance"]["args"]["explore"] == 8
    lowest = _guard(out, "connected_path.lowest_not_guaranteed")
    assert "16 ARTn searches" in lowest["detail"]


def test_an_adaptive_first_push_along_the_soft_mode_finds_the_low_saddle(ring):
    """On the ring the softest mode of each endpoint is tangential, and one
    sign of it leads over the 0.6 eV saddle: the first adaptive push finds
    the low route; the radial and out-of-plane modes are too stiff to try."""
    initial, final, kwargs, high, low = ring
    out = connected_path(initial, final, TwoChannelRing(), explore=2,
                         explore_design="adaptive", **kwargs)
    rows = out["exploration"]
    assert [r["chosen_by"] for r in rows] == ["soft mode"] * 4
    base = initial.get_potential_energy()
    found = sorted(round(r["energy_eV"] - base, 3) for r in rows)
    assert found == pytest.approx([low, low, high, high], abs=2e-3)
    assert out["chain"]["overall_barrier_eV"] == pytest.approx(low, abs=1e-4)
    assert out["cycles"] == []


def test_a_final_numbered_separately_is_renumbered_before_the_first_band(tmp_path):
    """A methyl on the next hollow with its hydrogens listed in another order
    is the same step: the chain's end is the renumbered one, as in
    ``minimum_energy_path``, so a step handed over by ``barrier_between`` keeps
    its endpoints.  ``relabel=False`` keeps the numbering given."""
    from ase.build import fcc111, molecule
    from ase.io import read

    slab = fcc111("Cu", (4, 4, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=range(len(slab))))
    methyl = molecule("CH3")
    methyl.positions -= methyl.positions[0]
    top = slab.positions[:, 2].max()
    hop = slab.cell[0] / 4.0

    def on(site, order=(0, 1, 2, 3)):
        placed = methyl[list(order)]
        placed.positions += site + np.array([0.0, 0.0, top + 2.0])
        return slab + placed

    here = slab.positions[-16:, :2].min(axis=0)
    start = np.array([*here, 0.0])
    initial, final = on(start), on(start + hop)
    shuffled = on(start + hop, (0, 2, 3, 1))

    def end(name, **kwargs):
        out = connected_path(initial, shuffled, EMT(), max_cycles=0,
                             workdir=tmp_path / name, **kwargs)
        return read(tmp_path / name / out["structures"]["minima"], index=1).positions

    assert np.allclose(end("auto"), final.positions, atol=1e-6)
    assert np.allclose(end("given", relabel=False), shuffled.positions, atol=1e-6)


class Washboard(Calculator):
    """One atom over ``n`` equal steps of 2 A in x, tilted: ``h (1 - cos(pi x))
    + tilt x``, in a channel.  ``ridge`` takes the walls of the channel away."""

    implemented_properties = ("energy", "forces")
    h, tilt = 0.2, -0.03

    def __init__(self, ky=6.0):
        super().__init__()
        self.ky = ky

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[0]
        self.results = dict(
            energy=self.h * (1 - np.cos(np.pi * x)) + self.tilt * x
            + (self.ky * y * y + 6.0 * z * z) / 2,
            forces=-np.array([[self.h * np.pi * np.sin(np.pi * x) + self.tilt,
                               self.ky * y, 6.0 * z]]))


@pytest.mark.parametrize("steps", [3, 4])
def test_a_path_over_two_or_three_intermediates_has_each_of_their_saddles(steps):
    """Stationary where ``sin(pi x) = -tilt / (h pi)``: the well at 2 k + d,
    the saddle at 2 k + 1 - d."""
    d = np.arcsin(0.03 / (0.2 * np.pi)) / np.pi
    ends = [Atoms("H", positions=[[2.0 * k + d, 0, 0]]) for k in (0, steps)]
    out = connected_path(*ends, Washboard(), rigid="none", interpolation="linear",
                         settings=NEBSettings(n_images=4 * steps - 1, fmax=0.01),
                         tolerance_A=0.1)
    assert out["trusted"] and len(out["chain"]["saddles"]) == steps
    x = np.array([a.positions[0, 0] for a in out["atoms"]])
    exact = [v for k in range(steps) for v in (2 * k + d, 2 * k + 1 - d)] + [2 * steps + d]
    assert np.allclose(x, exact, atol=0.02)
    barrier = 0.4 * np.cos(np.pi * d) - 0.03 * (1 - 2 * d)
    for step in out["chain"]["steps"]:
        assert step["forward_barrier_eV"] == pytest.approx(barrier, abs=1e-3)
        assert step["reaction_energy_eV"] == pytest.approx(-0.06, abs=1e-3)


def test_a_chain_over_a_flat_ridge_is_not_trusted():
    d = np.arcsin(0.03 / (0.2 * np.pi)) / np.pi
    ends = [Atoms("H", positions=[[2.0 * k + d, 0, 0]]) for k in (0, 1)]
    out = connected_path(*ends, Washboard(ky=0.0), rigid="none", interpolation="linear",
                         settings=NEBSettings(n_images=5, fmax=0.01), tolerance_A=0.1)
    assert not out["trusted"]
    assert _guard(out, "transition.no_flat_direction")["severity"] == "FAIL"
