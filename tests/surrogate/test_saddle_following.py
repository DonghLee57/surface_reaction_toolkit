"""A saddle without a full Hessian: the band's stepper, the lowest modes from force products,
and following on a surrogate."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

from srxnkit.paths import NEBSettings, nudged_elastic_band, spline_maximum
from srxnkit.paths.neb import STALLED_STEPS
from srxnkit.saddles import LimitedBFGS, eigenvector_following
from srxnkit.saddles.curvature import davidson_lowest, finite_difference_hessian
from srxnkit.surrogate import SurrogateFollowingSettings, surrogate_following


def _valley(atoms, extra=0.0):
    """Two wells along the first coordinate, 0.5 eV over the saddle at the origin, in a bent
    valley of ``3 atoms`` coordinates; the last is a second double well with ``extra`` > 0."""
    n = 3 * atoms
    stiff = np.geomspace(0.5, 30.0, n)
    bend = np.where(np.arange(n) % 2, 0.3, -0.2)
    bend[0] = 0.0

    def surface(x):
        t = x[0]
        off = x - bend * t**2
        off[0] = 0.0
        slope = stiff * off
        energy = 0.5 * (t**2 - 1.0) ** 2 + 0.5 * off @ slope
        gradient = slope.copy()
        gradient[0] = 2.0 * t * (t**2 - 1.0) - 2.0 * t * (bend @ slope)
        energy += extra * np.exp(-8.0 * x[-1] ** 2) * np.exp(-t**2)
        w = extra * np.exp(-8.0 * x[-1] ** 2) * np.exp(-t**2)
        gradient[-1] -= 16.0 * x[-1] * w
        gradient[0] -= 2.0 * t * w
        return energy, -gradient

    ends = [np.zeros(n), np.zeros(n)]
    for end, t in zip(ends, (-1.0, 1.0)):
        end[:] = bend
        end[0] = t
    return surface, ends


def _order(surface, x):
    return int((np.linalg.eigvalsh(finite_difference_hessian(surface, x)[0]) < -0.01).sum())


def test_the_calls_grow_less_than_the_coordinates():
    calls = {}
    for atoms in (3, 15):
        surface, ends = _valley(atoms)
        band = nudged_elastic_band(surface, *ends, NEBSettings(
            n_images=6, fmax=0.3, climb=False, optimizer="lbfgs"))
        top = spline_maximum(band, band.peak_index)
        found = surrogate_following(
            surface, top["x"], top["tangent"],
            known=list(zip(band.images, band.energies_eV, band.forces)))
        assert found.converged and _order(surface, found.x) == 1, found.reason
        assert found.energy_eV == pytest.approx(0.5, abs=1e-3)
        calls[atoms] = found.force_calls
    assert calls[15] < 60                     # one Hessian takes 90, and 18 for 3 atoms
    assert calls[15] < 3.5 * calls[3]         # for 5 times the coordinates


def test_a_second_negative_curvature_is_left_and_a_minimum_is_no_saddle():
    surface, ends = _valley(3, extra=2.5)
    x = np.zeros(9)
    assert _order(surface, x) == 2
    found = surrogate_following(surface, x, np.eye(9)[0])
    assert found.converged and found.escaped_modes >= 1 and _order(surface, found.x) == 1
    surface, ends = _valley(3)
    found = surrogate_following(surface, ends[0], np.eye(9)[0])
    assert not found.converged and "no negative curvature" in found.reason
    short = surrogate_following(surface, ends[0] * 0.5, np.eye(9)[0],
                                SurrogateFollowingSettings(max_evaluations=4))
    assert not short.converged and short.reason == "evaluation limit"


def test_the_lowest_mode_is_of_the_forces_not_of_the_guess():
    rng = np.random.default_rng(3)
    for n in (6, 40):
        q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        values = np.concatenate([[-2.0, -0.4], np.geomspace(0.1, 50.0, n - 2)])
        h = q @ np.diag(values) @ q.T
        noise = rng.normal(size=(n, n))
        guess = h + 0.3 * (noise + noise.T)
        seen = []
        common = dict(h=0.01, max_iterations=30, residual_floor_eV_A2=0.01, tolerance=0.01)
        surface = lambda x: (0.5 * float(x @ h @ x), -h @ x)  # noqa: B023
        zero = np.zeros(n)
        first = davidson_lowest(surface, zero, zero, rng.normal(size=n), guess, seen=seen, **common)
        assert first.converged and first.curvature_eV_A2 == pytest.approx(-2.0, abs=0.01)
        assert len(seen) == first.force_calls <= n
        second = davidson_lowest(surface, zero, zero, rng.normal(size=n), guess,
                                 against=[first.vector], min_iterations=min(6, n - 1), **common)
        assert second.curvature_eV_A2 == pytest.approx(-0.4, abs=0.02)


def test_the_stepper_with_a_memory_takes_a_band_to_the_same_top_in_fewer_calls():
    surface, ends = _valley(4)
    bands = {name: nudged_elastic_band(surface, *ends, NEBSettings(n_images=6, optimizer=name))
             for name in ("fire", "lbfgs")}
    assert all(b.converged for b in bands.values())
    assert all(b.energies_eV.max() == pytest.approx(0.5, abs=2e-3) for b in bands.values())
    assert bands["lbfgs"].force_calls < 0.6 * bands["fire"].force_calls
    with pytest.raises(ValueError, match="optimizer"):
        NEBSettings(optimizer="newton")


@every("jolt_A", [2.0, 0.0])
def test_a_band_lost_by_the_stepper_with_a_memory_goes_on_from_its_best(jolt_A, monkeypatch):
    """After five good steps the stepper throws the images about, or leaves them."""
    surface, ends = _valley(4)
    good, calls, rng = LimitedBFGS.step, [], np.random.default_rng(0)

    def step(self, x, forces):
        calls.append(None)
        if len(calls) <= 5:
            return good(self, x, forces)
        return x + jolt_A * rng.normal(size=x.size)

    monkeypatch.setattr(LimitedBFGS, "step", step)
    band = nudged_elastic_band(surface, *ends, NEBSettings(n_images=6, optimizer="lbfgs",
                                                           max_steps=400))
    assert band.converged and band.energies_eV.max() == pytest.approx(0.5, abs=2e-3)
    assert len(calls) <= 5 + STALLED_STEPS + 1


def test_updates_alone_do_not_make_a_saddle():
    """The search from this start ended on a flat place with a curvature of +0.004 eV/A^2
    along a mode that the updated Hessian still had as negative."""
    rng = np.random.default_rng(1006)
    center, height, width = (rng.uniform(-1.5, 1.5, (6, 3)), rng.uniform(-2, 2, 6),
                             rng.uniform(0.3, 0.8, 6))

    def surface(x):
        d = x - center
        g = height * np.exp(-(d**2).sum(axis=1) / (2.0 * width**2))
        return float(g.sum()), (g / width**2) @ d

    start, mode = rng.uniform(-2, 2, 3), rng.normal(size=3)
    found = eigenvector_following(surface, start, mode_hint=mode, fmax=0.02)
    lowest = np.linalg.eigvalsh(finite_difference_hessian(surface, found.x, 1e-3)[0])[0]
    assert not found.converged or lowest < 0.0


def test_a_hop_by_every_refinement():
    pytest.importorskip("ase")
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.atoms import find_saddle, minimum_energy_path, relax_to_minimum
    slab = fcc100("Cu", (3, 3, 2), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    half = slab.cell[0, 0] / 6
    x, y, _ = slab.positions[13]
    ends = []
    for side in (1, -1):
        end = slab.copy()
        add_adsorbate(end, "Cu", 1.8, position=(x + side * half, y + half))
        ends.append(relax_to_minimum(end, EMT())["atoms"])
    loose = NEBSettings(n_images=5, fmax=0.3, climb=False, optimizer="lbfgs")
    found = {how: minimum_energy_path(*ends, EMT(), settings=loose, refine=how, descend=False)
             for how in ("eigenvector", "surrogate")}
    full, light = (found[how]["saddle"] for how in found)
    assert found["surrogate"]["verification"]["order"] == 1
    assert light["energy_eV"] == pytest.approx(full["energy_eV"], abs=1e-3)
    assert light["force_calls"] < 0.6 * full["force_calls"]
    again = find_saddle(found["surrogate"]["start_images"][2], EMT(), method="surrogate",
                        direction=ends[1].positions - ends[0].positions, descend=False)
    assert again["trusted"] and again["saddle"]["energy_eV"] == pytest.approx(
        full["energy_eV"], abs=1e-3)
