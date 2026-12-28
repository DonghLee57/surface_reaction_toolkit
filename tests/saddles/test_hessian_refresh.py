"""Eigenvector following from a Hessian that is not the surface's: another
potential's, or an old one's.  It notices, computes its own, and arrives."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every
from muller_brown import INTERMEDIATE, MINIMUM_A, SADDLE, muller_brown

from srxnkit.saddles import descend_from_saddle, eigenvector_following
from srxnkit.saddles.curvature import finite_difference_hessian

FMAX = 0.03                              # eV/A

D, A, R0 = 1.0, 1.5, 1.2                 # eV, 1/A, A: two Morse wells
ENDS = 4.0                               # A between the atoms that hold them


def morse_pair(x):
    """An atom between two others 4 A apart on x, bound to either by a Morse
    well and to the line between them by a spring: a symmetric transfer."""
    x = np.asarray(x, float)
    energy, force = 0.5 * 2.0 * (x[1] ** 2 + x[2] ** 2), np.array([0.0, -2 * x[1], -2 * x[2]])
    for side, sign in ((-ENDS / 2, 1.0), (ENDS / 2, -1.0)):
        r = sign * (x[0] - side)
        t = np.exp(-A * (r - R0))
        energy += D * (t * t - 2 * t)
        force[0] -= sign * 2 * D * A * (t - t * t)
    return energy, force


def morse_minimum() -> float:
    """How far from the middle the atom rests, from the energy alone."""
    x = np.linspace(0.3, 1.2, 90001)
    left, right = (np.exp(-A * (ENDS / 2 + s * x - R0)) for s in (1.0, -1.0))
    return float(x[np.argmin(left**2 - 2 * left + right**2 - 2 * right)])


def perturbed(hessian, kind):
    rng = np.random.default_rng(5)
    n = len(hessian)
    if kind == "noise":
        size = np.abs(np.linalg.eigvalsh(hessian)).max()
        noise = rng.normal(size=(n, n)) * size
        return hessian + 0.5 * (noise + noise.T)
    if kind == "soft":                   # a tenth of every curvature
        return 0.1 * hessian
    if kind == "stiff":
        return 10.0 * hessian
    return -hessian                      # every curvature of the wrong sign


SURFACES = {
    "Muller-Brown": (muller_brown, SADDLE, [0.05, -0.04, 0.05], (MINIMUM_A, INTERMEDIATE)),
    "Morse transfer": (morse_pair, np.zeros(3), [0.12, 0.05, -0.05],
                       ([morse_minimum(), 0, 0], [-morse_minimum(), 0, 0])),
}


@every("kind", ["noise", "soft", "stiff", "reversed"])
@every("name", SURFACES)
def test_a_search_given_a_wrong_hessian_reaches_its_saddle(name, kind):
    surface, saddle, off, minima = SURFACES[name]
    x0 = saddle + np.array(off)
    true, _ = finite_difference_hessian(surface, x0)
    found = eigenvector_following(surface, x0, initial_hessian=perturbed(true, kind),
                                  fmax=FMAX, max_steps=100)
    assert found.converged and found.fmax <= FMAX
    assert np.allclose(found.x, saddle, atol=0.02)
    curvatures = np.linalg.eigvalsh(finite_difference_hessian(surface, found.x)[0])
    assert np.count_nonzero(curvatures < 0.0) == 1
    ends = [r.x for r in descend_from_saddle(surface, found.x, found.mode, fmax=1e-4).values()]
    for m in minima:
        assert min(np.linalg.norm(x - m) for x in ends) < 0.01


@pytest.mark.parametrize("kind", ["noise", "stiff", "reversed"])
def test_an_adatom_hop_is_found_from_a_wrong_hessian(kind):
    """A Cu adatom on Cu(100), EMT, from beside the bridge between two hollows;
    the top layer moves as well."""
    pytest.importorskip("ase")
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    slab = fcc100("Cu", (2, 2, 3), vacuum=6.0)
    add_adsorbate(slab, "Cu", 1.9, "bridge")
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    slab.positions[-1] += [0.15, 0.1, 0.1]
    free = [i for i, a in enumerate(slab) if a.tag <= 1]

    def surface(x):
        atoms = slab.copy()
        atoms.positions[free] = np.reshape(x, (-1, 3))
        atoms.calc = EMT()
        return atoms.get_potential_energy(), atoms.get_forces()[free].ravel()

    x0 = slab.positions[free].ravel()
    true, _ = finite_difference_hessian(surface, x0)
    found = eigenvector_following(surface, x0, initial_hessian=perturbed(true, kind),
                                  fmax=FMAX, max_steps=100)
    assert found.converged and found.fmax <= FMAX
    curvatures = np.linalg.eigvalsh(finite_difference_hessian(surface, found.x)[0])
    assert np.count_nonzero(curvatures < -1e-3) == 1
    # down both sides: the adatom in the two hollows the bridge separates
    ends = [r.x[-3:] for r in descend_from_saddle(surface, found.x, found.mode,
                                                  fmax=0.01).values()]
    side = slab.cell[0, 0] / 2
    assert abs(np.linalg.norm((ends[0] - ends[1])[:2]) - side) < 0.02
    assert np.allclose((ends[0] + ends[1])[:2] / 2, found.x[-3:-1], atol=0.05)


def test_a_good_hessian_is_not_computed_again():
    found = eigenvector_following(muller_brown, SADDLE + 0.03, fmax=1e-5)
    assert found.converged and found.hessian_refreshes == 0


def test_a_hessian_of_another_size_is_refused():
    with pytest.raises(ValueError, match="for 3 coordinates"):
        eigenvector_following(muller_brown, SADDLE, initial_hessian=np.eye(2))


def turning(x):
    """A ridge along ``a`` that ends within half an A of ``b``, where ``a`` is a stiff
    bond and ``c`` the unstable direction: a hydrogen already handed over."""
    a, b, c = x
    here = np.exp(-(b / 0.5) ** 2)
    slope, ka, kc = -8.0 * b * here, 30.0 - 32.0 * here, here - 1.0
    energy = 0.5 * ka * a * a + 0.5 * kc * c * c + 0.25 * c**4 + 0.15 * (b - 1.5) ** 2
    return energy, -np.array([ka * a, -16.0 * slope * a * a + 0.5 * slope * c * c
                              + 0.3 * (b - 1.5), kc * c + c**3])


def test_a_mode_that_has_become_a_stiff_bond_is_not_climbed():
    """Before, all three rose by more than 5 eV: once the Hessian was computed anew,
    the direction the search began with was that of the bond.  So it was for one that
    is computed every few steps, and the mode kept from the last."""
    for start in ([0.02, 0.05, 0.02], [0.01, 0.1, 0.05], [0.03, 0.02, -0.03]):
        for every_n in (0, 3, 5, 10):
            found = eigenvector_following(turning, start, mode_hint=[1, 0, 0], fmax=1e-3,
                                          recompute_every=every_n)
            assert found.converged, (start, every_n, found.reason)
            curvatures = np.linalg.eigvalsh(finite_difference_hessian(turning, found.x)[0])
            assert np.count_nonzero(curvatures < 0.0) == 1, (start, every_n, curvatures)


def turned(hessian, scale, rng):
    """``scale`` times ``hessian``, its axes turned by some tens of degrees."""
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(np.eye(3) + 0.5 * (a - a.T))
    return scale * q @ hessian @ q.T


def test_a_search_led_astray_goes_back_to_where_the_force_was_least():
    """From beside the saddle, with a Hessian that is soft and turned: the search used to
    compute its own where it had been led, and did not come back."""
    saddle = np.zeros(3)
    true, _ = finite_difference_hessian(morse_pair, saddle)
    for seed in (2, 3, 12, 14, 15, 18):
        rng = np.random.default_rng(seed)
        x0 = saddle + 0.15 * rng.normal(size=3) / 3**0.5
        found = eigenvector_following(morse_pair, x0, fmax=FMAX, max_steps=100,
                                      initial_hessian=turned(true, 0.1, rng))
        assert found.converged and np.allclose(found.x, saddle, atol=0.02), seed
        assert found.force_calls <= 30
