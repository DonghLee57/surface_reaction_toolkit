"""A hydrogen passed between two held atoms, on two Morse curves: the band that
jumps over the saddle, the search that stalls, the descent that stops early."""

from types import SimpleNamespace

import numpy as np
import pytest

from srxnkit.paths.saddle_from_band import (
    ResolvedBand,
    bond_jumps,
    bond_orders,
    descend_to_ends,
    resolve_band,
    restarted_search,
    saddle_from_band,
)

A, B = np.array([0.0, 0, 0]), np.array([3.0, 0, 0])
PAIRS = [(0, 2), (1, 2)]


def _energy(h):
    """Morse wells of unequal depth at 1 A from each held atom."""
    return sum(depth * ((1 - np.exp(-2 * (np.linalg.norm(h - c) - 1))) ** 2 - 1)
               for depth, c in ((4.0, A), (4.5, B)))


def _gradient(h, d=1e-4):
    return np.array([(_energy(h + e) - _energy(h - e)) / (2 * d) for e in np.eye(3) * d])


def _hessian(h, d=1e-3):
    return np.array([(_gradient(h + e) - _gradient(h - e)) / (2 * d) for e in np.eye(3) * d])


def _with(h):
    return np.array([A, B, h])


def _relax(x, fmax):
    h = x[2].copy()
    while np.linalg.norm(g := _gradient(h)) > fmax:
        h -= 0.01 * g
    return _with(h), _energy(h)


def _state(x):
    return frozenset(k for k in (0, 1) if np.linalg.norm(x[2] - x[k]) < 1.3)


def _line(interior):
    """The band is straight here, whatever the forces."""
    def run(a, b):
        images = [a + t * (b - a) for t in np.linspace(0, 1, interior + 2)]
        return images, [_energy(i[2]) for i in images]
    return run


def _newton(steps, limit=0.02):
    """Steps to the saddle, each at most ``limit`` long: stalls when few."""
    def search(x, mode):
        h = x[2].copy()
        for _ in range(steps):
            w, v = np.linalg.eigh(_hessian(h))
            c = v.T @ _gradient(h) / np.abs(w)
            step = v @ np.where(w == w.min(), c, -c)
            h += step * min(1.0, limit / max(np.linalg.norm(step), 1e-12))
        f = np.linalg.norm(_gradient(h))
        up = np.zeros((3, 3))
        up[2] = np.linalg.eigh(_hessian(h))[1][:, 0]
        return SimpleNamespace(x=_with(h), mode=up, fmax=f, converged=f < 1e-3)
    return search


@pytest.fixture(scope="module")
def ends():
    return _relax(_with(A + [1.0, 0, 0]), 1e-3)[0], _relax(_with(B - [1.0, 0, 0]), 1e-3)[0]


def test_a_band_that_jumps_is_refined_until_it_does_not(ends):
    coarse = resolve_band(_line(2), *ends, PAIRS, max_bands=1, max_change=0.5)
    assert not coarse.resolved and coarse.intervals == []
    fine = resolve_band(_line(2), *ends, PAIRS, max_change=0.5)
    assert fine.resolved and len(fine.levels) == len(fine.intervals) + 1 > 1
    assert fine.peak is not None                     # also when the jump is beside the top
    assert fine.energies.max() > coarse.energies.max()
    assert fine.intervals[0] == (0, 2)               # so the first interval was widened


def test_a_top_below_an_unsettled_end_is_still_the_top():
    x = [np.zeros((1, 3))] * 7
    band = ResolvedBand([(x, np.array([1.35, 0.78, 1.12, 0.02, -0.3, -0.4, -0.4]))], [], True)
    assert band.peak == 2
    assert ResolvedBand([(x[:3], np.array([3.0, 2.0, 1.0]))], [], True).peak is None


def test_a_ripple_is_not_a_top():
    x = [np.zeros((1, 3))] * 4
    assert ResolvedBand([(x, np.array([0.0, 0.003, -0.06, -0.1]))], [], True).peak is None


def test_the_jump_beside_the_top_is_entered_first():
    """One atom leaves a site across image 2, another settles at the far end."""
    def frame(a, b):
        return np.array([[0.0, 0, 0], [a, 0, 0], [0, 9.0, 0], [b, 9.0, 0]])
    coarse = ([frame(*r) for r in ((1, 4), (1.05, 4), (1.4, 4), (3, 3.5), (3, 3.2), (3, 1))],
              [0.0, 0.2, 1.3, 0.6, 0.3, 0.1])
    asked = []

    def run(a, b):
        asked.append((a[1, 0], b[1, 0]))
        images = [a + t * (b - a) for t in np.linspace(0, 1, 9)]
        return images, 1.5 - (np.linspace(0, 1, 9) - 0.4) ** 2

    band = resolve_band(run, coarse[0][0], coarse[0][-1], [(0, 1), (2, 3)], first=coarse,
                        max_change=0.5)
    assert asked == [(1.05, 1.4)]
    assert band.resolved and band.jumps == ()
    alone = resolve_band(run, coarse[0][0], coarse[0][-1], [(2, 3)], first=coarse,
                         max_change=0.5)
    assert len(alone.levels) == 1 and alone.jumps == (4,)     # reported, not entered


def test_an_approach_is_not_a_jump():
    far = [np.array([[0.0, 0, 0], [r, 0, 0]]) for r in (4.0, 2.4, 1.6, 1.25, 1.0)]
    assert bond_jumps(bond_orders(far, [(0, 1)])) == []
    assert bond_jumps(bond_orders([far[1], far[-1]], [(0, 1)])) == [0]


def test_a_bond_across_the_cell_edge_is_whole():
    x = np.array([[0.1, 0, 0], [9.2, 0, 0]])
    y = np.array([[0.1, 0, 0], [7.0, 0, 0]])
    orders = bond_orders([x, y], [(0, 1)], cell=np.eye(3) * 10, pbc=(True,) * 3)
    assert orders[0, 0] == pytest.approx(1.0) and orders[1, 0] < 0.01


def test_from_a_coarse_band_to_a_saddle_that_joins_the_ends(ends):
    out = saddle_from_band(_line(2), _newton(2, 0.003), _relax, *ends, PAIRS, _state,
                           max_change=0.5, max_restarts=20)
    assert out.joins_the_ends and out.search.restarts > 0
    h = out.search.result.x[2]
    assert np.count_nonzero(np.linalg.eigvalsh(_hessian(h)) < 0) == 1
    assert set(out.matches) == {"plus", "minus"}


def test_a_search_that_no_longer_gains_is_given_up():
    calls = []

    def stuck(x, mode):
        calls.append(1)
        return SimpleNamespace(x=x, mode=mode, fmax=0.3, converged=False)

    out = restarted_search(stuck, 0.0, max_restarts=50)
    assert not out.converged and len(calls) == 3


def test_a_shelf_is_not_taken_for_an_intermediate():
    def relax(x, fmax):                    # stops at 1 until asked for 0.02
        side = np.sign(x[0, 0])
        return np.full((1, 3), side * (1.0 if fmax > 0.02 else 2.0)), 0.0

    sides = descend_to_ends(relax, np.zeros((1, 3)), np.ones(3),
                            lambda x: int(round(x[0, 0])), -1, 2)
    assert sides["minus"].reached == "initial" and sides["minus"].shelf == ()
    assert sides["plus"].reached == "final" and sides["plus"].shelf == (1,)
    other = descend_to_ends(relax, np.zeros((1, 3)), np.ones(3),
                            lambda x: int(round(x[0, 0])), -1, 5)
    assert other["plus"].reached is None and other["plus"].fmax == 0.01


def test_a_descent_that_returns_to_the_saddle_starts_from_farther():
    started = []

    def relax(x, fmax):                    # undoes a displacement below 0.3 A
        started.append(float(x[0, 0]))
        return (np.zeros((1, 3)) if abs(x[0, 0]) < 0.3 else np.sign(x) * 2.0), 0.0

    sides = descend_to_ends(relax, np.zeros((1, 3)), np.array([1.0, 0, 0]),
                            lambda x: int(round(x[0, 0])), -2, 2)
    assert (sides["plus"].reached, sides["minus"].reached) == ("final", "initial")
    assert started == pytest.approx([0.1, 0.2, 0.4, -0.1, -0.2, -0.4])


def test_a_jump_next_to_an_image_level_with_the_top_is_entered():
    """Energies of a band whose proton jumps between its fifth and sixth image,
    0.01 eV below the highest, the fourth."""
    lengths = (0.99, 0.99, 0.98, 0.98, 0.98, 2.43, 2.64, 2.73, 2.79)
    energies = np.array([-1.16, -1.08, -0.68, -0.55, -0.56, -0.69, -1.02, -1.22, -1.30])
    images = [np.array([[0.0, 0, 0], [r, 0, 0]]) for r in lengths]
    assert list(ResolvedBand([(images, energies)], [], True).top) == [3, 4]
    asked = []

    def run(a, b):
        asked.append((a[1, 0], b[1, 0]))
        return [a + t * (b - a) for t in np.linspace(0, 1, 9)], -((np.linspace(-1, 1, 9)) ** 2)

    band = resolve_band(run, images[0], images[-1], [(0, 1)], first=(images, energies))
    assert asked[0] == (0.98, 2.43) and band.resolved
