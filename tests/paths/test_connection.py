"""The connection database: identity, the next pair, the minimax chain, and the
loop it steers joining the two outer Muller-Brown minima through the
intermediate one."""

from __future__ import annotations

import numpy as np
import pytest
from muller_brown import INTERMEDIATE, MINIMUM_A, SADDLE, SADDLE_ENERGY, muller_brown

from srxnkit.paths import (
    ConnectionGraph,
    NEBSettings,
    band_maxima,
    nudged_elastic_band,
)
from srxnkit.saddles import DimerSettings, descend_from_saddle, dimer_search, minimize

# the second Muller-Brown saddle, between the intermediate and the far minimum
SADDLE_BC = np.array([0.21249, 0.29299, 0.0])
MINIMUM_C = np.array([0.62350, 0.02804, 0.0])


def _line(n):
    """``n`` one-atom minima on a line, 1 A apart, energies 0, -0.1, ..."""
    g = ConnectionGraph()
    for k in range(n):
        g.add_minimum([float(k), 0.0, 0.0], -0.1 * k, origin=f"m{k}")
    return g


def test_a_structure_within_the_tolerance_is_the_same_minimum():
    g = ConnectionGraph(tolerance_A=0.2)
    a = g.add_minimum([0.0, 0.0, 0.0], 0.0)
    assert g.add_minimum([0.15, 0.0, 0.0], -1.0) == a
    assert g.add_minimum([0.3, 0.0, 0.0], 0.0) == 1
    assert len(g.minima) == 2 and g.minima[a].energy_eV == 0.0


def test_a_known_saddle_is_not_added_twice_and_a_self_loop_joins_nothing():
    g = _line(2)
    s = g.add_saddle([0.5, 0.0, 0.0], 0.5, (0, 1))
    assert g.add_saddle([0.55, 0.0, 0.0], 0.4, (0, 1)) == s
    g.add_saddle([0.0, 3.0, 0.0], 0.2, (0, 0))
    assert g.component(0) == {0, 1}
    with pytest.raises(IndexError):
        g.add_saddle([9.0, 0.0, 0.0], 0.0, (0, 5))


def test_the_next_pair_bridges_the_shortest_gap_first():
    g = _line(4)                     # 0 ... 3, the endpoints 3 A apart
    g.add_saddle([0.5, 0.0, 0.0], 0.3, (0, 1))
    # 0-1 is joined: the route runs 0 -> 1 free, then 1 -> 2 -> 3 in 1 A gaps
    assert g.next_pair(0, 3) == (1, 2)
    g.add_saddle([1.5, 0.0, 0.0], 0.2, (1, 2))
    assert g.next_pair(0, 3) == (2, 3)
    g.add_saddle([2.5, 0.0, 0.0], 0.1, (2, 3))
    assert g.connected(0, 3) and g.next_pair(0, 3) is None


def test_a_pair_that_used_up_its_attempts_is_routed_around():
    g = _line(3)
    g.add_minimum([1.0, 1.0, 0.0], 0.0)          # 3: a detour beside 1
    assert g.next_pair(0, 2) == (0, 1)
    for _ in range(g.max_attempts):
        g.record_attempt(0, 1)
    assert g.next_pair(0, 2) not in {(0, 1), (1, 0)}
    for p in range(3):
        for q in range(p + 1, 4):
            while g.attempts(p, q) < g.max_attempts:
                g.record_attempt(p, q)
    assert g.next_pair(0, 2) is None and not g.connected(0, 2)


def test_the_chain_with_the_lowest_highest_saddle_wins_over_the_shorter():
    g = _line(3)
    g.add_saddle([1.0, 2.0, 0.0], 1.0, (0, 2))        # direct, but high
    g.add_saddle([0.5, 0.0, 0.0], 0.4, (0, 1))
    g.add_saddle([1.5, 0.0, 0.0], 0.3, (1, 2))
    path = g.path(0, 2)
    assert path.minima == [0, 1, 2] and path.saddles == [1, 2]
    assert path.highest_saddle_eV == pytest.approx(0.4)
    assert path.rate_limiting_step == 0
    assert path.overall_barrier_eV == pytest.approx(0.4)
    steps = path.steps
    assert steps[1]["forward_barrier_eV"] == pytest.approx(0.3 + 0.1)
    assert steps[1]["reaction_energy_eV"] == pytest.approx(-0.1)
    assert path.intermediates_below_endpoints == []
    # of two pairs of saddles, the lower is the edge
    g.add_saddle([1.5, -1.0, 0.0], 0.25, (1, 2))
    assert g.path(0, 2).saddles == [1, 3]
    assert g.path(0, 2).to_dict()["rate_limiting_step"] == 0


def test_an_intermediate_below_both_endpoints_is_named():
    g = ConnectionGraph()
    for k, e in enumerate((0.0, -0.5, -0.2)):
        g.add_minimum([float(k), 0.0, 0.0], e)
    g.add_saddle([0.5, 0.0, 0.0], 0.3, (0, 1))
    g.add_saddle([1.5, 0.0, 0.0], 0.1, (1, 2))
    path = g.path(0, 2)
    assert path.intermediates_below_endpoints == [1]
    assert g.path(0, 0).saddles == [] and g.path(0, 0).minima == [0]


def test_unjoined_endpoints_have_no_path():
    g = _line(2)
    assert g.path(0, 1) is None
    record = g.to_dict()
    assert record["minima"][1]["origin"] == "m1" and record["saddles"] == []


def test_the_loop_joins_the_outer_minima_through_the_intermediate():
    """The band from the deepest minimum to the far one climbs to the higher
    saddle only. Its descent finds the intermediate, and the next pair is the
    intermediate and the far minimum."""
    first = minimize(muller_brown, MINIMUM_A, fmax=1e-5).x
    last = minimize(muller_brown, MINIMUM_C, fmax=1e-5).x
    g = ConnectionGraph(tolerance_A=0.05)
    start = g.add_minimum(first, muller_brown(first)[0], "initial")
    end = g.add_minimum(last, muller_brown(last)[0], "final")
    pairs = []
    for _cycle in range(5):
        pair = g.next_pair(start, end)
        if pair is None:
            break
        pairs.append(pair)
        a, b = pair
        g.record_attempt(a, b)
        band = nudged_elastic_band(muller_brown, g.minima[a].x, g.minima[b].x,
                                   NEBSettings(n_images=9, fmax=1e-3))
        top = band.climbing_index
        saddle = dimer_search(muller_brown, band.images[top], band.tangents[top],
                              DimerSettings(fmax=1e-4))
        sides = descend_from_saddle(muller_brown, saddle.x, saddle.mode, fmax=1e-5)
        ends = [g.add_minimum(r.x, r.energy_eV, f"saddle {len(g.saddles)}")
                for r in sides.values()]
        g.add_saddle(saddle.x, saddle.energy_eV, ends)
    assert g.connected(start, end)
    assert pairs == [(start, end), (2, end)]
    path = g.path(start, end)
    assert len(path.saddles) == 2
    middle = g.minima[path.minima[1]]
    assert np.allclose(middle.x, INTERMEDIATE, atol=2e-3)
    first_saddle, second_saddle = (g.saddles[s] for s in path.saddles)
    assert np.allclose(first_saddle.x, SADDLE, atol=2e-3)
    assert np.allclose(second_saddle.x, SADDLE_BC, atol=2e-3)
    assert path.highest_saddle_eV == pytest.approx(SADDLE_ENERGY, abs=1e-5)
    assert path.rate_limiting_step == 0


def test_band_maxima_are_interior_highest_first_and_count_a_flat_top_once():
    assert band_maxima([0.0, 0.5, 0.2, 0.8, 0.1]) == [3, 1]
    assert band_maxima([0.0, 0.5, 0.5, 0.0]) == [1]
    assert band_maxima([0.0, 0.0005, 0.0]) == []
    assert band_maxima([0.0, 1.0]) == []


def test_a_band_across_the_intermediate_has_one_maximum_per_step():
    first = minimize(muller_brown, MINIMUM_A, fmax=1e-5).x
    last = minimize(muller_brown, MINIMUM_C, fmax=1e-5).x
    band = nudged_elastic_band(muller_brown, first, last,
                               NEBSettings(n_images=13, fmax=1e-3))
    maxima = band_maxima(band.energies_eV)
    assert len(maxima) == 2 and maxima[0] == band.climbing_index
    other = band.images[maxima[1]]
    assert np.linalg.norm(other - SADDLE_BC) < 0.15


def test_a_lower_route_is_asked_for_around_the_highest_saddle():
    """0 and 1 joined directly over a high saddle; 2 is a minimum off to the
    side. Below the high saddle the pair to try is one through 2, and a pair
    joined only above the threshold is not tried again."""
    g = _line(2)
    g.add_minimum([0.5, 1.0, 0.0], -0.05)                   # 2
    g.add_saddle([0.5, 0.0, 0.0], 1.0, (0, 1))
    assert g.next_pair(0, 1) is None                         # joined
    below = g.path(0, 1).highest_saddle_eV - 1e-3
    assert g.next_pair(0, 1, below) in {(0, 2), (2, 1)}
    g.add_saddle([0.25, 0.5, 0.0], 0.4, (0, 2))
    assert g.next_pair(0, 1, below) == (2, 1)
    g.add_saddle([0.75, 0.5, 0.0], 0.3, (2, 1))
    path = g.path(0, 1)
    assert path.minima == [0, 2, 1] and path.highest_saddle_eV == pytest.approx(0.4)
    # nothing lower is left to try: every pair under 0.4 is joined or barred
    assert g.next_pair(0, 1, path.highest_saddle_eV - 1e-3) is None


def test_minima_above_the_threshold_are_not_routed_through():
    g = _line(2)
    g.add_minimum([0.5, 1.0, 0.0], 0.8)                     # 2: too high to help
    g.add_saddle([0.5, 0.0, 0.0], 0.5, (0, 1))
    assert g.next_pair(0, 1, 0.5 - 1e-3) is None
    assert g.next_pair(0, 1, 10.0) is None                   # joined below 10


def test_a_same_minimum_predicate_merges_what_distance_keeps_apart():
    """Two minima far apart that the caller calls one state (the same bonds,
    say) are one minimum; saddles are still told apart by distance."""
    def same(a, b):
        return np.sign(a[0]) == np.sign(b[0])
    g = ConnectionGraph(tolerance_A=0.1, same_minimum=same)
    assert g.add_minimum([1.0, 0.0, 0.0], 0.0) == 0
    assert g.add_minimum([3.0, 2.0, 0.0], -0.1) == 0
    assert g.minima[0].energy_eV == 0.0                  # the first one is kept
    assert g.add_minimum([-1.0, 0.0, 0.0], 0.2) == 1
    g.add_saddle([0.0, 0.0, 0.0], 1.0, (0, 1))
    assert g.find_saddle([0.0, 1.0, 0.0]) is None


def _every_chain(g, start, end):
    """The saddle energies of every chain that visits no minimum twice."""
    out = []

    def walk(at, seen, over):
        if at == end:
            out.append(tuple(over))
            return
        for s in g.saddles:
            if at in s.minima and s.minima[0] != s.minima[1]:
                other = sum(s.minima) - at
                if other not in seen:
                    walk(other, seen | {other}, [*over, s.energy_eV])
    walk(start, {start}, [])
    return out


@pytest.mark.parametrize("seed", range(20))
def test_the_chain_is_the_best_of_all_and_the_same_from_either_end(seed):
    """Random networks of up to seven minima with parallel saddles, loops and
    parts that are not joined, against every chain written out."""
    rng = np.random.default_rng(seed)
    g = _line(int(rng.integers(3, 8)))
    n = len(g.minima)
    for k in range(int(rng.integers(1, 12))):
        a, b = (int(v) for v in rng.integers(n, size=2))
        g.add_saddle([k, 5.0, 0.0], float(rng.choice([0.3, 0.5, 0.7, 0.9]) + rng.random() / 50),
                     (a, b))
    for a, b in ((0, n - 1), (1, 2)):
        chains = _every_chain(g, a, b)
        there, back = g.path(a, b), g.path(b, a)
        assert g.connected(a, b) == bool(chains) == (there is not None)
        if not chains:
            assert back is None and g.next_pair(a, b) is not None
            continue
        best = min(sorted(c, reverse=True) for c in chains)
        assert sorted(there.energies_eV[1::2], reverse=True) == best
        assert back.minima == there.minima[::-1] and back.saddles == there.saddles[::-1]
        assert there.highest_saddle_eV == min(map(max, chains))
        for k, s in enumerate(there.saddles):
            assert set(g.saddles[s].minima) == set(there.minima[k:k + 2])
