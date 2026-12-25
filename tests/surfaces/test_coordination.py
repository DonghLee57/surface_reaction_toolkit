"""Generalized coordination numbers against a count on the lattice itself."""

import itertools

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.build import (
    bcc110,
    bulk,
    fcc100,
    fcc110,
    fcc111,
    fcc211,
    hcp0001,
    molecule,
)
from surface_cases import vacancy_111

from srxnkit.surfaces import (
    coordination_numbers,
    generate_slabs,
    place_molecule,
    slab_sites,
)

NEAREST = [np.array(v) for v in itertools.product((-1, 0, 1), repeat=3)
           if sum(map(abs, v)) == 2]


def _half_crystal(plane, *points):
    """``(CN of the first point, sum over the union of the neighbors)`` for
    points of the fcc lattice, in halves of its cube, that is filled up to
    ``plane . x = 0``."""
    def neighbors(x):
        return [tuple((x + v).tolist()) for v in NEAREST if plane @ (x + v) <= 0]
    plane, points = np.array(plane), [np.array(p) for p in points]
    assert all(plane @ p <= 0 and p.sum() % 2 == 0 for p in points)
    union = {n for p in points for n in neighbors(p)} - {tuple(p.tolist()) for p in points}
    return len(neighbors(points[0])), sum(len(neighbors(np.array(n))) for n in union)


def _top(slab):
    return int(np.argmax(slab.positions[:, 2]))


@pytest.mark.parametrize("build, size, plane, cn, gcn", [
    (fcc111, (1, 1, 5), (1, 1, 1), 9, (6 * 9 + 3 * 12) / 12),
    (fcc100, (1, 1, 5), (1, 0, 0), 8, (4 * 8 + 4 * 12) / 12),
    (fcc110, (1, 1, 7), (1, 1, 0), 7, (2 * 7 + 4 * 11 + 1 * 12) / 12),
    (fcc211, (3, 1, 5), (2, 1, 1), 7, 5.5),
])
def test_the_outermost_atom_of_a_facet(build, size, plane, cn, gcn):
    slab = build("Pt", size, a=3.92, vacuum=8.0)
    found = coordination_numbers(slab)
    top = _top(slab)
    assert _half_crystal(plane, (0, 0, 0)) == (cn, pytest.approx(12 * gcn))
    assert found.cn[top] == cn and found.gcn[top] == pytest.approx(gcn)


@pytest.mark.parametrize("plane", [(5, 3, 1), (3, 1, 1), (3, 2, 1), (2, 1, 0)])
def test_every_exposed_atom_of_a_stepped_or_kinked_facet(plane):
    """An atom ``n`` layers down of the half crystal, for every ``n`` that is not
    yet bulk."""
    step = 1 if any(h % 2 for h in plane) and not all(h % 2 for h in plane) else 2
    want = []
    for depth in range(0, 40, step):
        # a lattice point that far down
        x = next(p for p in itertools.product(range(-7, 8), repeat=3)
                 if sum(p) % 2 == 0 and np.dot(plane, p) == -depth)
        cn, total = _half_crystal(plane, x)
        if total == 144:
            break
        want.append((cn, round(total / 12, 6)))
    slab = generate_slabs(bulk("Pt", "fcc", a=3.92, cubic=True), plane,
                          min_thickness_A=16.0, vacuum_A=12.0)[0].atoms
    found = coordination_numbers(slab)
    down = np.argsort(-slab.positions[:, 2])[:len(want)]
    got = [(int(found.cn[i]), round(float(found.gcn[i]), 6)) for i in down]
    assert got == want and len(want) > 3


@pytest.mark.parametrize("build, plane, sites", [
    (fcc111, (1, 1, 1), {("bridge", 2): ([(0, 0, 0), (1, -1, 0)], 18),
                         ("hollow", 1): ([(0, 0, 0), (1, -1, 0), (1, 0, -1)], 22),
                         ("hollow", 2): ([(0, 0, 0), (1, -1, 0), (0, -1, 1)], 22)}),
    (fcc100, (1, 0, 0), {("bridge", None): ([(0, 0, 0), (0, 1, 1)], 18),
                         ("hollow", 1): ([(0, 0, 0), (0, 1, 1), (0, 1, -1), (0, 2, 0)], 26)}),
])
def test_bridges_and_hollows_count_each_neighbor_once(build, plane, sites):
    slab = build("Pt", (1, 1, 5), a=3.92, vacuum=8.0)
    found = coordination_numbers(slab)
    want = sorted(round(_half_crystal(plane, *points)[1] / most, 6)
                  for points, most in sites.values())
    got = sorted(round(found.of_site(s), 6) for s in slab_sites(slab)[0] if s.kind != "top")
    assert got == want


def test_the_sites_of_fcc_111_have_their_published_values():
    slab = fcc111("Pt", (2, 2, 5), a=3.92, vacuum=8.0)
    found = coordination_numbers(slab)
    values = {s.label: found.of_site(s) for s in slab_sites(slab)[0]}
    assert values == {"top1": pytest.approx(7.50), "bridge2": pytest.approx(7.33, abs=0.005),
                      "hollow3-L2": pytest.approx(6.95, abs=0.005),
                      "hollow3-L1": pytest.approx(7.50)}
    hcp = hcp0001("Ru", (1, 1, 5), a=2.71, c=4.28, vacuum=8.0)
    values = [coordination_numbers(hcp).of_site(s) for s in slab_sites(hcp)[0]]
    assert sorted(values) == pytest.approx([6.954545, 7.333333, 7.5, 7.5])


def test_beside_a_vacancy():
    """The six atoms around it lose one neighbor each, in a 3x3 cell two are left
    that do not."""
    slab = vacancy_111()
    found = coordination_numbers(slab)
    top = np.flatnonzero(slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1)
    assert sorted(found.cn[top]) == [8.0] * 6 + [9.0] * 2
    rim = [i for i in top if found.cn[i] == 8]
    for i in rim:
        near = found.neighbors[i][:, 0]
        above = [j for j in near if j in top]
        below = [j for j in near if j not in top]
        assert len(above) == 5 and len(below) == 3
        want = sum(8 if j in rim else 9 for j in above) + sum(found.cn[j] for j in below)
        assert found.gcn[i] == pytest.approx(want / 12) and found.gcn[i] < 7.5


def _described(slab, how, rng):
    out = slab.copy()
    if how == "2x2":
        out = out.repeat((2, 2, 1))
    elif how == "turned":
        out.rotate(33.0, "z", rotate_cell=True)
    elif how == "moved":
        out.positions += rng.uniform(-9, 9, 3) * [1, 1, 0]
        out.wrap()
    elif how == "renumbered":
        out = out[rng.permutation(len(out))]
    else:
        out.set_cell(np.array([[2, 1, 0], [-7, -3, 0], [0, 0, 1]]) @ out.cell[:])
        out.wrap()
    return out


@pytest.mark.parametrize("how", ["2x2", "turned", "moved", "renumbered", "skewed"])
@pytest.mark.parametrize("build", [lambda: fcc211("Pt", (3, 1, 4), a=3.92, vacuum=8.0),
                                   vacancy_111])
def test_the_numbers_are_those_of_the_surface_not_of_its_cell(build, how):
    slab = build()
    other = _described(slab, how, np.random.default_rng(5))
    times = len(other) // len(slab)

    def numbers(s, n=1):
        found = coordination_numbers(s)
        sites = [round(found.of_site(q), 6) for q in slab_sites(s)[0]
                 if q.kind != "hollow" and "r1.96" not in q.label]
        return (sorted(np.round(np.repeat(found.gcn, n), 6).tolist()), sorted(set(sites)))
    assert numbers(other) == numbers(slab, times)


def test_adsorbates_are_not_neighbors_and_molecules_have_theirs():
    slab = fcc111("Pt", (2, 2, 4), a=3.92, vacuum=8.0)
    site = next(s for s in slab_sites(slab)[0] if s.kind == "hollow")
    covered = place_molecule(slab, Atoms("O"), site, height_A="bonded")
    bare, found = coordination_numbers(slab), coordination_numbers(covered)
    assert np.isnan(found.cn[-1]) and np.array_equal(found.gcn[:-1], bare.gcn)
    assert found.of_site(site) == bare.of_site(site)
    alone = coordination_numbers(Atoms("Pt", [[0, 0, 0]]))
    assert alone.cn[0] == 0 and alone.gcn[0] == 0
    cluster = Atoms("Pt4", 2.77 / np.sqrt(2) * np.array(
        [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]))
    assert np.allclose(coordination_numbers(cluster).gcn, 9 / 12)
    assert coordination_numbers(molecule("CH4"), cutoff_A=1.3, cn_max=4).cn[0] == 4


def test_a_crystal_other_than_close_packed_says_so():
    slab = bcc110("Fe", (1, 1, 6), a=2.87, vacuum=8.0)
    found = coordination_numbers(slab, cn_max=8)
    # (110) of bcc: four neighbors in the plane, two below
    assert found.cn[_top(slab)] == 6 and found.gcn[_top(slab)] == (4 * 6 + 2 * 8) / 8
    bridge = next(s for s in slab_sites(slab)[0] if s.kind == "bridge")
    with pytest.raises(ValueError, match="union_max"):
        found.of_site(bridge)
    assert found.of_site(bridge, union_max=14) > 0
    for wrong in (dict(cn_max=0), dict(cutoff_A=-1.0), dict(elements=["Au"])):
        with pytest.raises(ValueError):
            coordination_numbers(slab, **wrong)
