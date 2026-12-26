"""Arrangements of several adsorbates against the binomials, against a count
of orbits by brute force, and against the distances that crowd them."""

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
from ase import Atoms
from ase.build import fcc100, fcc110, fcc111

from srxnkit.graphs.contacts import contact_distance
from srxnkit.numerics import minimum_image
from srxnkit.surfaces import coverage_candidates, slab_sites, write_candidates
from srxnkit.symmetry import SurfaceLattice, distinct_arrangements, surface_operations

CO = Atoms("CO", [[0, 0, 0], [0, 0, 1.15]])
A = 3.6
NEAREST = A / math.sqrt(2)


def _slab(build, n):
    return build("Cu", (n, n, 3), a=A, vacuum=8.0)


@pytest.mark.parametrize("build, n, adsorbates, orbits", [
    # side by side, and across the diagonal
    (fcc100, 2, [("O", 2)], [2, 4]),
    # every two of the four atoms are neighbors, periodic images included
    (fcc111, 2, [("O", 2)], [6]),
    (fcc100, 2, [("O", 3)], [4]),
    # 36 pairs: 18 along the edges and 18 across the squares
    (fcc100, 3, [("O", 2)], [18, 18]),
    # 27 pairs of neighbors; the 9 others are 1.73 apart
    (fcc111, 3, [("O", 2)], [9, 27]),
    (fcc100, 2, [(CO, 1), ("O", 1)], [4, 8]),
    (fcc111, 2, [(CO, 1), ("O", 1)], [12]),
    (fcc100, 2, [("O", 4)], [1]),
])
def test_adsorbates_on_the_tops(build, n, adsorbates, orbits):
    found = coverage_candidates(_slab(build, n), adsorbates, kinds=("top",), crowded="flag")
    assert sorted(c.multiplicity for c in found.candidates) == orbits
    left, total = n * n, 1
    for _, count in adsorbates:
        total *= math.comb(left, count)
        left -= count
    assert found.arrangements == found.n_arrangements == total
    assert found.coverage == pytest.approx(sum(c for _, c in adsorbates) / n**2)


@pytest.mark.parametrize("build, n, counts", [(fcc100, 2, (2,)), (fcc111, 2, (1, 1)),
                                              (fcc110, 2, (2, 1)), (fcc111, 2, (3,))])
def test_the_orbits_are_those_of_a_list_of_all_arrangements(build, n, counts):
    slab = _slab(build, n)
    operations = surface_operations(slab)
    sites = [s for s in slab_sites(slab, operations=operations)[1]
             if build is not fcc111 or s.kind != "bridge"]
    perms = SurfaceLattice.from_sites(slab.cell, sites,
                                      operations).supercell_permutations((1, 1))
    every = set()
    for taken in itertools.permutations(range(len(sites)), sum(counts)):
        kind, start = [], 0
        for c in counts:
            kind.append(tuple(sorted(taken[start:start + c])))
            start += c
        every.add(tuple(kind))
    sizes = []
    while every:
        one = next(iter(every))
        orbit = {tuple(tuple(sorted(p[list(k)].tolist())) for k in one) for p in perms}
        sizes.append(len(orbit))
        every -= orbit
    found = distinct_arrangements(perms, counts)
    assert sorted(m for _, m in found) == sorted(sizes)


def test_a_distance_between_sites_and_a_list_of_sites():
    # a ring of six under its rotations: opposite, or next but one
    ring = np.array([np.roll(np.arange(6), k) for k in range(6)])
    away = np.abs(np.arange(6)[:, None] - np.arange(6)[None])
    apart = np.minimum(away, 6 - away) >= 2
    assert sorted(m for _, m in distinct_arrangements(ring, [2], apart=apart)) == [3, 6]
    assert distinct_arrangements(ring, [3], apart=apart) == [((0, 2, 4), 2)]
    pairs = ring[[0, 2, 4]]                       # even sites are one orbit of three
    assert distinct_arrangements(pairs, [1, 1], allowed=[[0, 2, 4], [1, 3, 5]])[0][1] == 3
    for wrong in (dict(counts=[0]), dict(counts=[-1, 2]), dict(counts=[7]),
                  dict(counts=[3], limit=1)):
        with pytest.raises(ValueError):
            distinct_arrangements(ring, **wrong)


def test_crowded_arrangements_are_dropped_or_flagged_and_counted():
    """Two CO on neighboring atoms of Cu are 2.55 A apart, less than a contact
    of two C; across the square, 3.6 A, they are not."""
    slab = _slab(fcc100, 2)
    assert NEAREST < contact_distance("C", "C") < A
    kept = coverage_candidates(slab, [(CO, 2)], kinds=("top",))
    flagged = coverage_candidates(slab, [(CO, 2)], kinds=("top",), crowded="flag")
    assert [c.multiplicity for c in kept.candidates] == [2]
    assert kept.n_crowded == flagged.n_crowded == 4
    assert [(c.multiplicity, c.clear) for c in flagged.candidates] == [(2, True), (4, False)]
    assert kept.arrangements + kept.n_crowded == kept.n_arrangements == 6
    worst = flagged.candidates[1]
    assert worst.closest == pytest.approx(NEAREST / contact_distance("C", "C"))
    assert [v.id for v in worst.guards.by_severity()] == ["coverage.adsorbates_apart"]
    # the same by the distance between the sites
    apart = coverage_candidates(slab, [(CO, 2)], kinds=("top",), min_distance_A=3.0)
    assert (apart.n_apart, apart.n_crowded, apart.arrangements) == (2, 0, 2)
    # one CO in a cell so small that its image is a neighbor
    alone = coverage_candidates(_slab(fcc100, 1), [(CO, 1)], kinds=("top",))
    assert not alone.candidates and alone.n_crowded == 1
    none = coverage_candidates(_slab(fcc100, 1), [("O", 1)], min_distance_A=4.0)
    assert none.n_apart == 0 and not none.candidates


def test_the_structures_hold_each_adsorbate_on_its_site(tmp_path):
    slab = _slab(fcc111, 3)
    found = coverage_candidates(slab, [(CO, 1), ("O", 1)], min_distance_A=2.5)
    assert found.arrangements + found.n_crowded == found.n_apart < found.n_arrangements
    nearest = []
    for c in found.candidates:
        assert len(c.structure) == len(slab) + 3
        assert c.structure.get_chemical_symbols()[-3:] == ["C", "O", "O"]
        assert c.adsorbates == ("CO", "O")
        x = c.structure.positions[-3:]
        for atom, site in zip((0, 2), c.sites):
            assert np.allclose(x[atom, :2], site.position[:2])
        assert np.allclose(x[1] - x[0], [0, 0, 1.15])
        d = np.linalg.norm(minimum_image(x[2] - x[:2], slab.cell[:], slab.pbc), axis=1)
        limit = [contact_distance("O", s) for s in "CO"]
        assert (d / limit).min() >= c.closest - 1e-9 >= 1.0 - 1e-9
        nearest.append(round(c.closest, 6))
    assert nearest == sorted(nearest, reverse=True)
    paths = write_candidates(found, tmp_path)
    assert "0.222 per surface atom" in paths["table"].read_text(encoding="utf-8")
    assert len(list(paths["candidates"].iterdir())) == len(found.candidates)


def test_adsorbates_that_are_none_are_refused():
    slab = _slab(fcc100, 2)
    for wrong in ([], [(CO, 0)], [(CO, 1.5)], [("O", 5)]):
        with pytest.raises(ValueError):
            coverage_candidates(slab, wrong, kinds=("top",))
    for options in (dict(crowded="keep"), dict(min_distance_A=-1.0)):
        with pytest.raises(ValueError):
            coverage_candidates(slab, [("O", 1)], **options)


def test_arrangements_relax_and_equal_minima_are_merged(tmp_path):
    """Two O on Cu(100) 2x2 from any sites end in hollows: beside each other or
    across.  The merging agrees with laying the structures on each other."""
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.atoms import match_structures
    from srxnkit.surfaces import relax_candidates
    slab = fcc100("Cu", (2, 2, 2), a=A, vacuum=7.0)
    slab.set_constraint(FixAtoms(range(len(slab))))
    found = coverage_candidates(slab, [("O", 2)])
    records = relax_candidates(found, EMT(), tmp_path)
    assert len(records) == len(found.candidates) == 9
    assert all(r.is_minimum and r.pieces == ("O", "O") for r in records)
    minima = [r for r in records if r.same_as is None]
    apart = sorted(r.separations_A[0] for r in minima)
    assert apart == pytest.approx([NEAREST, A], abs=0.05)
    for r in records:
        assert [match_structures(m.structure, r.structure).matched for m in minima] == [
            m.index in (r.index, r.same_as) for m in minima]
    again = relax_candidates(found, None, tmp_path)
    assert [(r.energy_eV, r.same_as) for r in again] == [
        (r.energy_eV, r.same_as) for r in records]


def test_a_full_layer_has_a_file_name_that_fits(tmp_path):
    """Sixteen adsorbates: the sites alone are a name of 159 characters."""
    from ase.constraints import FixAtoms

    from srxnkit.surfaces import relax_candidates
    slab = fcc100("Cu", (4, 4, 1), a=A, vacuum=7.0)
    slab.set_constraint(FixAtoms(range(len(slab))))
    found = coverage_candidates(slab, [("O", 16)], kinds=("hollow",), crowded="flag")
    assert len(found.candidates[0].name) > 150
    held = found.candidates[0].structure.copy()
    held.info = dict(energy_eV=-1.0, converged=True, force_calls=1, escaped_saddles=0,
                     imaginary_meV="none")
    name = "00_" + "+".join(["O-hollow4"] * 16)[:80] + ".extxyz"
    held.write(tmp_path / name)
    (record,) = relax_candidates(found, None, tmp_path)
    assert record.pieces == ("O",) * 16
