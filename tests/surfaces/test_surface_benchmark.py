"""The site finders on surfaces whose distinct sites are known
(:mod:`surface_cases`), and on the same surfaces described otherwise."""

import numpy as np
import pytest
from ase.build import fcc111
from surface_cases import COVALENT, METALS, vacancy_111

from srxnkit.graphs.bonds import covalent_distance
from srxnkit.numerics import minimum_image
from srxnkit.surfaces import find_dangling_bonds
from srxnkit.surfaces.placement import binding_position, slab_sites


def _metal(slab):
    """``{kind: sites per orbit}`` of the upper face.  A cell keeps the
    symmetry only when it is as many times larger both ways: in a 2x1 cell the
    bridges of fcc(111) do differ."""
    found = {}
    for site in slab_sites(slab)[0]:
        found.setdefault(site.kind, []).append(site.multiplicity)
    return {k: tuple(sorted(v)) for k, v in found.items()}


def _covalent(slab):
    found = {}
    for bond in {b.orbit: b for b in find_dangling_bonds(slab)}.values():
        found.setdefault(bond.symbol, []).append(bond.multiplicity)
    return {k: tuple(sorted(v)) for k, v in found.items()}


def _shuffled(slab):
    return slab[np.random.default_rng(1).permutation(len(slab))]


def _turned(slab):
    out = slab.copy()
    out.rotate(23.0, "z", rotate_cell=True)
    return out


def _shifted(slab):
    out = slab.copy()
    out.positions += 0.37 * out.cell[0] + 0.11 * out.cell[1]
    out.wrap()
    return out


def _rounded(slab):
    out = slab.copy()
    out.positions = np.round(out.positions, 4)
    return out


SAME_SURFACE = {"as built": (lambda s: s, 1), "2x2 cell": (lambda s: s.repeat((2, 2, 1)), 4),
                "atoms renumbered": (_shuffled, 1), "turned": (_turned, 1),
                "moved in its cell": (_shifted, 1), "read from a file": (_rounded, 1)}


def _times(counts, n):
    return {k: tuple(n * m for m in v) for k, v in counts.items()}


@pytest.mark.parametrize("case", METALS, ids=lambda c: c.name)
def test_the_distinct_sites_of_a_metal_surface(case):
    assert sum(case.tops) - sum(case.bridges) + sum(case.hollows) == 0
    expected = {"top": case.tops, "bridge": case.bridges, "hollow": case.hollows}
    slab = case.build()
    for name, (change, n) in SAME_SURFACE.items():
        assert _metal(change(slab)) == _times(expected, n), name


@pytest.mark.parametrize("case", COVALENT, ids=lambda c: c.name)
def test_the_distinct_dangling_bonds_of_a_covalent_surface(case):
    slab = case.build()
    for name, (change, n) in SAME_SURFACE.items():
        assert _covalent(change(slab)) == _times(case.bonds, n), name
    if case.tilt_deg is not None:
        tilts = [np.degrees(np.arccos(min(1.0, b.direction[2])))
                 for b in find_dangling_bonds(slab)]
        assert tilts == pytest.approx([case.tilt_deg] * len(tilts), abs=0.1)


def test_a_vacancy_splits_the_tops():
    """In p(3x3) six atoms surround the vacancy; the other two lie on its
    mirrors, one over an hcp and one over an fcc direction."""
    assert _metal(vacancy_111())["top"] == (1, 1, 6)
    assert _metal(fcc111("Pt", (3, 3, 4), a=3.92, vacuum=8.0))["top"] == (9,)


def test_the_hollows_of_a_step_are_named_by_what_is_beneath():
    slab = next(c for c in METALS if c.name == "fcc(211)").build()
    names = [s.label.split("-r")[0] for s in slab_sites(slab, ("hollow",))[0]]
    assert sorted(names) == ["hollow3-L1", "hollow3-L1", "hollow3-L2", "hollow3-L2",
                             "hollow4-L1"]


@pytest.mark.parametrize("case", METALS, ids=lambda c: c.name)
def test_an_atom_put_on_a_site_is_never_closer_than_a_bond(case):
    slab = case.build().repeat((3, 3, 1))
    for site in slab_sites(slab)[0]:
        for element in ("H", "O"):
            p = binding_position(slab, site, element, height_A="bonded")
            r = np.linalg.norm(minimum_image(slab.positions - p, slab.cell[:], slab.pbc),
                               axis=1)
            spare = min(v - covalent_distance(s, element)
                        for v, s in zip(r, slab.get_chemical_symbols()))
            assert spare > -1e-6, (site.label, element)
