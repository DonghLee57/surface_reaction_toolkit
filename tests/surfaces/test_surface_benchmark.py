"""The site finders on surfaces whose distinct sites are known
(:mod:`surface_cases`), and on the same surfaces described otherwise."""

import numpy as np
import pytest
from ase.build import fcc111
from surface_cases import COVALENT, GROUPS, METALS, vacancy_111

from srxnkit.graphs.bonds import bond_pairs, bonded_neighbors, covalent_distance
from srxnkit.numerics import minimum_image, reduced_lattice
from srxnkit.surfaces import find_dangling_bonds, find_groups
from srxnkit.surfaces.placement import binding_position, slab_sites


def _metal(slab):
    """``{kind: sites per orbit}`` of the upper face.  A cell keeps the
    symmetry only when it is as many times larger both ways: in a 2x1 cell the
    bridges of fcc(111) do differ."""
    found = {}
    for site in slab_sites(slab)[0]:
        found.setdefault(site.kind, []).append(site.multiplicity)
    return {k: tuple(sorted(v)) for k, v in found.items()}


def _covalent(slab, valences=None):
    found = {}
    for bond in {b.orbit: b for b in find_dangling_bonds(slab, valences=valences)}.values():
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


def _on_long_vectors(slab):
    """The same lattice from a1 - 2 a2 and 3 a1 - 5 a2, the atoms wrapped."""
    out = slab.copy()
    out.set_cell(np.array([[1, -2, 0], [3, -5, 0], [0, 0, 1]]) @ slab.cell[:])
    out.wrap()
    return out


def _rounded(slab):
    out = slab.copy()
    out.positions = np.round(out.positions, 4)
    return out


LATTICE = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
SAME_SURFACE = {"as built": (lambda s: s, 1), "2x2 cell": (lambda s: s.repeat((2, 2, 1)), 4),
                "atoms renumbered": (_shuffled, 1), "turned": (_turned, 1),
                "moved in its cell": (_shifted, 1),
                "on other cell vectors": (_on_long_vectors, 1), "read from a file": (_rounded, 1)}


def _times(counts, n):
    return {k: tuple(n * m for m in v) for k, v in counts.items()}


@pytest.mark.parametrize("case", METALS, ids=lambda c: c.name)
def test_the_distinct_sites_of_a_metal_surface(case):
    assert sum(case.tops) - sum(case.bridges) - case.merged + sum(case.hollows) == 0
    expected = {"top": case.tops, "bridge": case.bridges, "hollow": case.hollows}
    slab = case.build()
    for name, (change, n) in SAME_SURFACE.items():
        assert _metal(change(slab)) == _times(expected, n), name


@pytest.mark.parametrize("case", COVALENT, ids=lambda c: c.name)
def test_the_distinct_dangling_bonds_of_a_covalent_surface(case):
    slab = case.build()
    for name, (change, n) in SAME_SURFACE.items():
        assert _covalent(change(slab), case.valences) == _times(case.bonds, n), name
    if case.tilt_deg is not None:
        tilts = [np.degrees(np.arccos(min(1.0, b.direction[2])))
                 for b in find_dangling_bonds(slab, valences=case.valences)]
        assert tilts == pytest.approx([case.tilt_deg] * len(tilts), abs=0.1)


@pytest.mark.parametrize("case", GROUPS, ids=lambda c: c.name)
def test_the_distinct_hydroxyls_of_an_oxide(case):
    """Told apart by symmetry; that they are the terminal and the bridging one
    is read from the metal atoms their O holds."""
    slab = case.build()
    for name, (change, n) in SAME_SURFACE.items():
        there = change(slab)
        found = {}
        near = bonded_neighbors(range(len(there)), bond_pairs(
            there.positions, there.get_chemical_symbols(), there.cell[:], there.pbc))
        for group in {g.orbit: g for g in find_groups(there, "O-H")}.values():
            # through images as well: a bridge in a 1x1 cell holds one Ti twice
            along = reduced_lattice(there.cell[:], there.pbc)[:2]
            d = there.positions - there.positions[group.parent]
            metals = sum(np.sum(np.linalg.norm(d[k] + shift, axis=-1) < 2.4)
                         for k in near[group.parent] if there[k].symbol != "H"
                         for shift in [along.T @ np.array(m) for m in LATTICE])
            found.setdefault(int(metals), []).append(group.multiplicity)
        assert {k: tuple(sorted(v)) for k, v in found.items()} == _times(case.orbits, n), name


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
    cell = slab_sites(case.build())[1]         # a larger cell has the same sites
    for site in cell:
        for element in ("H", "O"):
            p = binding_position(slab, site, element, height_A="bonded")
            r = np.linalg.norm(minimum_image(slab.positions - p, slab.cell[:], slab.pbc),
                               axis=1)
            spare = min(v - covalent_distance(s, element)
                        for v, s in zip(r, slab.get_chemical_symbols()))
            assert spare > -1e-6, (site.label, element)
