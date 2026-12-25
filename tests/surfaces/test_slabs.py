"""Slabs whose terminations are known by counting planes in the crystal."""

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
from ase.build import bulk
from ase.spacegroup import crystal

from srxnkit.numerics import rotation_about
from srxnkit.surfaces import find_dangling_bonds, generate_slabs, slab_sites
from srxnkit.surfaces.slabs import _plane_basis
from srxnkit.validation.verdicts import Severity

SIZE = dict(min_thickness_A=8.0, vacuum_A=12.0)
GAAS, MGO, TIO2 = {"Ga": 3, "As": -3}, {"Mg": 2, "O": -2}, {"Ti": 4, "O": -2}


def _rutile():
    return crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136,
                   cellpar=[4.594, 4.594, 2.959, 90, 90, 90])


def _corundum():
    return crystal(["Al", "O"], [(0, 0, 0.3522), (0.3064, 0, 0.25)], spacegroup=167,
                   cellpar=[4.759, 4.759, 12.991, 90, 90, 120])


CRYSTALS = {
    "Cu": lambda: bulk("Cu", "fcc", a=3.6, cubic=True),
    "Fe": lambda: bulk("Fe", "bcc", a=2.87, cubic=True),
    "Ru": lambda: bulk("Ru", "hcp", a=2.71, c=4.28),
    "Si": lambda: bulk("Si", "diamond", a=5.43, cubic=True),
    "GaAs": lambda: bulk("GaAs", "zincblende", a=5.65, cubic=True),
    "MgO": lambda: bulk("MgO", "rocksalt", a=4.21, cubic=True),
    "TiO2": _rutile,
    "Al2O3": _corundum,
}
S3 = math.sqrt(3)
#: crystal, plane, charges, area of the surface cell, and per termination the
#: outermost plane, Tasker's type and whether the two faces are alike
KNOWN = [
    ("Cu", (1, 1, 1), None, 3.6**2 * S3 / 4, [("Cu", None, True)]),
    ("Cu", (1, 0, 0), None, 3.6**2 / 2, [("Cu", None, True)]),
    ("Cu", (1, 1, 0), None, 3.6**2 / math.sqrt(2), [("Cu", None, True)]),
    # (h k l) of fcc: a^2/4 |hkl| when all are odd, twice that otherwise
    ("Cu", (2, 1, 1), None, 3.6**2 * math.sqrt(6) / 2, [("Cu", None, True)]),
    ("Cu", (5, 3, 1), None, 3.6**2 * math.sqrt(35) / 4, [("Cu", None, True)]),
    ("Fe", (1, 1, 0), None, 2.87**2 / math.sqrt(2), [("Fe", None, True)]),
    ("Ru", (0, 0, 1), None, 2.71**2 * S3 / 2, [("Ru", None, True)]),
    # one bond cut per atom, or three
    ("Si", (1, 1, 1), None, 5.43**2 * S3 / 4, [("Si", None, True)] * 2),
    ("Si", (1, 0, 0), None, 5.43**2 / 2, [("Si", None, True)]),
    ("GaAs", (1, 1, 0), GAAS, 5.65**2 / math.sqrt(2), [("AsGa", 1, True)]),
    ("GaAs", (1, 1, 1), GAAS, 5.65**2 * S3 / 4, [("As", 3, False), ("Ga", 3, False)]),
    ("GaAs", (1, 0, 0), GAAS, 5.65**2 / 2, [("As", 3, False), ("Ga", 3, False)]),
    ("MgO", (1, 0, 0), MGO, 4.21**2 / 2, [("MgO", 1, True)]),
    ("MgO", (1, 1, 1), MGO, 4.21**2 * S3 / 4, [("Mg", 3, False), ("O", 3, False)]),
    # planes O, Ti2O2, O: cut between two O, or above or below the Ti2O2
    ("TiO2", (1, 1, 0), TIO2, 4.594 * math.sqrt(2) * 2.959,
     [("O", 2, True), ("O", 3, False), ("OTi", 3, False)]),
    # planes Al, O3, Al: cut between two Al, or above or below the O3
    ("Al2O3", (0, 0, 1), {"Al": 3, "O": -2}, 4.759**2 * S3 / 2,
     [("Al", 2, True), ("Al", 3, False), ("O", 3, False)]),
]


def _seen(slabs):
    return sorted(("".join(s.top), s.tasker_type, s.symmetric) for s in slabs)


@pytest.mark.parametrize("name, plane, charges, area, ends", KNOWN,
                         ids=[f"{k[0]}{k[1]}" for k in KNOWN])
def test_the_terminations_of_a_crystal(name, plane, charges, area, ends):
    crystal_ = CRYSTALS[name]()
    slabs = generate_slabs(crystal_, plane, oxidation_states=charges, **SIZE)
    assert _seen(slabs) == sorted(ends)
    density = len(crystal_) / crystal_.get_volume()
    for s in slabs:
        atoms = s.atoms
        z = atoms.positions[:, 2]
        assert s.area_A2 == pytest.approx(area, rel=1e-4)
        assert np.linalg.det(atoms.cell[:]) == pytest.approx(area * atoms.cell[2, 2], rel=1e-4)
        assert s.stoichiometric and s.thickness_A >= SIZE["min_thickness_A"]
        assert atoms.cell[2, 2] - np.ptp(z) == pytest.approx(SIZE["vacuum_A"])
        assert z.min() == pytest.approx(atoms.cell[2, 2] - z.max())
        # whole repeats: the density of the crystal, spacing at the cut included
        assert len(atoms) / area / (s.thickness_A + s.spacing_A) == pytest.approx(
            density, rel=1e-3)
        found = {v.id: v.severity for v in s.guards.verdicts}
        assert found["slab.stoichiometry"] == Severity.PASS
        assert (found["slab.equal_faces"] == Severity.PASS) == s.symmetric
        assert (found["slab.polarity"] == Severity.WARN) == (s.tasker_type == 3)
        assert "slab.miller_cell" not in found
        if charges:
            assert s.charge_e == pytest.approx(0.0, abs=1e-9)
            assert (abs(s.dipole_eA) > 1.0) == s.polar


def test_the_atoms_of_a_slab_are_bonded_as_in_the_crystal():
    """Every distance in the middle of the slab is one of the crystal's."""
    slab = generate_slabs(_rutile(), (1, 1, 0), min_thickness_A=12.0, vacuum_A=12.0)[0].atoms
    slab = slab.repeat((3, 2, 1))
    d = slab.get_all_distances(mic=True)
    middle = np.abs(slab.positions[:, 2] - slab.cell[2, 2] / 2) < 2.0
    ti = np.array(slab.get_chemical_symbols()) == "Ti"
    near = np.sort(d[np.ix_(middle & ti, ~ti)], axis=1)[:, :6]
    u, a, c = 0.305, 4.594, 2.959
    long, short = math.sqrt(2) * u * a, math.hypot(math.sqrt(2) * (0.5 - u) * a, c / 2)
    assert np.allclose(near, sorted([long] * 2 + [short] * 4), atol=1e-6)


@pytest.mark.parametrize("name, plane, charges, planes", [
    ("MgO", (1, 1, 1), MGO, {"Mg": 2.0, "O": -2.0}),
    ("GaAs", (1, 0, 0), GAAS, {"Ga": 3.0, "As": -3.0}),
])
def test_equal_faces_cost_the_composition(name, plane, charges, planes):
    """One more plane than whole repeats: its charge is what is left over."""
    slabs = generate_slabs(CRYSTALS[name](), plane, oxidation_states=charges,
                           equal_faces=True, **SIZE)
    assert len(slabs) == 2
    for s in slabs:
        assert s.symmetric and not s.stoichiometric and s.top == s.bottom
        assert s.charge_e == planes["".join(s.top)] and s.polar
        assert s.dipole_eA == pytest.approx(0.0, abs=1e-9)
        assert s.guards.trusted and not all(v.ok for v in s.guards.verdicts)


def test_no_number_of_planes_makes_the_faces_of_gallium_arsenide_111_alike():
    slabs = generate_slabs(CRYSTALS["GaAs"](), (1, 1, 1), equal_faces=True, **SIZE)
    assert not any(s.symmetric for s in slabs) and all(s.stoichiometric for s in slabs)


@pytest.mark.parametrize("name, plane", [("Cu", (2, 1, 1)), ("GaAs", (1, 1, 1)),
                                         ("TiO2", (1, 1, 0)), ("Ru", (1, 0, 1))])
def test_another_description_of_the_crystal_gives_the_same_slabs(name, plane):
    """A supercell on other vectors, turned, renumbered, its origin moved; the
    plane is the same, its indices those of the new vectors."""
    first = CRYSTALS[name]()
    want = generate_slabs(first, plane, **SIZE)
    rng = np.random.default_rng(len(name))
    for determinant in (1, 2, 1):
        while True:
            m = rng.integers(-2, 3, (3, 3))
            if round(np.linalg.det(m)) == determinant:
                break
        from ase.build import make_supercell
        other = make_supercell(first, m)
        other = other[rng.permutation(len(other))]
        other.positions += rng.uniform(0, 3, 3)
        other.wrap()
        turn = rotation_about(rng.normal(size=3), rng.uniform(0, 6))
        other.set_cell(other.cell[:] @ turn.T, scale_atoms=True)
        got = generate_slabs(other, m @ plane, **SIZE)
        assert _seen(got) == _seen(want)

        def numbers(slabs):
            return sorted((round(s.area_A2, 5), round(s.thickness_A, 5),
                           round(s.spacing_A, 5), len(s.atoms)) for s in slabs)
        assert numbers(got) == numbers(want)


def test_the_cut_follows_from_integers():
    for h in itertools.product(range(-4, 5), repeat=3):
        if math.gcd(*h) == 1:
            basis = _plane_basis(h)
            assert (basis @ h).tolist() == [0, 0, 1]
            assert abs(round(np.linalg.det(basis))) == 1


def test_a_generated_slab_goes_on_to_the_site_finder():
    slab = generate_slabs(CRYSTALS["Cu"](), (1, 1, 1), **SIZE)[0].atoms
    kinds = sorted((s.kind, s.multiplicity) for s in slab_sites(slab)[0])
    assert kinds == [("bridge", 3), ("hollow", 1), ("hollow", 1), ("top", 1)]
    # Si(111): one bond cut per atom at the wide spacing, three at the narrow one
    si = generate_slabs(CRYSTALS["Si"](), (1, 1, 1), **SIZE)
    assert si[0].spacing_A > si[1].spacing_A
    assert [len(find_dangling_bonds(s.atoms)) for s in si] == [1, 3]


def test_frozen_layers_are_the_lowest():
    copper = CRYSTALS["Cu"]()
    a = generate_slabs(copper, (1, 0, 0), fixed_layers=2, **SIZE)[0].atoms
    b = generate_slabs(copper, (1, 0, 0), fixed_thickness_A=1.9, **SIZE)[0].atoms
    for atoms in (a, b):
        held = atoms.constraints[0].index
        assert len(held) == 2 and set(held) == set(np.argsort(atoms.positions[:, 2])[:2])


def test_primitive_vectors_are_pointed_out():
    """(1 1 1) of the primitive fcc cell is a (1 1 1) plane all the same,
    (1 0 0) is one too: neither is what the cube calls them."""
    slab = generate_slabs(bulk("Cu", "fcc", a=3.6), (1, 0, 0), **SIZE)[0]
    assert slab.area_A2 == pytest.approx(3.6**2 * S3 / 4)
    assert [v.id for v in slab.guards.by_severity()] == ["slab.miller_cell"]


def test_what_is_no_plane_of_a_crystal_is_refused():
    copper, oxide = CRYSTALS["Cu"](), CRYSTALS["MgO"]()
    flat = copper.copy()
    flat.pbc = (True, True, False)
    for wrong in (dict(miller=(0, 0, 0)), dict(miller=(1, 1)), dict(miller=(0.5, 1, 1)),
                  dict(min_thickness_A=-1.0), dict(vacuum_A=0.0), dict(tol_A=-0.1),
                  dict(max_terminations=0), dict(fixed_layers=1, fixed_thickness_A=1.0),
                  dict(fixed_layers=-1), dict(bulk=flat), dict(bulk=oxide, oxidation_states={}),
                  dict(bulk=oxide, oxidation_states={"Mg": 2, "O": -1})):
        with pytest.raises(ValueError):
            generate_slabs(**{"bulk": copper, "miller": (1, 1, 1), **SIZE, **wrong})
    assert len(generate_slabs(oxide, (1, 1, 1), max_terminations=1, **SIZE)) == 1
    assert generate_slabs(oxide, (1, 1, 1), **SIZE)[0].record()["guards"]["trusted"]
