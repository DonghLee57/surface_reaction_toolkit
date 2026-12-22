"""The rotational symmetry number from the coordinates: textbook point groups,
relaxed and perturbed geometries, and a methyl turned off its mirror."""

import math

import numpy as np
import pytest

from srxnkit.symmetry.molecules import analyze_molecule

ase = pytest.importorskip("ase")
from ase import Atoms
from ase.build import molecule


def _sigma(atoms):
    return analyze_molecule(atoms.get_chemical_symbols(), atoms.get_positions(),
                            atoms.get_masses())


def _sf6():
    d = 1.56
    pos = [(0, 0, 0)] + [tuple(s * d * np.eye(3)[i]) for i in range(3) for s in (1, -1)]
    return Atoms("SF6", positions=pos)


@pytest.mark.parametrize("name,geometry,sigma", [
    ("H2", "linear", 2), ("CO", "linear", 1), ("CO2", "linear", 2),
    ("H2O", "nonlinear", 2), ("NH3", "nonlinear", 3), ("CH4", "nonlinear", 12),
    ("C6H6", "nonlinear", 12), ("C2H4", "nonlinear", 4), ("BF3", "nonlinear", 6),
    ("CH3Cl", "nonlinear", 3),
])
def test_the_symmetry_number_is_the_order_of_the_rotation_group(name, geometry, sigma):
    r = _sigma(molecule(name))
    assert (r["geometry"], r["symmetry_number"]) == (geometry, sigma)


def test_an_octahedron_and_an_atom():
    assert _sigma(_sf6())["symmetry_number"] == 24
    assert _sigma(Atoms("Ar"))["geometry"] == "monatomic"


#: dimethyl carbonate, cis-cis (C2v), relaxed with MMFF94 and rounded to 1e-4 A
DIMETHYL_CARBONATE = [
    ("C", (2.3298, 0.0722, 0.0970)),
    ("O", (1.1338, -0.5852, 0.5096)),
    ("C", (0.0001, -0.0019, 0.0467)),
    ("O", (-0.0565, 0.9931, -0.6601)),
    ("O", (-1.0599, -0.7140, 0.5040)),
    ("C", (-2.3225, -0.2009, 0.0852)),
    ("H", (2.3547, 1.0989, 0.4755)),
    ("H", (3.1793, -0.4718, 0.5194)),
    ("H", (2.4195, 0.0588, -0.9939)),
    ("H", (-3.1046, -0.8406, 0.5035)),
    ("H", (-2.4044, -0.2243, -1.0061)),
    ("H", (-2.4692, 0.8158, 0.4633)),
]


def _dimethyl_carbonate():
    return Atoms([s for s, _ in DIMETHYL_CARBONATE],
                 positions=[p for _, p in DIMETHYL_CARBONATE])


def test_a_relaxed_molecule_off_the_ideal_coordinates_keeps_its_symmetry_number():
    """The C2 axis of dimethyl carbonate passes through the carbonyl C and O,
    which are not exactly on one line in a force-field minimum: two copies
    of one rotation, a fraction of a degree apart, are one element."""
    assert _sigma(_dimethyl_carbonate())["symmetry_number"] == 2


@pytest.mark.parametrize("name,sigma", [
    ("H2O", 2), ("NH3", 3), ("CH4", 12), ("C2H4", 4), ("C6H6", 12), ("CH3OH", 1),
    ("dimethyl carbonate", 2),
])
def test_a_perturbation_below_the_tolerance_leaves_the_symmetry_number(name, sigma):
    """Atoms moved by 0.002 A (rms per axis), well inside the 0.02 A tolerance,
    as in any relaxed structure.  Closing the group on rotation matrices
    returned orders in the hundreds and thousands here."""
    m = _dimethyl_carbonate() if name == "dimethyl carbonate" else molecule(name)
    rng = np.random.default_rng(3)
    for _ in range(5):
        noisy = m.copy()
        noisy.positions += rng.normal(0.0, 0.002, noisy.positions.shape)
        assert _sigma(noisy)["symmetry_number"] == sigma


def test_a_methyl_turned_off_the_mirror_lowers_the_symmetry_number():
    """One methyl group of dimethyl carbonate turned by 10 degrees about its
    O-C bond: the C2 is gone, and nothing is generated in its place."""
    m = _dimethyl_carbonate()
    axis = m.positions[0] - m.positions[1]
    axis /= np.linalg.norm(axis)
    theta = math.radians(10.0)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = np.eye(3) + math.sin(theta) * k + (1 - math.cos(theta)) * k @ k
    for h in (6, 7, 8):
        m.positions[h] = m.positions[0] + turn @ (m.positions[h] - m.positions[0])
    assert _sigma(m)["symmetry_number"] == 1


@pytest.mark.parametrize("name,sigma", [
    ("H2O", 2), ("SO2", 2), ("H2CO", 2), ("CH3COCH3", 2), ("C2Cl4", 4), ("C2F4", 4),
])
def test_an_asymmetric_top_near_the_tolerance_keeps_its_c2_axes(name, sigma):
    """Every atom moved 0.006 A in a random direction, so the ideal rotations
    still take each atom within 0.012 A of its image, inside the 0.02 A
    tolerance with room for the fitted rotation, which minimizes the rms
    rather than the largest displacement.  The principal axes then tilt off the C2 axes, and a rotation
    about a principal axis moves the far atoms past the tolerance; the
    permutation it suggests is kept because the best-fitting rotation
    realizes it.  Testing the axis itself lost H2O's C2 here, and C2Cl4 came
    out with an order of 3, which no rotation group has."""
    m = molecule(name)
    rng = np.random.default_rng(1)
    for _ in range(5):
        step = rng.normal(size=m.positions.shape)
        noisy = m.copy()
        noisy.positions += 0.006 * step / np.linalg.norm(step, axis=1)[:, None]
        got = analyze_molecule(noisy.get_chemical_symbols(), noisy.get_positions(),
                               noisy.get_masses())
        assert got["symmetry_number"] == sigma


def test_a_large_asymmetric_precursor_takes_milliseconds():
    """Forty atoms and no symmetry: every pair of like atoms was a candidate
    axis, about 1.0 s for a 47-atom amido-imido complex.  Three moments far
    apart allow only C2 about the principal axes."""
    import time
    rng = np.random.default_rng(0)
    pos = rng.uniform(-4.0, 4.0, (40, 3))
    symbols = ["C"] * 12 + ["H"] * 28
    m = Atoms(symbols, positions=pos)
    t0 = time.perf_counter()
    got = analyze_molecule(m.get_chemical_symbols(), m.get_positions(), m.get_masses())
    assert got["symmetry_number"] == 1
    assert time.perf_counter() - t0 < 0.1


def test_a_distorted_molecule_is_not_promoted_to_the_ideal_symmetry():
    m = molecule("CH4")
    m.positions[1] += (0.08, 0.0, 0.0)            # well beyond the tolerance
    assert _sigma(m)["symmetry_number"] < 12
