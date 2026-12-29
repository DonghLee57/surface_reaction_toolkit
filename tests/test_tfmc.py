"""The force-biased walk: its two distributions, what it leaves in place, and the changes of
bonds it is there to find."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from every_case import every

from srxnkit.atoms import (
    ForceBiasSettings,
    collect_rearrangements,
    force_bias_walk,
    minimum_energy_path,
)
from srxnkit.atoms.tfmc import force_bias_displacements
from srxnkit.numerics.units import kT

N = 40000


def drawn(force, **options):
    """``xi`` of ``3 N`` coordinates under one force."""
    settings = ForceBiasSettings(temperature_K=600.0, max_displacement_A=0.1, **options)
    x = force_bias_displacements(np.full((N, 3), force), np.ones(N), settings,
                                 np.random.default_rng(3)).ravel()
    return x / 0.1


@every("distribution, square", [("exponential", 1 / 3), ("tent", 1 / 6)])
def test_without_a_force_both_ways_are_alike(distribution, square):
    """Uniform, whose mean square is 1/3, and the tent ``1 - |xi|``, of 1/6."""
    xi = drawn(0.0, distribution=distribution)
    assert abs(xi).max() <= 1.0 and abs(xi.mean()) < 0.01
    assert np.mean(xi**2) == pytest.approx(square, rel=0.02)
    share = np.histogram(xi, bins=10, range=(-1, 1))[0] / len(xi)
    middle = np.linspace(-0.9, 0.9, 10)
    expected = np.full(10, 0.1) if distribution == "exponential" else 0.2 * (1 - abs(middle))
    assert np.allclose(share, expected, atol=0.006)


@every("distribution, gamma", [(d, g) for d in ("exponential", "tent")
                               for g in (0.3, 2.0, -2.0, 30.0)])
def test_the_displacements_follow_the_formula(distribution, gamma):
    xi = drawn(gamma * kT(600.0) / (0.5 * 0.1), distribution=distribution)
    at = np.linspace(-1, 1, 20001)
    if distribution == "exponential":
        p = np.exp(gamma * at - abs(gamma))
    else:
        p = np.where(at < 0, np.exp(gamma * (1 + 2 * at)) - np.exp(-gamma),
                     np.exp(gamma) - np.exp(gamma * (2 * at - 1))) / (2 * np.sinh(gamma))
    mean = (p * at).sum() / p.sum()
    assert xi.mean() == pytest.approx(mean, abs=0.01)
    assert xi.std() == pytest.approx(np.sqrt((p * at**2).sum() / p.sum() - mean**2), abs=0.01)


def test_heavy_atoms_move_less_and_no_force_is_too_large():
    settings = ForceBiasSettings(max_displacement_A=0.2)
    forces = np.random.default_rng(0).normal(size=(3000, 3)) * 1e6
    x = force_bias_displacements(forces, np.tile([1.0, 16.0, 100.0], 1000), settings,
                                 np.random.default_rng(1))
    reach = abs(x).reshape(1000, 3, 3).max(axis=(0, 2))
    assert np.allclose(reach, [0.2, 0.05, 0.02], rtol=1e-3) and (reach <= [0.2, 0.05, 0.02]).all()
    assert (np.sign(x) == np.sign(forces)).all()
    with pytest.raises(ValueError):
        ForceBiasSettings(distribution="other")
    with pytest.raises(ValueError):
        force_bias_displacements(np.full((2, 3), np.nan), np.ones(2), settings,
                                 np.random.default_rng(0))


def slab_with_atom():
    slab = fcc100("Cu", (3, 3, 2), a=3.6, vacuum=7.0)
    slab.info = {}
    slab.set_constraint(FixAtoms(range(9)))
    top = slab.positions[:, 2].max()
    return slab + Atoms("N", [(1.27, 1.27, top + 0.9)])


def test_atoms_that_are_held_stay_and_a_seed_gives_the_same_walk():
    atoms = slab_with_atom()
    walks = [[f.get_positions() for f in force_bias_walk(atoms, EMT(), 20, seed=s)]
             for s in (1, 1, 2)]
    for walk in walks:
        assert all((x[:9] == atoms.positions[:9]).all() for x in walk)
        assert abs(walk[-1][9:] - atoms.positions[9:]).min() > 0
    assert (walks[0][-1] == walks[1][-1]).all() and (walks[0][-1] != walks[2][-1]).any()
    assert np.allclose(walks[0][0], atoms.positions)          # the start is computed too


def test_a_hop_is_found_and_joined_by_one_saddle():
    """A walk hot enough takes N on Cu(100) to another hollow; the pair it leaves is what the
    search for a path takes."""
    settings = ForceBiasSettings(temperature_K=1500.0, max_displacement_A=0.3)
    found = collect_rearrangements(
        force_bias_walk(slab_with_atom(), EMT(), 200, settings, seed=0), EMT(), check_every=20)
    assert found["walk_calls"] == 200 and found["relaxation_calls"] > 0
    assert len(found["minima"]) == 11 and 0 < found["mean_step_A"] < 0.3 * np.sqrt(3)
    first = found["candidates"][0]
    assert first["converged"] and first["broken"] and first["formed"]
    assert first["same_graph"] and abs(first["energy_change_eV"]) < 0.01
    path = minimum_energy_path(first["initial"], first["final"], EMT())
    assert path["verification"]["order"] == 1 and path["initial_barrier_eV"] > 0.01


def test_a_walk_that_changes_no_bond_leaves_no_candidate():
    settings = ForceBiasSettings(temperature_K=100.0, max_displacement_A=0.05)
    found = collect_rearrangements(force_bias_walk(slab_with_atom(), EMT(), 30, settings), EMT(),
                                   check_every=15)
    assert not found["candidates"] and [m["step"] for m in found["minima"]] == [0, 15, 29]
    with pytest.raises(ValueError):
        collect_rearrangements([], EMT())
