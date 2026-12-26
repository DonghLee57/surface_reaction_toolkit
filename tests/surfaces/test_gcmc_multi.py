"""Several species on one surface, some on two sites at once, against exact sums."""

import logging
import math
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.build import fcc111
from silylated import hydroxyls, silyl_with, trimethylsilyl

from srxnkit.graphs import AtomRole, attach_roles, read_roles
from srxnkit.graphs.bonds import covalent_distance, molecule_bonds
from srxnkit.graphs.contacts import contact_distance
from srxnkit.graphs.roles import StructureRoles, validate_roles
from srxnkit.numerics import minimum_image
from srxnkit.numerics.units import kT
from srxnkit.surfaces import (
    GCMCSettings,
    GCMCSpecies,
    ReactiveGroup,
    find_groups,
    find_ligands,
    run_off_lattice_gcmc,
    slab_sites,
)

T = 500.0
FREE = GCMCSettings(T, 0.0, 9000, orientation_tries=1, contact_scale=0.0, seed=2)
METHYLENE = Atoms("AlC", [[0, 0, 0], [0, 0, 1.96]])


@pytest.fixture(autouse=True)
def quiet(caplog):
    caplog.set_level(logging.ERROR, logger="srxnkit")


def test_two_species_share_independent_sites():
    """Each its own chemical potential, one from the settings; the exact isotherm."""
    drive = {"A": 1.0, "B": -0.3}
    species = [GCMCSpecies("A", Atoms("Cl"), reaction_energy_eV=-0.7,
                           delta_mu_eV=-0.7 + drive["A"] * kT(T)),
               GCMCSpecies("B", Atoms("F"), reaction_energy_eV=-0.4)]
    result = run_off_lattice_gcmc(hydroxyls(6), species,
                                  replace(FREE, delta_mu_eV=-0.4 + drive["B"] * kT(T)))
    k = {name: math.exp(x) for name, x in drive.items()}
    mean = result.mean_counts(0.1)
    for name, one in k.items():
        assert abs(mean[name] / 36 - one / (1 + sum(k.values()))) <= 0.03
    last = result.history[-1]
    assert last["counts"] == {n: c.n_adsorbed for n, c in result.by_species.items()}
    assert sum(last["counts"].values()) == last["n_adsorbed"] == len(result.occupied_sites)
    assert last["energy_eV"] == pytest.approx(
        -0.7 * last["counts"]["A"] - 0.4 * last["counts"]["B"])
    assert result.coverage_nm2 == pytest.approx(
        sum(c.coverage_nm2 for c in result.by_species.values()))
    names = read_roles(result.atoms).groups_of("inhibitor")
    assert sum(n.startswith("A-") for n in names) == last["counts"]["A"]


def _pairs_on_a_torus(n):
    """The neighbor pairs of an n x n lattice, each across every boundary."""
    at = {(i, j): n * i + j for i in range(n) for j in range(n)}
    return [(at[i, j], at[(i + a) % n, (j + b) % n]) for i, j in at for a, b in ((1, 0), (0, 1))]


def _every_state(n_sites, pairs, single, double):
    """Mean numbers of molecules on one site and on two, over all ways to put them."""
    z = ones = twos = 0.0
    for k in range(n_sites // 2 + 1):
        for some in combinations(pairs, k):
            left = n_sites - 2 * k
            if len({s for p in some for s in p}) < 2 * k:
                continue
            here = double**k * (1 + single) ** left
            z += here
            twos += k * here
            ones += here * left * single / (1 + single)
    return ones / z, twos / z


@pytest.mark.parametrize("bridge", ["one atom", "two atoms"])
def test_one_and_two_sites_against_every_state_of_a_small_lattice(bridge):
    """Two by two, periodic: each pair of neighbors is one across two boundaries."""
    d, single, double = 3.0, math.exp(0.4), math.exp(0.9)
    if bridge == "one atom":
        both = GCMCSpecies("both", METHYLENE, denticity=2, pair_distance_A=d,
                           reaction_energy_eV=-0.9 * kT(T))
    else:
        both = GCMCSpecies("both", Atoms("CHC", [[0, 0, 0], [d / 2, 0, 0.8], [d, 0, 0]]),
                           binding=(0, 2), denticity=2, reaction_energy_eV=-0.9 * kT(T))
    one = GCMCSpecies("one", Atoms("Cl"), reaction_energy_eV=-0.4 * kT(T))
    result = run_off_lattice_gcmc(hydroxyls(2, d), [one, both], replace(FREE, n_steps=12000))
    pairs = _pairs_on_a_torus(2)
    assert len(pairs) == 8
    ones, twos = _every_state(4, pairs, single, double)
    mean = result.mean_counts(0.05)
    assert abs(mean["one"] - ones) / 4 <= 0.03 and abs(mean["both"] - twos) / 2 <= 0.03
    assert result.mean_fraction(0.05) == pytest.approx((mean["one"] + 2 * mean["both"]) / 4)


def _around(center, arm, turn):
    """An atom at ``center`` and one ``arm`` (out, up) from it, turned about z."""
    return center + np.array([[0, 0, 0], [arm[0] * math.cos(turn), arm[0] * math.sin(turn),
                                         arm[1]]])


def test_one_and_two_sites_with_things_in_the_way():
    """Two sites and an argon beside them.  A bent molecule on each hinders the other;
    one on both sites hits the argon in some of its turns.  The exact sum is over a
    grid of the turns, with the geometry written out here."""
    d, scale = 3.3, 0.9
    slab = Atoms("O2H2Ar", [[0, 0, 0], [d, 0, 0], [0, 0, 0.97], [d, 0, 0.97],
                            [d / 2, 3.7, 1.6]], cell=[30, 30, 30])
    sites = [ReactiveGroup(k, k + 2, f"O-H#{k + 1}", k + 1, 1) for k in range(2)]
    arm = (1.9, 0.3)

    def clear(x, some, y, others):
        return all(np.linalg.norm(a - b) >= scale / 0.8 * contact_distance(s, t)
                   for a, s in zip(x, some) for b, t in zip(y, others))
    turns = np.arange(90) * 2 * np.pi / 90 + 0.01
    bent, up = ["C", "Cl"], covalent_distance("O", "C")
    bond = covalent_distance("O", "Al")
    middle = np.array([d / 2, 0, math.sqrt(bond**2 - d**2 / 4)])
    o, h, ar = slab.positions[:2], slab.positions[2:4], slab.positions[4:]

    def alone(k, group):
        there = np.vstack([o[[1 - k]], h[[1 - k]], ar] if group else [o[[1 - k]], ar])
        return [x for t in turns if clear(x := _around(o[k] + [0, 0, up], arm, t), bent, there,
                                          ["O", "H", "Ar"] if group else ["O", "Ar"])]
    ones = [len(alone(k, True)) / 90 for k in range(2)]
    two = sum(clear(x, bent, y, bent) for x in alone(0, False)
              for y in alone(1, False)) / 90**2
    bridge = np.mean([clear(_around(middle, arm, t), ["Al", "Cl"], ar, ["Ar"])
                      for t in turns])
    assert 0.1 < min(ones) and max(ones) < 0.95 and 0.02 < two < 0.8 and 0.2 < bridge < 0.8
    single, double = math.exp(1.0), math.exp(1.8)
    z = 1 + single * sum(ones) + single**2 * two + double * bridge
    exact = {"one": (single * sum(ones) + 2 * single**2 * two) / z, "both": double * bridge / z}
    unweighted = double / (1 + 2 * single + single**2 + double)
    assert abs(exact["both"] - unweighted) > 0.05

    x = [[0, 0, 0], [arm[0], 0, arm[1]]]
    up_ = dict(axis=(0, 0, 1))
    species = [GCMCSpecies("one", Atoms("CCl", x), reaction_energy_eV=-1.0 * kT(T), **up_),
               GCMCSpecies("both", Atoms("AlCl", x), denticity=2, pair_distance_A=d,
                           reaction_energy_eV=-1.8 * kT(T), **up_)]
    result = run_off_lattice_gcmc(slab, species, GCMCSettings(
        T, 0.0, 14000, orientation_tries=4, contact_scale=scale, max_tilt_deg=0.0, seed=1),
        sites=sites)
    mean = result.mean_counts(0.05)
    assert abs(mean["one"] - exact["one"]) / 2 <= 0.03
    assert abs(mean["both"] - exact["both"]) <= 0.03
    assert result.by_species["both"].acceptance_rates["fragment_blocked"] > 0


def _distance(atoms, i, j):
    return float(np.linalg.norm(minimum_image(atoms.positions[i] - atoms.positions[j],
                                              atoms.cell[:], atoms.pbc)))


def test_a_bridge_is_bound_to_both_and_takes_two_groups():
    slab = hydroxyls(4, 3.1)
    methyl = Atoms("AlC", [[0, 0, 0], [0, 0, 1.96]])
    species = GCMCSpecies("AlC", methyl, reaction_energy_eV=-2.0, denticity=2,
                          role=AtomRole.PRECURSOR)
    result = run_off_lattice_gcmc(slab, species, GCMCSettings(T, 0.0, 400))
    n = result.by_species["AlC"].n_adsorbed
    assert n >= 2 and len(result.occupied_sites) == 2 * n
    atoms = result.atoms
    assert (atoms.symbols == "H").sum() == 16 - 2 * n
    for al in np.flatnonzero(atoms.symbols == "Al"):
        near = sorted(_distance(atoms, al, o) for o in np.flatnonzero(atoms.symbols == "O"))
        assert near[:2] == pytest.approx([covalent_distance("O", "Al")] * 2, abs=1e-6)
    roles = read_roles(atoms)
    assert validate_roles(roles, len(atoms), molecule_bonds(atoms)).ok
    assert len(roles.of("precursor")) == len(roles.of("ligand")) == n
    assert not roles.of("inhibitor")


def test_two_different_atoms_hold_a_molecule_either_way_around():
    slab = hydroxyls(2, 4.0, cell=np.diag([8.0, 20.0, 30.0]))
    chain = Atoms("SiCP", [[0, 0, 0], [2.0, 0, 0.6], [4.0, 0, 0]])
    species = GCMCSpecies("chain", chain, reaction_energy_eV=-2.0, binding=(0, 2), denticity=2)
    seen = set()
    for seed in range(8):
        result = run_off_lattice_gcmc(slab, species, GCMCSettings(T, 0.0, 40, seed=seed))
        assert result.verdicts.trusted
        atoms = result.atoms
        for i in np.flatnonzero(atoms.symbols == "Si"):
            o = min(np.flatnonzero(atoms.symbols == "O"), key=lambda k: _distance(atoms, i, k))
            seen.add(np.sign(atoms.positions[i + 2, 0] - atoms.positions[i, 0]))
            assert _distance(atoms, i, o) == pytest.approx(1.75, abs=0.15)
    assert seen == {-1.0, 1.0}


def test_a_relaxation_that_breaks_a_molecule_is_seen():
    """In a new fragment, and in an inhibitor that was there before."""
    slab = hydroxyls(3, 7.0)
    first = run_off_lattice_gcmc(slab, GCMCSpecies("TMS", trimethylsilyl(), silyl_with("Cl"),
                                                   -1.0),
                                 GCMCSettings(T, 0.0, 3, move_weights=(1, 0, 0)))
    assert first.occupied_sites
    methyl = GCMCSpecies("AlC", METHYLENE, reaction_energy_eV=-1.0, role="precursor")

    def pulled(element):
        def energy(atoms):
            x = atoms.get_positions()
            which = [i for i, s in enumerate(atoms.symbols) if s == element]
            x[which[-1:], 2] += 2.0
            return 0.0, x
        return energy
    settings = GCMCSettings(T, 0.0, 1, move_weights=(1, 0, 0))

    def broken(energy):
        result = run_off_lattice_gcmc(first.atoms, methyl, settings, sites=first.open_sites,
                                      energy=energy)
        assert len(result.occupied_sites) == 1
        return next(v for v in result.verdicts.verdicts if v.id == "gcmc.bonds_kept")
    assert broken(lambda atoms: 0.0).ok
    assert "AlC" in broken(pulled("C")).detail
    seen = first.atoms.copy()
    inhibitor = min(read_roles(seen).of("inhibitor"))
    assert seen.symbols[inhibitor] == "Si"

    def off(atoms):
        x = atoms.get_positions()
        x[inhibitor - 1 if atoms.symbols[inhibitor] != "Si" else inhibitor, 2] += 2.0
        return 0.0, x
    assert broken(off).detail.startswith("TMS")


def test_a_whole_ligand_is_a_site():
    """Methyls on aluminum go for chlorine, hydrogens and all, and an oxygen that is
    held twice is no ligand."""
    slab = hydroxyls(2, 6.0)
    methyl = Atoms("AlCH3", [[0, 0, 0], [0, 0, 1.96], [1.03, 0, 2.3], [-0.51, 0.89, 2.3],
                             [-0.51, -0.89, 2.3]])
    grown = run_off_lattice_gcmc(slab, GCMCSpecies(
        "AlMe", methyl, reaction_energy_eV=-1.0, role="precursor"), GCMCSettings(
            T, 0.0, 60, move_weights=(1, 0, 0))).atoms
    ligands = find_ligands(grown, "Al-C")
    assert len(ligands) == 4 and all(len(g.rest) == 3 for g in ligands)
    assert not find_ligands(grown, "Al-O")
    assert [(g.parent, g.terminal) for g in find_ligands(slab, "O-H")] == [
        (g.parent, g.terminal) for g in find_groups(slab, "O-H", operations=())]
    settings = GCMCSettings(T, 0.0, 300)
    result = run_off_lattice_gcmc(grown, GCMCSpecies("Cl", Atoms("Cl"), role="coreactant"),
                                  settings, sites=ligands)
    n = len(result.occupied_sites)
    assert 0 < n < 4                     # some came back, all four atoms where they were
    count = {s: list(result.atoms.symbols).count(s) for s in "CH"} | {
        "Cl": (result.atoms.symbols == "Cl").sum()}
    assert count == {"C": 4 - n, "H": 3 * (4 - n), "Cl": n}
    assert validate_roles(read_roles(result.atoms), len(result.atoms),
                          molecule_bonds(result.atoms)).ok
    assert {g.rest for g in result.open_sites} == {
        g.rest for g in find_ligands(result.atoms, "Al-C")}


def test_what_is_refused():
    slab, one = hydroxyls(2, 3.0), GCMCSpecies("A", Atoms("Cl"))
    for wrong in (dict(denticity=3), dict(binding=(0, 1)), dict(delta_mu_eV=math.inf),
                  dict(pair_tol_A=-1.0), dict(role="nothing")):
        with pytest.raises(ValueError):
            GCMCSpecies("A", METHYLENE, **wrong)
    with pytest.raises(ValueError, match="one name"):
        run_off_lattice_gcmc(slab, [one, one], FREE)
    with pytest.raises(TypeError, match="GCMCSpecies"):
        run_off_lattice_gcmc(slab, [], FREE)
    far = GCMCSpecies("far", METHYLENE, denticity=2, pair_distance_A=9.0, pair_tol_A=0.1)
    result = run_off_lattice_gcmc(slab, far, replace(FREE, n_steps=50))
    assert not result.occupied_sites
    copper = fcc111("Cu", (2, 2, 2), vacuum=7.0)
    with pytest.raises(ValueError, match="an atom holds each"):
        run_off_lattice_gcmc(copper, replace(far, pair_distance_A=3.0), FREE,
                             sites=slab_sites(copper, kinds=("hollow",))[1])
    attach_roles(slab, StructureRoles.from_atoms({"substrate": range(len(slab))}))
    assert run_off_lattice_gcmc(slab, one, replace(FREE, n_steps=5)).atoms is not slab
