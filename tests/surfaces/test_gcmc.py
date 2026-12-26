"""Inhibitor coverage by grand canonical Monte Carlo against exact answers, and the
sites an inhibitor leaves to a precursor."""

import logging
import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from silylated import (
    ISOPROPYL,
    METHYL,
    hydroxyls,
    silyl_with,
    titanium_chloride,
    trimethylsilyl,
)

from srxnkit.graphs import AtomRole, attach_roles, read_roles
from srxnkit.graphs.bonds import covalent_distance, molecule_bonds
from srxnkit.graphs.contacts import contact_distance
from srxnkit.graphs.roles import validate_roles
from srxnkit.numerics import minimum_image
from srxnkit.numerics.units import kT
from srxnkit.surfaces import (
    GCMCSettings,
    GCMCSpecies,
    evaluate_precursor_blocking,
    find_groups,
    run_off_lattice_gcmc,
    slab_sites,
)

TMS = trimethylsilyl()
CHLORINE = Atoms("Cl")
ALWAYS = GCMCSettings(temperature_K=423.0, delta_mu_eV=0.0, n_steps=500)


@pytest.fixture(autouse=True)
def quiet(caplog):
    caplog.set_level(logging.ERROR, logger="srxnkit")


def _groups(slab):
    return find_groups(slab, "O-H", operations=())


def _species(leaving=None, **more):
    return GCMCSpecies("TMS", TMS, None if leaving is None else silyl_with(leaving),
                       **{"reaction_energy_eV": -1.0, **more})


@pytest.mark.parametrize("driving_kT, weights", [
    (-2.0, (0.4, 0.4, 0.2)), (0.0, (0.4, 0.4, 0.2)), (2.0, (0.4, 0.4, 0.2)),
    (0.0, (0.6, 0.3, 0.1))])
def test_sites_that_do_not_see_each_other_follow_langmuir(driving_kT, weights):
    """And how often a move is tried does not matter."""
    energy = -0.7
    settings = GCMCSettings(500.0, energy + driving_kT * kT(500.0), 9000, weights,
                            orientation_tries=1, contact_scale=0.0, seed=3)
    result = run_off_lattice_gcmc(
        hydroxyls(6), GCMCSpecies("Cl", CHLORINE, reaction_energy_eV=energy), settings)
    exact = 1.0 / (1.0 + math.exp(-driving_kT))
    assert abs(result.mean_fraction(0.1) - exact) <= 0.03
    assert result.verdicts.trusted and not result.acceptance_rates["intact_blocked"]


def _bent(turn):
    """The two atoms of the fragment below on a site at the origin, turned about z."""
    c = covalent_distance("O", "C")
    return np.array([[0, 0, c], [1.9 * math.cos(turn), 1.9 * math.sin(turn), c + 0.3]])


@pytest.mark.parametrize("parent", [False, True])
def test_two_molecules_in_each_others_way_against_the_partition_function(parent):
    """Bent fragments on two sites hinder and attract each other as they turn.  The
    sum over states is done on a grid of both angles.  That a parent molecule has to
    fit, too, on the way in and out changes how often a step succeeds, not the average."""
    d, beta, scale = 3.1, 1.0 / kT(400.0), 0.9
    slab = Atoms("O2H2", [[0, 0, 0], [d, 0, 0], [0, 0, 0.97], [d, 0, 0.97]],
                 cell=[30, 30, 30])
    symbols = ["C", "Cl"]

    def attraction(x, y):
        return -0.04 * math.exp(-((np.linalg.norm(x - y) - 3.5) ** 2))

    def clear(x, some, y, others):
        return all(np.linalg.norm(a - b) >= scale / 0.8 * contact_distance(s, t)
                   for a, s in zip(x, some) for b, t in zip(y, others))

    angles = np.arange(60) * 2 * np.pi / 60 + 0.01
    here = [_bent(t) for t in angles]
    there = [x + [d, 0, 0] for x in here]
    bare, group = np.array([[d, 0, 0]]), np.array([[d, 0, 0], [d, 0, 0.97]])
    one = np.mean([clear(x, symbols, group, ["O", "H"]) for x in here])
    first = [x for x in here if clear(x, symbols, bare, ["O"])]
    second = [x for x in there if clear(x, symbols, np.zeros((1, 3)), ["O"])]
    two = sum(math.exp(-beta * attraction(x[1], y[1])) for x in first for y in second
              if clear(x, symbols, y, symbols)) / len(angles) ** 2
    assert 0.1 < one < 0.95 and 0.05 < two < 0.8
    driving = 1.0
    z = math.exp(driving)
    mean = (2 * z * one + 2 * z**2 * two) / (1 + 2 * z * one + z**2 * two) / 2
    unweighted = (2 * z + 2 * z**2) / (1 + 2 * z + z**2) / 2
    assert abs(mean - unweighted) > 0.08

    def energy(atoms):
        x = atoms.positions[atoms.symbols == "Cl"]
        return attraction(*x) if len(x) == 2 else 0.0

    piece = Atoms("CCl", [[0, 0, 0], [1.9, 0, 0.3]])
    whole = Atoms("CBr", [[0, 0, 0], [-2.4, 0, 0.3]]) if parent else None
    species = GCMCSpecies("bent", piece, whole, axis=(0, 0, 1), intact_axis=(0, 0, 1),
                          reaction_energy_eV=-0.5, intact_distance_A=1.9)
    settings = GCMCSettings(400.0, -0.5 + driving / beta, 9000, orientation_tries=4,
                            contact_scale=scale, max_tilt_deg=0.0, seed=1)
    result = run_off_lattice_gcmc(slab, species, settings, sites=_groups_of_two(),
                                  energy=energy)
    assert abs(result.mean_fraction(0.05) - mean) <= 0.03
    for refusal in ("intact_blocked", "delete_blocked"):
        assert (result.acceptance_rates[refusal] > 100) is parent


def _groups_of_two():
    from srxnkit.surfaces import ReactiveGroup
    return [ReactiveGroup(k, k + 2, f"O-H#{k + 1}", k + 1, 1) for k in range(2)]


def test_one_seed_is_one_run():
    slab, species = hydroxyls(4), _species("Cl", reaction_energy_eV=-0.05)
    a, b = (run_off_lattice_gcmc(slab, species, ALWAYS) for _ in range(2))
    assert a.history == b.history and a.occupied_sites == b.occupied_sites
    assert np.array_equal(a.atoms.positions, b.atoms.positions)
    assert a.history != run_off_lattice_gcmc(slab, species, replace(ALWAYS, seed=1)).history
    assert {h["move"] for h in a.history} == {"insert", "delete", "reorient"}
    few = run_off_lattice_gcmc(slab, species, replace(ALWAYS, record_every=100))
    assert few.history == [h for h in a.history if h["step"] % 100 == 0]


def test_one_fragment_from_two_molecules_covers_differently():
    """Trimethylsilyl from the chloride and from the diisopropylamide: the same
    fragments and energies, and the larger molecule stops earlier."""
    slab = hydroxyls(5, 4.5)
    small, large = [], []
    for seed in range(3):
        settings = replace(ALWAYS, n_steps=700, seed=seed)
        for leaving, out in (("Cl", small), ([ISOPROPYL] * 2, large)):
            out.append(run_off_lattice_gcmc(slab, _species(leaving), settings))
    assert min(r.coverage_nm2 for r in small) > 1.3 * max(r.coverage_nm2 for r in large) > 0
    assert (min(r.acceptance_rates["intact_blocked"] for r in large)
            > max(r.acceptance_rates["intact_blocked"] for r in small))
    for r in small + large:
        assert r.verdicts.trusted and r.free_sites
        assert r.coverage_nm2 == pytest.approx(len(r.occupied_sites) / (2.25 * 2.25))
        assert r.history[-1]["energy_eV"] == pytest.approx(-len(r.occupied_sites))


def test_the_molecule_has_to_fit_to_leave_as_well():
    """Filled without a parent, then asked to leave as one that has no room."""
    slab = hydroxyls(4, 4.5)
    settings = replace(ALWAYS, delta_mu_eV=-0.5, contact_scale=0.0,
                       intact_contact_scale=0.8, n_steps=800)
    huge = GCMCSpecies("Cl", CHLORINE, silyl_with([ISOPROPYL] * 2), reaction_energy_eV=-0.5)
    rates = run_off_lattice_gcmc(slab, huge, settings).acceptance_rates
    assert rates["intact_blocked"] > 0 and rates["delete_blocked"] > 0


def test_every_contact_in_the_end_is_wide_enough():
    slab = hydroxyls(4, 4.6, jitter_A=0.4)
    atoms = run_off_lattice_gcmc(slab, _species([METHYL] * 2), ALWAYS).atoms
    pieces = list(read_roles(atoms).groups_of("inhibitor").values())
    assert len(pieces) > 2
    for k, some in enumerate(pieces):
        for other in pieces[k + 1:]:
            for i in some:
                d = np.linalg.norm(minimum_image(
                    atoms.positions[list(other)] - atoms.positions[i], atoms.cell[:],
                    atoms.pbc), axis=1)
                least = [contact_distance(atoms[i].symbol, atoms[j].symbol) for j in other]
                assert (d >= np.array(least) - 1e-9).all()


def test_blocking_grows_with_the_inhibitor_and_the_roles_say_who_is_who():
    slab = hydroxyls(5, 4.8)
    bare = evaluate_precursor_blocking(slab, _groups(slab), titanium_chloride())
    assert bare.blocking_efficiency == 0.0 and bare.accessible_sites == bare.total_sites == 25
    found, taken = [bare.blocking_efficiency], [0]
    for steps in (12, 40, 600):                # the same run, cut short
        r = run_off_lattice_gcmc(slab, _species("Cl"), replace(ALWAYS, n_steps=steps))
        report = evaluate_precursor_blocking(r.atoms, r.open_sites, titanium_chloride())
        assert report.occupied_by_inhibitor == len(r.occupied_sites)
        assert report.unreacted_sites == len(r.free_sites) == len(report.per_site_status)
        assert report.accessible_sites + report.sterically_blocked_sites \
            + report.occupied_by_inhibitor == report.total_sites == 25
        found.append(report.blocking_efficiency)
        taken.append(len(r.occupied_sites))
    assert found == sorted(set(found)) and taken == sorted(set(taken)) and found[-1] > 0.8

    roles = read_roles(r.atoms)
    assert validate_roles(roles, len(r.atoms), molecule_bonds(r.atoms)).ok
    inhibitors = roles.groups_of(AtomRole.INHIBITOR)
    assert {len(g) for g in inhibitors.values()} == {len(TMS)}
    assert roles.of("inhibitor") == {i for g in inhibitors.values() for i in g}
    assert len(roles.of("reactive_group")) == 2 * len(r.free_sites)
    assert {(g.parent, g.terminal) for g in r.open_sites} == {
        (g.parent, g.terminal)
        for g in _groups(r.atoms)}
    assert roles.frozen == set(range(25)) == set(r.atoms.constraints[0].index)


def test_a_covered_surface_goes_into_a_network():
    """The silanols under the methyls are found, and the inhibitor is left alone."""
    from srxnkit.networks import half_reaction_network
    r = run_off_lattice_gcmc(hydroxyls(3, 5.0), _species("Cl"), ALWAYS)
    network = half_reaction_network(r.atoms, titanium_chloride(), max_depth=2)
    assert {"molecular_adsorption", "ligand_exchange"} <= {e.family for e in network.edges}
    inhibitor, before = read_roles(r.atoms).of("inhibitor"), network.states[network.root].bonds
    assert inhibitor and not any(
        inhibitor & set(bond) for s in network.states.values() for bond in s.bonds ^ before)


def test_a_small_inhibitor_follows_a_large_one():
    """Sequential doses: what the first left is offered to the second."""
    slab = hydroxyls(5, 4.5)
    first = run_off_lattice_gcmc(slab, _species([ISOPROPYL] * 2), ALWAYS)
    second = run_off_lattice_gcmc(first.atoms, replace(_species("Cl"), name="second"),
                                  replace(ALWAYS, seed=5), sites=first.open_sites)
    assert second.occupied_sites
    names = list(read_roles(second.atoms).groups_of("inhibitor"))
    assert sum(n.startswith("TMS") for n in names) == len(first.occupied_sites)
    assert sum(n.startswith("second") for n in names) == len(second.occupied_sites)
    before, after = (evaluate_precursor_blocking(r.atoms, r.open_sites, titanium_chloride())
                     for r in (first, second))
    assert before.total_sites == after.total_sites == 25
    assert after.blocking_efficiency > before.blocking_efficiency


def test_a_disordered_surface_in_a_skewed_cell():
    """The same however the cell is drawn: a long, thin one of the same lattice."""
    cell = np.array([[20.0, 0, 0], [7.0, 19.0, 0], [0, 0, 30.0]])
    slab = hydroxyls(4, cell=cell, jitter_A=0.7, seed=2)
    other = slab.copy()
    other.set_cell(np.array([[1, 0, 0], [3, 1, 0], [0, 0, 1]]) @ cell)
    species = _species([METHYL] * 2)
    a, b = (run_off_lattice_gcmc(s, species, ALWAYS) for s in (slab, other))
    assert a.occupied_sites == b.occupied_sites and 0.2 < a.fractional_coverage < 0.9
    assert a.coverage_nm2 == pytest.approx(len(a.occupied_sites) / 3.8)
    found = [evaluate_precursor_blocking(r.atoms, r.open_sites, titanium_chloride())
             for r in (a, b)]
    assert found[0].blocking_efficiency == found[1].blocking_efficiency > a.fractional_coverage
    assert ([s.accessible for s in found[0].per_site_status]
            == [s.accessible for s in found[1].per_site_status])


def test_a_molecule_meets_its_own_images():
    """One site in a cell too narrow for the fragment."""
    wide, narrow = hydroxyls(1, 9.0), hydroxyls(1, 5.0)
    assert run_off_lattice_gcmc(wide, _species(), ALWAYS).fractional_coverage == 1.0
    result = run_off_lattice_gcmc(narrow, _species(), ALWAYS)
    assert result.fractional_coverage == 0.0 and result.acceptance_rates["fragment_blocked"]


def test_a_potential_and_a_relaxation():
    """O on the hollows of Cu(111) with EMT: no group, no atom to give up."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=7.0)
    slab.set_constraint(FixAtoms(range(len(slab))))
    sites = slab_sites(slab, kinds=("hollow",))[1]
    settings = GCMCSettings(500.0, 0.0, 25, contact_scale=0.7, relax_steps=5)
    oxygen = GCMCSpecies("O", Atoms("O"), reaction_energy_eV=-6.0)
    result = run_off_lattice_gcmc(slab, oxygen, settings, sites=sites, energy=EMT())
    n = len(result.occupied_sites)
    assert n and "gcmc.fragments_bound" in {v.id for v in result.verdicts.verdicts}
    again = result.atoms.copy()
    again.calc = EMT()
    assert result.history[-1]["energy_eV"] == pytest.approx(
        again.get_potential_energy() - 6.0 * n)
    assert np.array_equal(result.atoms.positions[:8], slab.positions)

    # a function may relax: here it lifts every oxygen
    def lifted(atoms):
        x = atoms.get_positions()
        x[atoms.symbols == "O", 2] = 12.0
        return 0.0, x
    done = run_off_lattice_gcmc(slab, oxygen, replace(settings, relax_steps=0),
                                sites=sites, energy=lifted)
    assert np.allclose(done.atoms.positions[8:, 2], 12.0)


def test_what_is_refused():
    slab, species = hydroxyls(2), _species()
    for wrong in (dict(temperature_K=0.0), dict(n_steps=0), dict(n_steps=1.5),
                  dict(move_weights=(1, 1)), dict(move_weights=(0, 0, 0)),
                  dict(move_weights=(1, -1, 1)), dict(delta_mu_eV=math.nan),
                  dict(contact_scale=-1.0), dict(max_tilt_deg=200.0)):
        with pytest.raises(ValueError):
            replace(ALWAYS, **wrong)
    assert sum(replace(ALWAYS, move_weights=(2, 2, 1)).move_weights) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="needs an ASE calculator"):
        run_off_lattice_gcmc(slab, species, replace(ALWAYS, relax_steps=3))
    with pytest.raises(ValueError, match="not finite"):
        run_off_lattice_gcmc(slab, species, ALWAYS, energy=lambda atoms: math.nan)
    with pytest.raises(ValueError, match="same atom"):
        run_off_lattice_gcmc(slab, species, ALWAYS, sites=_groups(slab)[:1] * 2)
    with pytest.raises(ValueError, match="no O-H or N-H"):
        run_off_lattice_gcmc(fcc111("Cu", (1, 1, 2), vacuum=5.0), species, ALWAYS)
    with pytest.raises(ValueError, match="binding"):
        run_off_lattice_gcmc(slab, replace(species, binding=99), ALWAYS)
    with pytest.raises(ValueError, match="no metal"):
        evaluate_precursor_blocking(slab, _groups(slab), Atoms("H2O"))
    with pytest.raises(ValueError, match="no sites"):
        evaluate_precursor_blocking(attach_roles(slab, None), [], titanium_chloride())
