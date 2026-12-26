"""Cycles of two pulses on toy hydroxyls: sites come back, atoms are accounted for."""

import logging
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.emt import EMT
from silylated import METHYL, branch, hydroxyls, silyl_with, trimethylsilyl

from srxnkit.graphs import read_roles
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.roles import validate_roles
from srxnkit.surfaces import (
    DepositionSettings,
    GCMCSettings,
    GCMCSpecies,
    KMCSettings,
    PulseSpec,
    find_groups,
    run_deposition_cycles,
    run_off_lattice_gcmc,
    selectivity,
    vacuum_gap,
)

DOSE = GCMCSettings(500.0, 0.0, 250, move_weights=(0.8, 0.0, 0.2))
DIMETHYL = Atoms(*branch(("Al", [METHYL, METHYL])))
METAL = PulseSpec("TMA", GCMCSpecies("AlMe2", DIMETHYL, reaction_energy_eV=-1.0),
                  gcmc_settings=DOSE)
WATER = PulseSpec("water", GCMCSpecies("OH", Atoms("OH", [[0, 0, 0], [0.5, 0, 0.83]]),
                                       reaction_energy_eV=-1.0),
                  site_finder="Al-C", gcmc_settings=DOSE, role="coreactant")
TWO = DepositionSettings(n_cycles=2)


@pytest.fixture(autouse=True)
def quiet(caplog):
    caplog.set_level(logging.ERROR, logger="srxnkit")


@pytest.fixture(scope="module")
def grown():
    return run_deposition_cycles(hydroxyls(3, 6.0), [METAL, WATER], settings=TWO)


def test_two_cycles_account_for_every_atom(grown):
    area = 1.8 * 1.8
    assert len(grown.trajectory) == 5 and [c.cycle for c in grown.cycles] == [1, 2]
    al = water = 0
    for c, after in zip(grown.cycles, grown.trajectory[2::2]):
        al += c.pulse_counts["TMA"]
        water += c.pulse_counts["water"]
        symbols = list(after.symbols)
        assert symbols.count("Al") == al and symbols.count("O") == 9 + water
        assert symbols.count("C") == 2 * al - water
        assert c.areal_loading_nm2 == pytest.approx({"Al": al / area, "O": water / area})
        assert c.stoichiometry == pytest.approx({"Al": 1.0, "O": water / al})
        came = after.arrays["deposition_cycle"]
        new = [s for s, k in zip(symbols, came) if k > 0]
        assert set(came) == set(range(c.cycle + 1))
        assert c.impurity_fraction == pytest.approx(
            {e: new.count(e) / len(new) for e in "CNH"})
        assert c.site_counts["water"] == len(find_groups(after, "O-H", side="both",
                                                         operations=()))
        assert c.gpc_A > 0 and c.roughness_rq_A > 0
    # the first dose finds all nine hydroxyls, the second those that water made
    assert grown.cycles[0].site_counts["TMA"] == 2 * grown.cycles[0].pulse_counts["TMA"]
    assert grown.cycles[1].pulse_counts["TMA"] > 3
    assert grown.mean_gpc_A == pytest.approx(np.mean([c.gpc_A for c in grown.cycles]))
    assert grown.verdicts.trusted
    roles = read_roles(grown.atoms)
    assert validate_roles(roles, len(grown.atoms), molecule_bonds(grown.atoms)).ok
    # aluminum with an oxygen on it is of the solid, one whose methyls are left is not yet
    assert roles.of("coreactant") and not roles.of("precursor")
    assert read_roles(grown.trajectory[-2]).of("precursor")
    assert roles.frozen == set(range(9))


def test_the_height_and_roughness_are_those_of_the_topmost_atoms():
    """Without a pulse that does anything: a flat surface; then one atom on it."""
    slab = hydroxyls(3, 6.0)
    nothing = replace(METAL, gcmc_settings=replace(DOSE, delta_mu_eV=-9.0))
    c = run_deposition_cycles(slab, [nothing], settings=DepositionSettings(1)).cycles[0]
    assert c.pulse_counts == {"TMA": 0} and c.gpc_A == 0.0 == c.roughness_rq_A
    assert c.stoichiometry == {} and c.areal_loading_nm2 == {"Al": 0.0}
    one = replace(METAL, species=GCMCSpecies("Al", Atoms("Al"), reaction_energy_eV=-1.0),
                  gcmc_settings=replace(DOSE, n_steps=1, move_weights=(1, 0, 0)))
    c = run_deposition_cycles(slab, [one], settings=DepositionSettings(1)).cycles[0]
    rise = 0.66 + 1.21                        # the covalent radii of O and Al
    assert c.gpc_A == pytest.approx(rise / 9, abs=1e-3)
    assert c.roughness_rq_A == pytest.approx(rise * np.sqrt(8) / 9, abs=1e-3)


def test_the_vacuum_is_kept_and_the_atoms_stay_where_they_are():
    slab = hydroxyls(2, 6.0)
    slab.cell[2, 2] = 10.0
    out = run_deposition_cycles(slab, [METAL, WATER], settings=TWO)
    assert all(vacuum_gap(a) >= 12.0 - 1e-9 for a in out.trajectory)
    assert out.atoms.cell[2, 2] > out.trajectory[0].cell[2, 2] > 10.0 == slab.cell[2, 2]
    assert np.array_equal(out.atoms.positions[:8], slab.positions[:8])
    assert "deposition_cycle" not in slab.arrays


def test_an_inhibited_surface_grows_less():
    slab = hydroxyls(4, 5.0)
    covered = run_off_lattice_gcmc(slab, GCMCSpecies(
        "TMS", trimethylsilyl(), silyl_with("Cl"), -1.0), DOSE).atoms
    a, b = (run_deposition_cycles(s, [METAL, WATER], settings=TWO) for s in (slab, covered))
    rows = selectivity(a, b)
    for row, g, ng in zip(rows, a.cycles, b.cycles):
        x, y = g.areal_loading_nm2["Al"], ng.areal_loading_nm2["Al"]
        assert row["selectivity"] == pytest.approx((x - y) / (x + y)) and 0 < x - y
        assert 0 < row["delay_cycles"] <= row["cycle"]
    assert len(read_roles(b.atoms).groups_of("inhibitor")) == len(
        read_roles(covered).groups_of("inhibitor"))
    assert b.verdicts.trusted
    # silicon of the inhibitor is no film
    assert "Si" not in b.cycles[-1].areal_loading_nm2
    same = selectivity(a, a, element="O")
    assert [r["selectivity"] for r in same] == [r["delay_cycles"] for r in same] == [0.0, 0.0]
    with pytest.raises(ValueError, match="growth element"):
        selectivity(a, b, element="Zr")


def test_nothing_on_either_surface_is_no_selectivity():
    nothing = replace(METAL, gcmc_settings=replace(DOSE, delta_mu_eV=-9.0))
    r = run_deposition_cycles(hydroxyls(2, 6.0), [nothing], settings=DepositionSettings(1))
    assert selectivity(r, r)[0]["selectivity"] == 0.0


def test_a_pulse_by_rates_a_custom_finder_and_a_hook():
    seen = []

    def left_half(atoms):
        return [g for g in find_groups(atoms, "O-H", operations=())
                if atoms.positions[g.parent, 0] < 9.0]

    def purge(atoms, calculator):
        seen.append((len(atoms), calculator))
        atoms.positions[-1, 2] += 0.25
        atoms.info.clear()                   # what some codes hand back
        del atoms.arrays["deposition_cycle"]
        return atoms
    pulse = PulseSpec("TMA", METAL.species, mode="kmc", site_finder=left_half,
                      kmc_settings=KMCSettings(50.0, 100), rate_fn=lambda *_: 1.0,
                      post_pulse_hook=purge)
    emt = EMT()
    slab = hydroxyls(3, 6.0)
    r = run_deposition_cycles(slab, [pulse], settings=DepositionSettings(1), calculator=emt)
    assert r.cycles[0].pulse_counts["TMA"] == 3 or r.cycles[0].pulse_counts["TMA"] == 6
    assert seen == [(len(r.atoms), emt)] and read_roles(r.atoms).of("precursor")
    x = r.atoms.positions[r.atoms.symbols == "Al"]
    assert (x[:, 0] < 9.0).all()

    def adds(atoms, calculator):
        return atoms + Atoms("Ar", [[0, 0, 12.0]])
    with pytest.raises(ValueError, match="attach them again"):
        run_deposition_cycles(slab, [replace(METAL, post_pulse_hook=adds)],
                              settings=DepositionSettings(1))


def test_a_pulse_with_no_site_is_said():
    r = run_deposition_cycles(hydroxyls(2, 6.0), [replace(WATER, name="first")],
                              settings=DepositionSettings(1))
    assert r.cycles[0].pulse_counts == {"first": 0} and not r.cycles[0].site_counts["first"]
    assert next(v for v in r.verdicts.verdicts if v.id == "deposition.sites").detail


def test_one_seed_is_one_run(grown):
    again, other = (run_deposition_cycles(hydroxyls(3, 6.0), [METAL, WATER], settings=s)
                    for s in (TWO, replace(TWO, seed=1)))
    assert again.cycles == grown.cycles != other.cycles
    assert np.array_equal(again.atoms.positions, grown.atoms.positions)


def test_what_is_refused():
    for wrong in (dict(mode="mc"), dict(mode="kmc"), dict(gcmc_settings=None),
                  dict(site_finder="hydroxyl"), dict(role="nothing"),
                  dict(mode="kmc", kmc_settings=KMCSettings(1.0, 1))):
        with pytest.raises(ValueError):
            replace(METAL, **wrong)
    for wrong in (dict(n_cycles=0), dict(n_cycles=1.5), dict(min_vacuum_A=-1.0),
                  dict(growth_elements=("H",))):
        with pytest.raises(ValueError):
            replace(TWO, **wrong)
    with pytest.raises(TypeError):
        replace(TWO, growth_elements="Al")
    slab = hydroxyls(2, 6.0)
    with pytest.raises(ValueError, match="one name"):
        run_deposition_cycles(slab, [METAL, METAL], settings=TWO)
    with pytest.raises(TypeError, match="PulseSpec"):
        run_deposition_cycles(slab, [], settings=TWO)
