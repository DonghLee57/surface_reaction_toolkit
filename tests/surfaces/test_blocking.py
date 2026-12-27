"""Whether a rigid molecule fits on a site, and which sites an inhibitor leaves to a
precursor: against distances written out, areas of caps, and symmetry."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms
from ase.build import fcc111
from silylated import covered, hydroxyls, titanium_chloride, trimethylsilyl

from srxnkit.graphs import AtomRole, attach_roles, read_roles
from srxnkit.graphs.bonds import covalent_distance, molecule_bonds
from srxnkit.graphs.contacts import contact_distance, contact_radius
from srxnkit.graphs.roles import validate_roles
from srxnkit.numerics import accelerated, minimum_image
from srxnkit.surfaces import (
    ReactiveGroup,
    as_site,
    evaluate_precursor_blocking,
    find_groups,
    slab_sites,
)
from srxnkit.surfaces.steric_fit import (
    FAR,
    Body,
    Surroundings,
    anchors_of,
    perpendicular_to,
    random_pair_turns,
    random_turns,
)

UP = np.array([0.0, 0.0, 1.0])


def _groups(slab):
    return find_groups(slab, "O-H", side="both", operations=())


# -- how a molecule stands ---------------------------------------------------------------

def test_turns_are_rotations_spread_evenly_over_the_cap():
    turns = random_turns(np.random.default_rng(0), 20000, 60.0)
    assert np.allclose(turns @ turns.transpose(0, 2, 1), np.eye(3))
    assert np.allclose(np.linalg.det(turns), 1.0)
    out = turns @ UP
    assert out[:, 2].min() >= 0.5 and out[:, 2].mean() == pytest.approx(0.75, abs=0.005)
    assert np.abs(out[:, :2].mean(axis=0)).max() < 0.02
    about = turns[:, 0, 0] + turns[:, 1, 1]            # (1 + c) cos(whole turn about z)
    assert abs(about.mean()) < 0.03
    straight = random_turns(np.random.default_rng(0), 50, 0.0)
    assert np.allclose(straight @ UP, UP)


def test_a_molecule_on_two_sites_rocks_about_their_line():
    rng = np.random.default_rng(1)
    two = random_pair_turns(rng, 4000, 30.0, spins=False)
    along = two @ [1.0, 0.0, 0.0]
    assert np.allclose(np.abs(along[:, 0]), 1.0)       # either way around
    assert (along[:, 0] > 0).mean() == pytest.approx(0.5, abs=0.03)
    rock = np.degrees(np.arccos((two @ UP)[:, 2]))
    assert rock.max() <= 30.0 + 1e-9 and rock.mean() == pytest.approx(15.0, abs=0.5)
    one = random_pair_turns(rng, 4000, 0.0, spins=True)
    assert np.allclose(one @ UP, UP) and np.abs((one @ [1.0, 0, 0]).mean(axis=0)).max() < 0.05


def test_a_body_stands_on_what_binds():
    chloride = titanium_chloride()
    body = Body.of(trimethylsilyl())
    assert body.binding == (0,) and body.span_A == 0.0 and np.allclose(body.x[0], 0.0)
    assert np.allclose(body.x[[1, 5, 9]].mean(axis=0)[:2], 0) and body.x[1, 2] > 0.5
    assert body.reach == pytest.approx(np.linalg.norm(body.x, axis=1).max())
    assert body.bonds_away.tolist() == [0, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2]
    given = Body.of(chloride, 0, chloride.positions[1])
    assert np.allclose(given.x[1], 2.17 * UP)

    chain = Atoms("NCCN", [[3, 1, 0], [4, 2, 0.5], [5, 3, 0.5], [6, 4, 0]])
    pair = Body.of(chain, (0, 3))
    assert pair.span_A == pytest.approx(18**0.5)
    assert np.allclose(pair.x[[0, 3]], [[-(18**0.5) / 2, 0, 0], [18**0.5 / 2, 0, 0]])
    assert (pair.x[1:3, 2] > 0).all() and pair.bonds_away.tolist() == [0, 1, 1, 0]
    assert np.allclose(np.linalg.norm(pair.x[1] - pair.x[2]), 2**0.5)
    assert np.allclose(Body.of(chain, (0, 3), (0, 0, -1)).x[1, 2], -0.5)
    with pytest.raises(ValueError, match="one atom binds, or two"):
        Body.of(chain, (0, 1, 2))
    assert np.allclose(perpendicular_to(UP, np.array([1.0, 0, 5.0])), [1, 0, 0])
    assert np.allclose(perpendicular_to(np.array([1.0, 0, 0]), np.zeros(3)), UP)
    assert np.allclose(perpendicular_to(UP, UP), [1, 0, 0])


# -- does it fit -------------------------------------------------------------------------

@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("pbc", [(True, True, False), (True, True, True), (False,) * 3])
def test_fits_against_every_image_written_out(pbc, compiled):
    """Strangers at random in a skewed cell so small that the molecule meets itself."""
    rng = np.random.default_rng(4)
    cell = np.array([[6.6, 0, 0], [2.9, 6.4, 0], [0.5, 0.8, 9.0]])
    body, scale = Body.of(titanium_chloride()), 0.62
    shifts = np.array([n for n in product(range(-3, 4), repeat=3)
                       if all(p or not k for p, k in zip(pbc, n))]) @ cell
    seen = set()
    for _ in range(12):
        symbols = [str(s) for s in rng.choice(["O", "H", "Si"], 3)]
        x, center = rng.random((3, 3)) @ cell, rng.random(3) @ cell
        there = np.array([True, True, rng.random() < 0.5])
        poses = body.x @ random_turns(rng, 12, 180.0).transpose(0, 2, 1)
        others, own = (np.array([contact_radius(s) for s in some])
                       for some in (symbols, body.symbols))
        expected = []
        for pose in poses:
            apart = np.linalg.norm((center + pose)[:, None, None] - x[None, :, None]
                                   - shifts, axis=3)
            good = (apart >= scale * np.add.outer(own, others)[..., None])[:, there].all()
            apart = np.linalg.norm(pose[:, None, None] - pose[None, :, None]
                                   - shifts[shifts.any(axis=1)], axis=3)
            good &= (apart >= scale * np.add.outer(own, own)[..., None]).all()
            expected.append(bool(good))
        with accelerated(compiled):
            found = Surroundings(symbols, cell, pbc).fits(
                body, poses, center, x, there, np.full((1, 3), FAR), scale)
        assert found.tolist() == expected
        seen |= set(expected)
    assert seen == {True, False}


def test_atoms_two_bonds_apart_are_no_contact_and_their_images_are():
    """A methyl on the oxygen of a hydroxyl: its H is near that O, two bonds away.  In a
    cell 3 A wide the next O is just as near, and a stranger."""
    methyl = Atoms("CH3", [[0, 0, 0], [1.03, 0, 0.36], [-0.51, 0.89, 0.36], [-0.51, -0.89, 0.36]])
    for width, fits in ((12.0, True), (3.0, False)):
        slab = hydroxyls(1, width)
        anchor, = anchors_of(slab, _groups(slab))
        assert (anchor.parent, anchor.leaving, anchor.held_by) == (1, (2,), (1,))
        body = Body.of(methyl)
        x, there = slab.get_positions(), np.array([True, True, False])
        bonds = Surroundings.bonds_from(slab, [anchor])
        assert bonds.tolist() == [[1, 0, 1]]
        around = Surroundings(slab.get_chemical_symbols(), slab.cell[:], slab.pbc)
        center = x[1] + anchor.offset(slab, "C")
        assert np.linalg.norm(center - x[1]) == pytest.approx(covalent_distance("O", "C"))
        ask = (body, body.x[None], center, x, there)
        assert around.fits(*ask, bonds, 0.8).tolist() == [fits]
        assert not around.fits(*ask, np.full((1, 3), FAR), 0.8)[0]
        assert around.fits(*ask, np.full((1, 3), FAR), 0.0)[0]     # no contact asked for


def test_a_molecule_on_two_sites_touches_what_holds_it():
    """One atom over the middle of two oxygens, each near it as bonded, not as strangers;
    with ``held_at`` the nearest image of each is meant."""
    slab = Atoms("O2", [[0, 0, 5], [2.8, 0, 5]], cell=[20, 20, 20], pbc=True)
    body = Body.of(Atoms("AlH", [[0, 0, 0], [0, 0, 1.6]]))
    center, x = np.array([1.4, 0, 6.2]), slab.get_positions()
    around = Surroundings(["O", "O"], slab.cell[:], slab.pbc)
    ask = (body, body.x[None], center, x, np.ones(2, bool))
    one = np.array([[0, FAR]])
    both = np.array([[0, FAR], [FAR, 0]])
    held_at = x - center
    assert not around.fits(*ask, one, 0.8, held_at=held_at[:1])[0]
    assert around.fits(*ask, both, 0.8, held_at=held_at)[0]


def test_sites_of_every_kind_and_those_refused():
    slab = hydroxyls(2, 6.0)
    group = _groups(slab)[0]
    from_group, from_record = (anchors_of(slab, [g])[0] for g in (group, as_site(group, slab)))
    assert from_group.leaving == from_record.leaving == (group.terminal,)
    assert np.allclose(from_group.axis @ UP, UP)
    assert np.linalg.norm(from_group.offset(slab, "Ti", bonded=False)) == pytest.approx(
        contact_distance("O", "Ti"))
    assert np.allclose(from_group.offset(slab, "Ti", 2.0), 2.0 * UP)
    whole = replace(group, rest=(0,))
    assert anchors_of(slab, [whole])[0].leaving == (group.terminal, 0)
    with pytest.raises(ValueError, match="same atom"):
        anchors_of(slab, [group, group])
    moved = slab.copy()
    moved.positions[group.terminal, 2] += 1.0
    with pytest.raises(ValueError, match="no atom is where"):
        anchors_of(moved, [as_site(group, slab)])

    copper = fcc111("Cu", (2, 2, 3), vacuum=7.0)
    hollow = next(s for s in slab_sites(copper)[1] if s.kind == "hollow")
    anchor, = anchors_of(copper, [hollow])
    assert anchor.parent is None and anchor.leaving == () and len(anchor.held_by) == 3
    bonded, near = (anchor.offset(copper, "O", bonded=b)[2] for b in (True, False))
    assert near > bonded > copper.positions[:, 2].max()


# -- what a precursor reaches ------------------------------------------------------------

def test_the_clear_fraction_is_the_part_of_the_half_sphere_left_open():
    """TiCl on one hydroxyl, an argon straight above: the Cl must keep out of a cap."""
    slab, above = hydroxyls(1, 25.0), 4.2
    arm = 2.17
    top = slab.positions[1, 2] + contact_distance("O", "Ti") + above
    slab += Atoms("Ar", [[*slab.positions[1, :2], top]])
    least = contact_distance("Cl", "Ar")
    assert above > contact_distance("Ti", "Ar")
    open_part = (arm**2 + above**2 - least**2) / (2 * arm * above)
    assert 0.5 < open_part < 0.9
    report = evaluate_precursor_blocking(
        slab, _groups(slab), Atoms("TiCl", [[0, 0, 0], [arm, 0, 0]]), orientation_tries=20000)
    status, = report.per_site_status
    assert status.accessible and status.clear_fraction == pytest.approx(open_part, abs=0.015)
    slab.positions[-1, 2] = top - above + contact_distance("Ti", "Ar") - 0.05
    report = evaluate_precursor_blocking(slab, _groups(slab), titanium_chloride())
    assert report.sterically_blocked_sites == 1 and report.blocking_efficiency == 1.0


def test_a_neighbor_blocks_as_far_as_it_reaches():
    """A bare atom as the precursor, one argon beside each of two sites: the distance
    alone decides."""
    slab = hydroxyls(1, 25.0)
    height = contact_distance("O", "Zr")
    least = contact_distance("Zr", "Ar")
    for aside, reached in ((least - 0.02, False), (least + 0.02, True)):
        there = slab + Atoms("Ar", [slab.positions[1] + [aside, 0, height]])
        report = evaluate_precursor_blocking(there, _groups(slab), Atoms("Zr"))
        assert [s.accessible for s in report.per_site_status] == [reached]


def test_blocking_grows_with_the_inhibitor_and_the_counts_add_up():
    slab = hydroxyls(5, 4.8)
    order = np.random.default_rng(3).permutation(25)
    found, taken = [], []
    for n in (0, 4, 9, 25):
        atoms = covered(slab, order[:n]) if n else slab
        free = _groups(atoms)
        report = evaluate_precursor_blocking(atoms, free, titanium_chloride())
        assert report.total_sites == 25 == report.occupied_by_inhibitor + report.unreacted_sites
        assert report.unreacted_sites == len(free) == len(report.per_site_status)
        assert (report.accessible_sites + report.sterically_blocked_sites
                == report.unreacted_sites)
        assert report.accessible_density_nm2 == pytest.approx(report.accessible_sites / 5.76)
        assert report.blocking_efficiency == pytest.approx(1 - report.accessible_sites / 25)
        found.append(report.blocking_efficiency)
        taken.append(report.occupied_by_inhibitor)
    assert found[0] == 0.0 and found == sorted(set(found)) and taken == sorted(set(taken))
    assert found[1] > taken[1] / 25                   # more than the sites it holds
    roles = read_roles(atoms)
    assert validate_roles(roles, len(atoms), molecule_bonds(atoms)).ok
    given = evaluate_precursor_blocking(atoms, free, titanium_chloride(), occupied=30)
    assert given.total_sites == 30 + len(free)


def test_what_was_put_down_keeps_its_distance():
    """The poses called clear, looked at one pair at a time."""
    atoms = covered(hydroxyls(4, 4.6, jitter_A=0.4), range(16))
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


def test_the_same_however_the_cell_is_drawn():
    cell = np.array([[20.0, 0, 0], [7.0, 19.0, 0], [0, 0, 30.0]])
    slab = hydroxyls(4, cell=cell, jitter_A=0.7, seed=2)
    other = slab.copy()
    other.set_cell(np.array([[1, 0, 0], [3, 1, 0], [0, 0, 1]]) @ cell)
    a, b = (covered(s, range(0, 16, 2)) for s in (slab, other))
    assert np.allclose(a.positions, b.positions)
    one, two = (evaluate_precursor_blocking(s, _groups(s), titanium_chloride(), seed=5)
                for s in (a, b))
    assert [(s.accessible, s.clear_fraction) for s in one.per_site_status] == [
        (s.accessible, s.clear_fraction) for s in two.per_site_status]
    assert 0 < one.accessible_sites < 16


def test_a_covered_surface_goes_into_a_network():
    """The silanols under the methyls are found, and the inhibitor is left alone."""
    from srxnkit.networks import half_reaction_network
    atoms = covered(hydroxyls(3, 5.0), [0, 4])
    network = half_reaction_network(atoms, titanium_chloride(), max_depth=2)
    assert {"molecular_adsorption", "ligand_exchange"} <= {e.family for e in network.edges}
    inhibitor, before = read_roles(atoms).of(AtomRole.INHIBITOR), \
        network.states[network.root].bonds
    assert inhibitor and not any(
        inhibitor & set(bond) for s in network.states.values() for bond in s.bonds ^ before)


def test_the_hollows_of_a_metal_are_sites_as_well():
    slab = fcc111("Cu", (3, 3, 2), vacuum=8.0)
    hollows = [s for s in slab_sites(slab)[1] if s.kind == "hollow"]
    report = evaluate_precursor_blocking(slab, hollows, Atoms("TiCl", [[0, 0, 0], [2.17, 0, 0]]))
    assert report.total_sites == len(hollows) == report.accessible_sites == 18
    # four chlorines around the metal: some always point down
    whole = evaluate_precursor_blocking(slab, hollows, titanium_chloride())
    assert whole.accessible_sites == 0


def test_few_orientations_are_said_and_wrong_input_is_refused():
    slab = hydroxyls(2)
    groups = _groups(slab)
    one = evaluate_precursor_blocking(slab, groups, titanium_chloride(), orientation_tries=1)
    assert [v.severity.name for v in one.verdicts.verdicts] == ["WARN"]
    many = evaluate_precursor_blocking(slab, groups, titanium_chloride())
    assert [v.severity.name for v in many.verdicts.verdicts] == ["PASS"]
    with pytest.raises(ValueError, match="no metal"):
        evaluate_precursor_blocking(slab, groups, Atoms("OH2", [[0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    by_oxygen = evaluate_precursor_blocking(
        slab, groups, Atoms("OH2", [[0, 0, 0], [0.8, 0, 0.6], [-0.8, 0, 0.6]]), binding_atom=0)
    assert by_oxygen.accessible_sites == 4
    with pytest.raises(ValueError, match="no sites"):
        evaluate_precursor_blocking(attach_roles(slab, None) or slab, [], titanium_chloride())
    for wrong in (dict(orientation_tries=0), dict(contact_scale=-1.0), dict(max_tilt_deg=-1.0)):
        with pytest.raises(ValueError):
            evaluate_precursor_blocking(slab, groups, titanium_chloride(), **wrong)
    dimer = Atoms("Al2C", [[0, 0, 0], [8, 0, 0], [9.9, 0, 0]])     # the one with a bond binds
    assert evaluate_precursor_blocking(slab, groups, dimer).total_sites == 4
    assert math.isfinite(many.accessible_density_nm2) and isinstance(groups[0], ReactiveGroup)
