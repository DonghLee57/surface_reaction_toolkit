"""The room molecules take and places have, against closed formulas and a second method."""

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from silylated import ISOPROPYL, METHYL, branch, silyl_with, trimethylsilyl

from srxnkit.graphs.contacts import CONTACT_SCALE, contact_radius
from srxnkit.numerics import hemisphere_directions, rotation_about, union_of_disks
from srxnkit.surfaces import (
    Site,
    adsorption_footprint,
    approach_solid_angle,
    buried_volume,
    exposed_atoms,
    mean_projected_area,
    pairwise_exclusion_radius,
    site_spacing,
)
from srxnkit.surfaces.steric_fit import Body, Surroundings, random_turns

AMINE = ("N", [("C", [METHYL, "H", "H"]), METHYL])
TURN = rotation_about(np.array([0.36, -0.48, 0.8]), 1.234)


def lens(r, s, d):
    """The area two disks a distance ``d`` apart share."""
    if d >= r + s:
        return 0.0
    if d <= abs(r - s):
        return math.pi * min(r, s) ** 2
    a = math.acos((d * d + r * r - s * s) / (2 * d * r))
    b = math.acos((d * d + s * s - r * r) / (2 * d * s))
    return r * r * (a - math.sin(2 * a) / 2) + s * s * (b - math.sin(2 * b) / 2)


# ---- areas -----------------------------------------------------------------------------

def test_the_area_of_disks_is_exact():
    assert union_of_disks([[3, 4]], [2]).area == pytest.approx(4 * math.pi, rel=1e-12)
    for d in (0.0, 0.3, 0.5, 1.2, 2.2, 5.0):
        u = union_of_disks([[1, 1], [1 + d, 1]], [1.5, 1.0])
        assert u.area == pytest.approx(math.pi * 3.25 - lens(1.5, 1.0, d), rel=1e-12)
    # three around a hole, two equal ones at one place, one inside another
    ring = 2.0 * np.array([[math.cos(t), math.sin(t)] for t in np.arange(6) * math.pi / 3])
    u = union_of_disks(np.vstack([ring, ring[:1], ring[1:2]]), [1.1] * 7 + [0.5])
    assert u.area == pytest.approx(6 * (math.pi * 1.21 - lens(1.1, 1.1, 2.0)), rel=1e-12)
    assert np.allclose(u.centroid, 0.0) and u.second_moments[0, 1] == pytest.approx(0, abs=1e-12)
    disk = union_of_disks([[7, 7]], [2]).second_moments
    assert np.allclose(disk, np.eye(2))                                     # R^2/4
    with pytest.raises(ValueError):
        union_of_disks([[0, 0]], [0.0])


def test_directions_share_the_hemisphere_evenly():
    u = hemisphere_directions(500)
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0) and (u[:, 2] > 0).all()
    assert np.allclose(u.mean(axis=0), [0, 0, 0.5], atol=2e-3)
    assert np.allclose(np.einsum("ki,kj->ij", u, u) / 500, np.eye(3) / 3, atol=2e-3)


# ---- one atom, where everything is known --------------------------------------------------

@pytest.mark.parametrize("symbol", ["H", "Ar", "Zr"])
def test_an_atom_is_a_hard_disk_of_its_own_radius(symbol):
    atom, r0 = Atoms(symbol, [[3, 1, 2]]), CONTACT_SCALE * contact_radius(symbol)
    f = adsorption_footprint(atom)
    assert f.swept_radius_A == pytest.approx(r0) == f.area_equivalent_radius_A
    assert f.projected_area_A2 == pytest.approx(math.pi * r0**2, rel=1e-12)
    assert (f.height_A, f.aspect_ratio) == (pytest.approx(2 * r0), pytest.approx(1.0))
    p = pairwise_exclusion_radius(atom)
    assert p.min_clearance_distance_A == pytest.approx(2 * r0) == p.free_rotation_distance_A
    assert p.effective_radius_A == pytest.approx(r0, rel=1e-12)
    assert p.b2_A2 == pytest.approx(2 * math.pi * r0**2, rel=1e-12)
    assert set(p.clear_fractions[:-1]) == {0.0} and p.clear_fractions[-1] == 1.0
    assert p.verdicts.trusted and not p.verdicts.by_severity()
    assert mean_projected_area(atom, contact_scale=CONTACT_SCALE) == pytest.approx(
        math.pi * r0**2, rel=1e-12)


def test_two_different_atoms_and_one_higher_than_the_other():
    a, b = Atoms("H"), Atoms("Ar")
    ra, rb = (CONTACT_SCALE * contact_radius(s) for s in ("H", "Ar"))
    assert pairwise_exclusion_radius(a, b).effective_radius_A == pytest.approx((ra + rb) / 2)
    up = 1.3
    p = pairwise_exclusion_radius(a, b, height_offset_A=up)
    assert p.free_rotation_distance_A == pytest.approx(math.sqrt((ra + rb) ** 2 - up**2))
    over = pairwise_exclusion_radius(a, b, height_offset_A=ra + rb)
    assert over.effective_radius_A == over.free_rotation_distance_A == 0.0


# ---- bodies with a shape -----------------------------------------------------------------

def rod(length=3.0, step=0.05):
    """Hydrogens so close in a line that their outline is a stadium."""
    x = np.arange(0.0, length + step / 2, step)
    return Atoms(f"H{len(x)}", np.column_stack([x, 0 * x, 0 * x]))


def test_flat_rods_exclude_the_area_of_convex_bodies():
    """Two convex bodies at random angles in a plane exclude ``A1 + A2 + P1 P2 / 2 pi``,
    whatever point of them is taken as the anchor."""
    length, r = 3.0, CONTACT_SCALE * contact_radius("H")
    area, around = 2 * r * length + math.pi * r * r, 2 * length + 2 * math.pi * r
    exact = 0.5 * (2 * area + around**2 / (2 * math.pi))
    for binding in (0, 20):
        p = pairwise_exclusion_radius(rod(), binding_a=binding, axis_a=(0, 0, 1),
                                      max_tilt_deg=0.0, n_orientations=1000)
        error = 2 * p.verdicts.verdicts[0].value * exact
        assert abs(p.b2_A2 - exact) < 3.5 * error + 0.002 * exact
        assert error < 0.03 * exact
    f = adsorption_footprint(rod(), normal=(0, 0, 1))
    assert f.projected_area_A2 == pytest.approx(area, rel=1e-3)
    assert f.swept_radius_A == pytest.approx(length + r)
    # the second moments of a rectangle and two half disks
    long = (2 * r * length**3 / 12 + math.pi * r**4 / 4 + math.pi * r * r * length**2 / 4
            + 4 * r**3 * length / 3)
    short = length * (2 * r) ** 3 / 12 + math.pi * r**4 / 4
    assert f.aspect_ratio == pytest.approx(math.sqrt(long / short), rel=1e-3)


def test_the_profile_is_what_steric_fit_finds():
    """The same orientations looked at one distance at a time, by the other code."""
    a, b, n = trimethylsilyl(), silyl_with("Cl"), 60
    p = pairwise_exclusion_radius(a, b, binding_b=1, height_offset_A=0.7, n_orientations=n,
                                  n_distances=30, seed=3)
    bodies = Body.of(a), Body.of(b, 1)
    # the module turns each to its own azimuth first: over many turns that is the same
    rng = np.random.default_rng(8)
    first, second = (y.x @ random_turns(rng, 1500, 15.0).transpose(0, 2, 1) for y in bodies)
    fine = pairwise_exclusion_radius(a, b, binding_b=1, height_offset_A=0.7, seed=5,
                                     n_orientations=4000, n_distances=30)
    around = Surroundings(bodies[0].symbols, np.zeros((3, 3)), [False] * 3)
    stranger = np.full((1, len(a)), 9)
    for r, clear in list(zip(fine.distances_A, fine.clear_fractions))[12:29:4]:
        found = np.mean([around.fits(bodies[1], y[None], np.array([r, 0, 0.7]), x,
                                     np.ones(len(a), bool), stranger, CONTACT_SCALE)[0]
                         for x, y in zip(first, second)])
        assert abs(found - clear) < 4 * math.sqrt(0.25 / 1500 + 0.25 / 4000)
    assert 0.0 < p.min_clearance_distance_A <= p.free_rotation_distance_A
    assert np.isclose(p.distances_A[-1], p.free_rotation_distance_A)


def test_bulkier_species_have_larger_radii():
    species = [Atoms("H"), Atoms(*branch(METHYL)), trimethylsilyl()]
    radius = [pairwise_exclusion_radius(s).effective_radius_A for s in species]
    dipas = pairwise_exclusion_radius(Atoms(*branch(("Si", [("N", [ISOPROPYL] * 2), "H", "H"]))))
    temaz = pairwise_exclusion_radius(Atoms(*branch(("Zr", [AMINE] * 3))))
    assert radius[0] < radius[1] < radius[2] < min(dipas.effective_radius_A,
                                                   temaz.effective_radius_A)
    whole = silyl_with([ISOPROPYL] * 2)                   # Me3Si-N(iPr)2, on its silicon
    assert pairwise_exclusion_radius(whole, binding_a=1).effective_radius_A > radius[2]
    # beside the fragment too
    mixed = pairwise_exclusion_radius(trimethylsilyl(), whole, binding_b=1)
    assert mixed.effective_radius_A > radius[2]


def test_few_orientations_and_a_coarse_profile_are_warned_about():
    p = pairwise_exclusion_radius(trimethylsilyl(), n_orientations=4, n_distances=4)
    rough = {v.id for v in p.verdicts.by_severity()}
    assert "sterics.radial_grid" in rough and p.verdicts.trusted
    p = pairwise_exclusion_radius(rod(), axis_a=(0, 0, 1), n_orientations=20)
    assert "sterics.orientations" in {v.id for v in p.verdicts.by_severity()}


def test_the_mean_shadow_of_two_atoms():
    d, r = 2.0, contact_radius("Ar")
    t = (np.arange(4000) + 0.5) / 4000                    # cosine of the angle, uniform
    exact = np.mean([2 * math.pi * r * r - lens(r, r, d * math.sqrt(1 - c * c)) for c in t])
    assert mean_projected_area(Atoms("Ar2", [[0, 0, 0], [d, 0, 0]]),
                               n_directions=200) == pytest.approx(exact, rel=2e-3)


# ---- the room of a place -----------------------------------------------------------------

def test_an_empty_and_a_closed_place():
    alone = Atoms("Pt", [[1, 2, 3]])
    v, a = buried_volume(alone, 0, z_axis=(0, 0, 1)), approach_solid_angle(alone, 0)
    assert v.percent_buried == 0.0 and v.quadrants == (0.0,) * 4
    assert v.n_contributing_atoms == 0
    assert (a.open_fraction, a.min_clear_tilt_deg) == (1.0, 0.0)
    assert a.open_solid_angle_sr == pytest.approx(2 * math.pi)
    far = alone + Atoms("Ar", [[1, 2, 30.0]])
    assert buried_volume(far, 0).percent_buried == 0.0
    block = np.stack(np.meshgrid(*[np.arange(-4, 5.0)] * 3), -1).reshape(-1, 3)
    packed = Atoms(f"Ar{len(block)}", block)
    v, a = buried_volume(packed, [0, 0, 0]), approach_solid_angle(packed, [0, 0, 0])
    assert v.percent_buried == 100.0
    assert (a.open_fraction, a.open_solid_angle_sr, a.min_clear_tilt_deg) == (0.0, 0.0, None)


def test_a_sphere_fills_its_share():
    r, big = contact_radius("Ar"), 3.5
    for d in (0.8, 2.5, 3.5, 5.0):
        inside = (r / big) ** 3
        if d + r > big:
            inside = (big + r - d) ** 2 * (d * d + 2 * d * (r + big) - 3 * (r - big) ** 2) / (
                16 * d * big**3)
        v = buried_volume(Atoms("Ar", [[d / 3, -2 * d / 3, 2 * d / 3]]), [0, 0, 0])
        assert v.percent_buried == pytest.approx(100 * inside, abs=0.1)
        assert v.n_contributing_atoms == 1
    # wholly in the north-east quarter: that one has it all, four times over
    v = buried_volume(Atoms("H", [[1.5, 1.5, 0.3]]), [0, 0, 0], z_axis=(0, 0, 1))
    assert v.quadrants == pytest.approx((4 * v.percent_buried, 0, 0, 0), rel=1e-2)
    v = buried_volume(Atoms("H", [[1.5, 1.5, 0.3]]), [0, 0, 0], z_axis=(0, 0, 1), x_axis=(0, 1, 0))
    assert v.quadrants[3] > 0 == v.quadrants[0]
    assert buried_volume(Atoms("H", [[1, 0, 0]]), [0, 0, 0], exclude=[0]).percent_buried == 0


@pytest.mark.parametrize("tilt", [0.0, 25.0])
def test_a_sphere_in_the_way_closes_its_cap(tilt):
    d, probe = 5.0, 0.5
    r = CONTACT_SCALE * contact_radius("Ar") + probe
    t = math.radians(tilt)
    at = [d * math.sin(t), 0, d * math.cos(t)]
    a = approach_solid_angle(Atoms("Ar", [at]), [0, 0, 0], probe_radius_A=probe, n_rays=4000)
    cap = 2 * math.pi * (1 - math.sqrt(1 - (r / d) ** 2))
    assert a.open_solid_angle_sr == pytest.approx(2 * math.pi - cap, abs=0.01)
    half = math.degrees(math.asin(r / d))
    assert a.min_clear_tilt_deg == pytest.approx(half if tilt == 0 else max(half - tilt, 0), abs=1.5)


def test_the_surface_a_site_is_on_closes_nothing():
    slab = fcc111("Pt", (4, 4, 3), vacuum=8.0)
    top = int(slab.positions[:, 2].argmax())
    assert approach_solid_angle(slab, top).open_fraction == 1.0
    beside = slab + Atoms(trimethylsilyl().symbols,
                          trimethylsilyl().positions + slab.positions[top] + [3.5, 0, 2.2])
    a = approach_solid_angle(beside, top)
    assert 0 < a.open_fraction < 1
    assert approach_solid_angle(beside, top, exclude=range(48, 61)).open_fraction == 1.0
    assert approach_solid_angle(beside, top, reach_A=1.5).open_fraction == 1.0
    # a record of the place where the ball rests is the same
    rests = CONTACT_SCALE * contact_radius("Pt") + 1.5
    site = Site(slab.positions[top] + [0, 0, rests], "top", "top")
    assert approach_solid_angle(beside, site) == a


# ---- sites -------------------------------------------------------------------------------

def test_the_spacing_of_a_square_lattice_whatever_its_cell():
    a = 3.04                              # no shell of neighbors on the edge of a bin
    cell = np.diag([a, a, 20.0])
    g = site_spacing([[0.4, 0.2, 5.0]], cell, r_max_A=10.0, n_bins=100)
    assert g.density_nm2 == pytest.approx(100 / a**2) and g.nearest_A == pytest.approx((a,))
    r, edges = np.array(g.distances_A), np.linspace(0, 10, 101)
    around = np.array(g.pair_correlation) * math.pi * np.diff(edges**2) / a**2
    assert [around[r < x].sum() for x in (2.9, 3.2, 4.5, 6.2)] == pytest.approx([0, 4, 8, 12])
    k = np.stack(np.meshgrid([0, 1], [0, 1]), -1).reshape(-1, 2)
    many = np.column_stack([k * a, [5.0, 5.5, 5.0, 4.8]])       # heights do not count
    skewed = np.array([[2 * a, 0, 0], [6 * a, 2 * a, 0], [0, 0, 20.0]])
    for x, c in ((many, np.diag([2 * a, 2 * a, 20])), (many[::-1] @ TURN.T, skewed @ TURN.T)):
        other = site_spacing(x, c, r_max_A=10.0, n_bins=100)
        assert np.allclose(other.nearest_A, a)
        assert np.allclose(other.pair_correlation, g.pair_correlation)


def test_atoms_under_others_are_not_exposed():
    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    assert exposed_atoms(slab, contact_scale=0.99).tolist() == list(range(8, 12))
    covered = slab + Atoms("Ar", [slab.positions[8] + [0.2, 0, 2.5]])
    assert exposed_atoms(covered).tolist() == [9, 10, 11, 12]
    assert exposed_atoms(covered, range(12)).tolist() == [8, 9, 10, 11]
    moved = covered.copy()
    moved.set_cell(covered.cell[:] @ np.eye(3) + [[0, 0, 0], 2 * covered.cell[0], [0, 0, 0]])
    moved.positions += 3 * covered.cell[0]
    moved.wrap()
    assert exposed_atoms(moved).tolist() == [9, 10, 11, 12]
    assert not len(exposed_atoms(slab, []))


# ---- one answer for one structure ----------------------------------------------------------

def _numbers(result):
    return [np.asarray(v, float) for k, v in vars(result).items()
            if k != "verdicts" and v is not None]


def _same(a, b):
    assert all(np.allclose(p, q, rtol=1e-7, atol=1e-7)
               for p, q in zip(_numbers(a), _numbers(b), strict=True))


@pytest.mark.parametrize("seed", range(3))
def test_turning_moving_and_renumbering_a_molecule_change_nothing(seed):
    rng = np.random.default_rng(seed)
    molecule = Atoms(*branch(("Si", [("N", [ISOPROPYL, METHYL]), "H", METHYL])))
    order = rng.permutation(len(molecule))
    turn = rotation_about(rng.normal(size=3), rng.uniform(0, 6)) if seed else TURN
    other = molecule[order]
    other.positions = other.positions @ turn.T + rng.normal(size=3) * 10
    at = int(np.flatnonzero(order == 0)[0])
    normal = np.array([0.1, 0.2, 1.0])
    _same(adsorption_footprint(molecule), adsorption_footprint(other, at))
    _same(adsorption_footprint(molecule, normal=normal),
          adsorption_footprint(other, at, normal=turn @ normal))
    settings = dict(n_orientations=200, n_distances=20)
    _same(pairwise_exclusion_radius(molecule, **settings),
          pairwise_exclusion_radius(other, binding_a=at, **settings))
    assert mean_projected_area(molecule, n_directions=8) == pytest.approx(
        mean_projected_area(other, n_directions=8), rel=1e-9)
    # cut by the boundary of a skewed cell
    cell = np.array([[14.0, 0, 0], [9.0, 13.0, 0], [3.0, 2.0, 15.0]])
    other.set_cell(cell)
    other.pbc = True
    other.wrap()
    assert np.ptp(other.positions, axis=0).max() > np.ptp(molecule.positions, axis=0).max()
    _same(adsorption_footprint(molecule), adsorption_footprint(other, at))


def test_a_place_on_a_slab_is_the_same_in_every_cell_and_frame():
    slab = fcc111("Pt", (3, 3, 2), vacuum=8.0)
    top = 9
    near = trimethylsilyl()
    near.positions += slab.positions[top] + [4.0, 1.0, 2.2]
    whole = slab + near
    whole.pbc = (True, True, False)
    order = np.random.default_rng(4).permutation(len(whole))
    other = whole[order]
    cell = whole.cell[:].copy()
    cell[1] += 2 * cell[0]                                # the same lattice, skewed
    other.positions += 1.3
    other.set_cell(cell)
    other.wrap()
    other.set_cell(cell @ TURN.T)
    other.positions = other.positions @ TURN.T
    at, up = int(np.flatnonzero(order == top)[0]), TURN @ [0, 0, 1.0]
    first = buried_volume(whole, top, z_axis=(0, 0, 1), grid_spacing_A=0.2)
    _same(first, buried_volume(other, at, z_axis=up, x_axis=TURN @ [1.0, 0, 0],
                               grid_spacing_A=0.2))
    assert 0 < first.percent_buried < 100 and len(set(first.quadrants)) == 4
    first = approach_solid_angle(whole, top)
    _same(first, approach_solid_angle(other, at, normal=up))
    assert 0 < first.open_fraction < 1


@pytest.mark.parametrize("wrong", [
    lambda a: buried_volume(a, 7), lambda a: buried_volume(a, 0, radius_A=0.0),
    lambda a: buried_volume(a, 0, grid_spacing_A=2.0), lambda a: buried_volume(a, 0, exclude=[9]),
    lambda a: buried_volume(a, 0, x_axis=(1, 0, 0)), lambda a: buried_volume(a, [0, 0, np.nan]),
    lambda a: approach_solid_angle(a, 0, n_rays=0), lambda a: approach_solid_angle(a, 0, reach_A=-1),
    lambda a: pairwise_exclusion_radius(a, contact_scale=0.0),
    lambda a: pairwise_exclusion_radius(a, n_distances=1),
    lambda a: pairwise_exclusion_radius(a, max_tilt_deg=-1.0),
    lambda a: adsorption_footprint(a, binding=5), lambda a: site_spacing([[0, 0, 0]], np.zeros((3, 3)))])
def test_input_that_makes_no_sense_is_refused(wrong):
    with pytest.raises(ValueError):
        wrong(Atoms("CO", [[0, 0, 0], [0, 0, 1.13]]))
