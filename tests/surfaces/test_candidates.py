"""Adsorption candidates before relaxation, checked against the site symmetry
and the starts studies of H2 on metals use.

* H2 side-on on fcc(111): four orbits; on each, flat along the directions to
  the nearest sites and upright -- the starts named t2b, t2h, b2t, b2h, h2t,
  h2b -- and nothing off those directions;
* on bcc(110) the close-packed rows at 54.74 degrees to [001] are among them,
  so the short bridge has its b2t and b2h;
* the multiplicities lose nothing and count nothing twice: on every site
  each placement the starts reach is an image of one candidate, and the
  images are distinct, for any molecule;
* the files and pictures are written.
"""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import bcc110, fcc111, molecule

from srxnkit.surfaces import (
    adsorption_candidates,
    plot_candidates,
    plot_sites,
    write_candidates,
)
from srxnkit.surfaces.orientations import same_arrangement
from srxnkit.surfaces.starts import enumerate_starts


class _Identity:
    rotation = np.eye(3)
    translation = np.zeros(3)


def _h2():
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])


def test_h2_on_fcc111_gives_the_literature_starts_and_nothing_else():
    result = adsorption_candidates(fcc111("Cu", size=(3, 3, 4), vacuum=8.0), _h2(),
                                   binding=(0, 1), height_A=2.0)
    assert len(result.representatives) == 4
    assert (result.n_tried, len(result.candidates), result.arrangements) == (88, 13, 324)
    by_site = {}
    for c in result.candidates:
        by_site.setdefault(c.site.label, set()).add(c.name)
    assert by_site["top1"] == {"t2b", "t2h", "t-upright"}
    assert by_site["bridge2"] == {"b2b", "b2t", "b2h", "b-upright"}
    for hollow in ("hollow3-L1", "hollow3-L2"):
        assert by_site[hollow] == {"h2h", "h2b-t", "h-upright"}
    # every flat start lies along a direction of the hexagonal net: 30 degree multiples
    assert all(c.axis_deg is None or c.axis_deg % 30.0 < 1e-6 for c in result.candidates)
    top = next(c for c in result.candidates if c.name == "t2b")
    assert (top.site_multiplicity, top.orientation_multiplicity) == (9, 3)


def test_h2_on_bcc110_lies_along_the_close_packed_rows():
    result = adsorption_candidates(bcc110("Fe", size=(3, 3, 4), vacuum=8.0), _h2(),
                                   binding=(0, 1), height_A=2.0)
    assert (len(result.candidates), result.arrangements) == (18, 306)
    short = [c for c in result.candidates if c.site.label == "bridge2-2.49A"]
    assert {"b2t", "b2h"} <= {c.name for c in short}
    rows = np.degrees(np.arctan(np.sqrt(2.0)))          # 54.74
    assert any(c.axis_deg is not None and abs(c.axis_deg - rows) < 0.05
               for c in result.candidates)


@pytest.mark.parametrize("make, name, binding, height", [
    (lambda: fcc111("Cu", size=(3, 3, 3), vacuum=8.0), "NH3", 0, "bonded"),
    (lambda: bcc110("Fe", size=(3, 3, 3), vacuum=8.0), "H2", (0, 1), 2.0),
])
def test_the_images_of_the_candidates_cover_every_placement_once(make, name, binding,
                                                                  height):
    slab = make()
    gas = _h2() if name == "H2" else molecule(name)
    result = adsorption_candidates(slab, gas, binding=binding, height_A=height)
    n = len(gas)
    choices = [binding]
    every, _ = enumerate_starts(slab, result.representatives, [_Identity()],
                                [(0, gas)], choices, tilts_deg=(0.0, 90.0),
                                azimuth_step_deg="sites", height_A=height,
                                every_site=result.every_site)
    identity = [np.eye(3)]
    for site in result.representatives:
        symbols = gas.get_chemical_symbols()
        reached = []
        for start in every:
            if start["site"] is not site:
                continue
            x = start["structure"].positions[-n:] - site.position
            if not any(same_arrangement(y, x, symbols, identity) for y in reached):
                reached.append(x)
        images = [y for c in result.on(site) for y in c.images]
        # every placement reached is the image of a candidate ...
        assert all(any(same_arrangement(y, x, symbols, identity) for y in images)
                   for x in reached), site.label
        # ... and no arrangement is counted twice
        for i, y in enumerate(images):
            assert not any(same_arrangement(z, y, symbols, identity)
                           for z in images[:i]), site.label


def test_candidates_are_written_and_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    from ase.io import read
    result = adsorption_candidates(fcc111("Cu", size=(2, 2, 3), vacuum=8.0), _h2(),
                                   binding=(0, 1), height_A=2.0)
    paths = write_candidates(result, tmp_path, {"top1": "top"})
    frames = read(paths["frames"], index=":")
    assert len(frames) == len(result.candidates)
    assert len(list(paths["candidates"].glob("*.extxyz"))) == len(result.candidates)
    assert sum(f.info["multiplicity"] for f in frames) == result.arrangements
    assert read(paths["slab"]).get_chemical_formula() == "Cu12"
    plot_sites(result, tmp_path / "sites.png", {"top1": "top"}, "Cu(111)")
    plot_candidates(result, tmp_path / "candidates.png", scale=3.0)
    assert (tmp_path / "sites.png").stat().st_size > 0
    assert (tmp_path / "candidates.png").stat().st_size > 0


def test_a_group_needs_a_height():
    with pytest.raises(ValueError, match="height_A"):
        adsorption_candidates(fcc111("Cu", size=(2, 2, 3), vacuum=8.0), _h2(),
                              binding=(0, 1))


def _hydroxylated(size=(2, 2, 3)):
    """Cu(111) with an upright O-H on every top site: silanol-like groups of
    C3v symmetry, cheap to build."""
    slab = fcc111("Cu", size=size, vacuum=8.0)
    top = slab.positions[:, 2].max()
    outer = [a.position.copy() for a in slab if a.position[2] > top - 0.1]
    for p in outer:
        slab += Atoms("OH", positions=[p + [0, 0, 1.9], p + [0, 0, 2.87]])
    return slab


def test_a_molecule_accepts_a_hydrogen_bond_from_a_surface_group():
    from srxnkit.surfaces.placement import HYDROGEN_BOND_A
    slab = _hydroxylated()
    nh3 = molecule("NH3")
    result = adsorption_candidates(slab, nh3, binding=0, kinds=("group",),
                                   tilts_deg=(0.0,), azimuth_step_deg=30.0)
    assert len(result.representatives) == 1 and len(result.every_site) == 4
    site = result.representatives[0]
    assert site.kind == "group" and np.allclose(site.direction, [0, 0, 1])
    for c in result.candidates:
        n = c.structure.positions[len(slab)]
        assert np.isclose(np.linalg.norm(n - site.position), HYDROGEN_BOND_A)
        assert np.allclose((n - site.position)[:2], 0.0, atol=1e-9)   # on the O-H line
    # NH3 upright on a C3v group, turned in 30 degree steps: its 12 turns are
    # 4 arrangements (a 3-fold molecule), which the site's mirrors pair
    assert result.n_tried == 12
    images = sum(c.orientation_multiplicity for c in result.candidates)
    assert images == 4
    assert result.arrangements == 4 * images
    with pytest.raises(ValueError, match="bond_length_A"):
        adsorption_candidates(slab, nh3, binding=0, kinds=("group",), groups="Cu-O")


def test_one_panel_per_candidate_on_a_slab_of_several_elements(tmp_path):
    pytest.importorskip("matplotlib")
    result = adsorption_candidates(_hydroxylated(), molecule("NH3"), binding=0,
                                   kinds=("group",), azimuth_step_deg=60.0)
    plot_sites(result, tmp_path / "sites.png")
    plot_candidates(result, tmp_path / "each.png", per="candidate")
    assert (tmp_path / "each.png").stat().st_size > 0
    with pytest.raises(ValueError, match="per="):
        plot_candidates(result, tmp_path / "x.png", per="atom")


def test_a_chiral_molecule_and_its_mirror_image_are_told_apart():
    from srxnkit.surfaces.orientations import mirror_image
    x = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-0.36, 1.32, 0.0],
                  [-0.6, -0.8, 1.5], [-0.6, -0.8, -1.7]])      # C, H, F, Cl, Br
    symbols = ["C", "H", "F", "Cl", "Br"]
    mirrored = x * [1.0, -1.0, 1.0]
    turned = mirrored @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T + 3.0
    assert mirror_image(x, turned, symbols)
    assert not mirror_image(x, x + 1.0, symbols)        # chiral: not its own mirror


def test_a_planar_binding_atom_lies_flat_with_its_lone_pair_at_the_site():
    """BF3 put down by B: the p orbital, the normal of the F3 plane, along
    the site's direction, so the F atoms lie level with B."""
    from srxnkit.surfaces import place_molecule
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    bf3 = molecule("BF3")
    bf3.rotate(60, "x")                    # not handed over lying in the xy plane
    placed = place_molecule(slab, bf3, {"position": slab.positions[-1] + [0, 0, 2.0],
                                        "kind": "top"}, binding=0)
    z = placed.positions[len(slab):, 2]
    assert np.allclose(z, z[0], atol=1e-6)


@pytest.mark.slow
def test_structures_are_drawn_a_panel_each(tmp_path):
    pytest.importorskip("matplotlib")
    from srxnkit.surfaces import (
        dissociated_candidates,
        plot_structures,
        write_candidates,
    )
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    result = dissociated_candidates(slab, ("H", "H"), min_distance_A=1.48,
                                    max_distance_A=3.0)
    paths = write_candidates(result, tmp_path)
    assert "symmetry-distinct" in paths["table"].read_text(encoding="utf-8")
    n = len(slab)
    out = plot_structures([c.structure for c in result.candidates],
                          [[n, n + 1]] * len(result.candidates), tmp_path / "pairs.png",
                          [c.name for c in result.candidates], "pairs")
    assert out.stat().st_size > 0


def test_candidates_relax_to_minima_that_are_read_back_and_merged(tmp_path):
    """EMT, a toy here: two split-H starts on Cu(111) relaxed, verified, named
    by the sites they ended on, merged when one minimum; a second call reads
    them back without a calculator."""
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.surfaces import dissociated_candidates, relax_candidates, write_relaxed
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    result = dissociated_candidates(slab, ("H", "H"), min_distance_A=1.48,
                                    max_distance_A=3.0)
    records = relax_candidates(result, EMT(), tmp_path, indices={0, 1})
    assert [r.index for r in records] == [0, 1]
    for r in records:
        assert r.is_minimum and r.pieces == ("H", "H")
        assert all(s.startswith("hollow") for s in r.end_sites)
    again = relax_candidates(result, None, tmp_path, indices={0, 1})
    assert [r.energy_eV for r in again] == [r.energy_eV for r in records]
    table = write_relaxed(again, tmp_path / "chapter.md", "toy").read_text(encoding="utf-8")
    assert "distinct minima" in table


def test_the_smallest_slab_within_the_tolerance_of_every_larger_one_is_taken(tmp_path):
    from srxnkit.surfaces.slab_size import (
        SizePoint,
        smallest_converged,
        wide_enough,
        write_size_scan,
    )

    def point(n, e, length=7.7, atoms=None):
        return SizePoint(n, (3, 3), atoms or 9 * n, e, 0.1 * n, 100, length)
    # 4 layers is within 20 meV of 5, 6 and 7; 3 is not
    thick = [point(3, -0.30), point(4, -0.25), point(5, -0.26), point(6, -0.255),
             point(7, -0.252)]
    assert smallest_converged(thick, lambda p: p.layers, 0.02).layers == 4
    # a drift that keeps going is never converged
    drift = [point(n, -0.03 * n) for n in (3, 4, 5, 6)]
    assert smallest_converged(drift, lambda p: p.layers, 0.02) is None
    assert smallest_converged(thick[:2], lambda p: p.layers, 0.02) is None
    lateral = [point(4, e, length, atoms) for e, length, atoms in
               ((-0.20, 5.1, 16), (-0.25, 7.7, 36), (-0.255, 10.2, 64),
                (-0.256, 12.8, 100))]
    probe = smallest_converged(lateral, lambda p: p.image_distance_A, 0.02)
    assert probe.image_distance_A == 7.7
    assert wide_enough(lateral, probe, 3.0).image_distance_A == 12.8
    chosen = write_size_scan(thick, lateral, tmp_path / "chapter.md", tolerance_eV=0.02,
                             title="toy", cutoff_A=6.0, gap_A=15.0, extent_A=3.0)
    assert chosen[0].layers == 4 and chosen[1].image_distance_A == 12.8
    text = (tmp_path / "chapter.md").read_text(encoding="utf-8")
    assert "no neighbor across it" in text and "probe converged" in text


def test_an_adsorbate_is_carried_to_a_wider_thicker_scaled_cell_at_its_site():
    from ase import Atoms
    from ase.build import fcc111

    from srxnkit.surfaces import carry_adsorbate

    small = fcc111("Cu", (3, 3, 3), a=3.6, vacuum=8.0)
    top = small.positions[:, 2].max()
    adsorbed = small.copy() + Atoms("H2", positions=[(1.0, 0.5, top + 1.0),
                                                     (3.5, 1.0, top + 1.2)])
    wide = fcc111("Cu", (5, 5, 4), a=3.6 * 1.01, vacuum=8.0)
    out = carry_adsorbate(adsorbed, len(small), wide, scale=1.01)
    assert len(out) == len(wide) + 2
    h = out.positions[len(wide):]
    # the same site: the same place relative to a top-layer atom
    def first_on_top(atoms):
        return atoms.positions[np.argmax(atoms.positions[:, 2] > atoms.positions[:, 2].max() - 0.1)]
    assert np.allclose(h[:, :2] - first_on_top(wide)[:2],
                       1.01 * (np.array([[1.0, 0.5], [3.5, 1.0]]) - first_on_top(small)[:2]))
    assert np.allclose(h[:, 2] - wide.positions[:, 2].max(), [1.01, 1.212])


def test_a_stretched_molecule_is_whole_a_split_one_in_pieces_across_the_cell_edge():
    from srxnkit.surfaces.relaxation import _pieces

    cell = np.diag([5.0, 5.0, 20.0])
    pbc = (True, True, False)
    # the gas bond on 7net-omni (0.752 A) and an elongated dihydrogen (0.95 A)
    for d in (0.752, 0.95):
        assert _pieces(["H", "H"], [(1, 1, 5), (1 + d, 1, 5)], cell, pbc) == (("H2",), ())
    # whole across the cell's edge, by its periodic image
    assert _pieces(["H", "H"], [(0.2, 1, 5), (4.6, 1, 5)], cell, pbc)[0] == ("H2",)
    pieces, apart = _pieces(["H", "H"], [(0.5, 1, 5), (3.0, 1, 5)], cell, pbc)
    assert pieces == ("H", "H") and np.allclose(apart, [2.5])


@pytest.mark.parametrize("surface, metal", [(fcc111, "Cu"), (bcc110, "W")])
def test_the_candidates_do_not_depend_on_the_size_of_the_cell(surface, metal):
    """In a small cell several images of one site are equally near, and in a
    skewed one the rounded image is not always the nearest."""
    def found(size):
        result = adsorption_candidates(surface(metal, size=(size, size, 3), vacuum=8.0),
                                       _h2(), binding=(0, 1), height_A=2.0)
        # a name's angle depends on which site of the orbit stands for it
        return (sorted(c.name.removesuffix("deg").rstrip("0123456789").rstrip("-")
                       for c in result.candidates), result.arrangements / size ** 2)
    large = found(3)
    assert found(1) == large
    assert found(2) == large


def test_states_that_share_sites_and_energy_are_one_only_if_they_lie_on_each_other(tmp_path):
    """CO flat over an fcc and an hcp hollow of Pt(111), and the other way
    round: the same sites and, set by hand, the same energy.  A copy one
    lattice vector on, its mirror image and one with a soft tilt are the
    first again."""
    from ase.io import write

    from srxnkit.surfaces import adsorption_candidates, relax_candidates, slab_sites
    slab = fcc111("Pt", size=(3, 3, 3), a=3.94, vacuum=7.0)
    result = adsorption_candidates(slab, molecule("CO"))
    hollow = [s.position for s in slab_sites(slab)[0] if s.label.startswith("hollow")]
    a, b = (np.array([*p[:2], slab.positions[:, 2].max() + 1.6]) for p in hollow[:2])
    along = (b - a) / np.linalg.norm(b - a)
    middle, half = (a + b) / 2, 0.6 * along

    def flat(c, o):
        return slab + Atoms("CO", positions=[c, o])

    first = flat(middle - half, middle + half)
    moved = flat(*(middle + slab.cell[0] / 3 + s * half for s in (-1, 1)))
    tilted = flat(middle - half, middle + half + [0, 0, 0.1])
    turned = flat(middle + half, middle - half)
    for k, atoms in enumerate((first, moved, tilted, turned)):
        atoms.info = dict(energy_eV=-1.0, converged=True, force_calls=1,
                          escaped_saddles=0, imaginary_meV="none")
        write(tmp_path / f"{k:02d}_{result.candidates[k].name}.extxyz", atoms)

    def same(**settings):
        records = relax_candidates(result, None, tmp_path, indices=range(4), **settings)
        assert len({r.end_state for r in records}) == 1
        return [r.same_as for r in records]

    assert same() == [None, 0, 0, None]
    assert same(same_displacement_A=None) == [None, 0, 0, 0]
    assert same(same_displacement_A=0.05) == [None, 0, None, None]
