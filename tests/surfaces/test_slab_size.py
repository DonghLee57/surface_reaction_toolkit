"""How large a slab has to be: the choice on numbers made up for it, and one
scan with EMT."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import (
    carry_adsorbate,
    scan_slab_size,
    smallest_converged,
    vacuum_gap,
)
from srxnkit.surfaces.slab_size import SizePoint, wide_enough, write_size_scan


def _points(energies, *, by="layers"):
    return [SizePoint(k + 3 if by == "layers" else 4, (2, 2) if by == "layers" else (k + 2,) * 2,
                      10 * (k + 1), e, 0.1 * (k + 1), 20,
                      5.0 if by == "layers" else 2.5 * (k + 2))
            for k, e in enumerate(energies)]


def layers(point):
    return point.layers


def test_the_smallest_size_within_the_tolerance_of_every_larger_one():
    # the second agrees with the third by chance, not with the fourth
    points = _points([-1.0, -1.20, -1.21, -1.30, -1.305])
    assert smallest_converged(points, layers, 0.02).layers == 6
    assert smallest_converged(points, layers, 0.12).layers == 4
    assert smallest_converged(_points([-1.0, -1.2, -1.4]), layers, 0.02) is None
    assert smallest_converged(points[:2], layers, 1.0) is None      # too few to tell


def test_a_wide_adsorbate_needs_a_wider_cell():
    cells = _points([-1.0, -1.0, -1.0], by="cell")                  # 5, 7.5 and 10 A
    assert wide_enough(cells, cells[0], 2.0).size == (3, 3)
    assert wide_enough(cells, cells[0], 9.0) is None


def test_the_choice_is_written_with_its_reasons(tmp_path):
    thickness, cells = _points([-1.0, -1.2, -1.201]), _points([-1.0, -1.0, -1.0], by="cell")
    chosen = write_size_scan(thickness, cells, tmp_path / "size.md", tolerance_eV=0.01,
                             title="H on Cu", cutoff_A=5.0, gap_A=12.0, extent_A=2.0,
                             force_calls_per_candidate=100, n_candidates=36,
                             current=cells[0].label)
    assert [c.label for c in chosen] == ["2x2x4", "3x3x4"]
    text = (tmp_path / "size.md").read_text(encoding="utf-8")
    assert "no neighbor across it" in text and "probe converged, current" in text
    assert "= 0.2 h" in text                                        # 36 x 100 x 0.2 s
    none = write_size_scan(_points([0.0, 1.0, 2.0]), cells, tmp_path / "none.md",
                           tolerance_eV=0.01, title="", cutoff_A=5.0, gap_A=4.0,
                           extent_A=50.0)
    assert none == (None, None)
    text = (tmp_path / "none.md").read_text(encoding="utf-8")
    assert "widen the vacuum" in text and "scan further" in text
    assert "wider than any cell tried" in text


def _slab(n_layers, size):
    slab = fcc100("Cu", (*size, n_layers), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < slab.positions[:, 2].max() - 0.1))
    return slab


def _with_oxygen(slab):
    out = slab.copy()
    add_adsorbate(out, "O", 1.0, "hollow")
    return out


def test_an_adsorption_energy_is_scanned_over_the_cell(tmp_path):
    points = scan_slab_size(_slab, _with_oxygen, EMT(), 0.0, layers=[2],
                            sizes=[(1, 1), (2, 2)], settings=FollowingSettings(fmax=0.05),
                            directory=tmp_path)
    side = 3.61 / np.sqrt(2)
    assert [p.image_distance_A for p in points] == pytest.approx([side, 2 * side])
    assert [p.n_atoms for p in points] == [3, 9] and points[0].label == "1x1x2"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1x1x2.extxyz", "2x2x2.extxyz"]
    assert abs(points[0].adsorption_eV - points[1].adsorption_eV) > 0.01


def test_an_adsorbate_is_carried_to_a_wider_and_a_strained_slab():
    small = _with_oxygen(_slab(2, (2, 2)))
    wide = carry_adsorbate(small, 8, _slab(3, (3, 3)))
    assert len(wide) == 28 and wide[-1].symbol == "O"
    height = wide.positions[-1, 2] - wide.positions[:-1, 2].max()
    assert height == pytest.approx(small.positions[-1, 2] - small.positions[:-1, 2].max())
    strained = carry_adsorbate(small, 8, _slab(3, (3, 3)), scale=1.1)
    assert (strained.positions[-1, 2] - strained.positions[:-1, 2].max()
            == pytest.approx(1.1 * height))
    assert vacuum_gap(_slab(2, (1, 1))) == pytest.approx(12.0)


def test_the_image_distance_of_a_skewed_cell():
    """The same (1x1) cell given by a1 and a2 + 3 a1."""
    def skewed(n_layers, size):
        slab = _slab(n_layers, size)
        slab.set_cell(np.array([[1, 0, 0], [3, 1, 0], [0, 0, 1]]) @ slab.cell[:])
        return slab
    (point,) = scan_slab_size(skewed, _with_oxygen_above_an_atom, EMT(), 0.0, layers=[2],
                              sizes=[(1, 1)], settings=FollowingSettings(fmax=0.05))
    assert point.image_distance_A == pytest.approx(3.61 / np.sqrt(2))


def _with_oxygen_above_an_atom(slab):
    top = slab.positions[slab.positions[:, 2].argmax()]
    return slab + Atoms("O", positions=[top + [0, 0, 1.8]])
