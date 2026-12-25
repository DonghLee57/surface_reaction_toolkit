"""Ligands that bridge two metals: [Al(CH3)2(mu-OCH3)]2, whose way is known
because the dimer only turned, or a named group of it did."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from srxnkit.numerics import rotation_about, unit_vector
from srxnkit.paths import image_report, ligand_images, match_ligands


def _methyl(at, along):
    side = unit_vector(np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))]))
    return [at] + [at + 1.09 * (0.34 * along + 0.94 * rotation_about(
        along, 2 * np.pi * k / 3) @ side) for k in range(3)]


def dimer():
    """Al at +-1.42 on x, the bridging O at +-1.18 on y, methyls outside."""
    x = [np.array([s * 1.42, 0.0, 0.0]) for s in (1, -1)]
    x += [np.array([0.0, s * 1.18, 0.0]) for s in (1, -1)]
    symbols, bonds = ["Al", "Al", "O", "O"], [(m, o) for m in (0, 1) for o in (2, 3)]
    ends = [(0, np.array([0.5, 0, s * 0.866]), 1.96) for s in (1, -1)]
    ends += [(1, np.array([-0.5, 0, s * 0.866]), 1.96) for s in (1, -1)]
    ends += [(o, np.array([0.0, s, 0.0]), 1.44) for o, s in ((2, 1.0), (3, -1.0))]
    for atom, along, length in ends:
        c = len(x)
        x += _methyl(x[atom] + length * along, along)
        symbols += ["C", "H", "H", "H"]
        bonds += [(atom, c), *((c, c + k) for k in (1, 2, 3))]
    return np.array(x), symbols, bonds


def renumbered(x, symbols, bonds, seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(x))
    for element in ("C", "H", "O"):
        some = np.array([i for i, s in enumerate(symbols) if s == element])
        order[some] = rng.permutation(some)
    back = np.argsort(order)
    return x[order], [(int(back[i]), int(back[j])) for i, j in bonds]


def paths(x, y, symbols, bonds, bonds_final):
    order, _ = match_ligands(x, y, symbols, bonds, bonds_final)
    back = np.argsort(order)
    kept = {tuple(sorted((int(back[i]), int(back[j])))) for i, j in bonds_final}
    assert kept == {tuple(sorted(b)) for b in bonds}          # no bond torn
    images = ligand_images(x, y[order], symbols, bonds, n_images=9)
    return images, image_report(images, symbols, bonds)


@pytest.mark.parametrize("axis, degrees", [
    pytest.param(*v, marks=pytest.mark.slow) for v in [
        ((0, 0, 1), 60), ((0, 0, 1), 150), ((0, 1, 0), 60), ((0, 1, 0), 150), ((1, 2, 3), 60),
        ((1, 2, 3), 150)]])
def test_a_bridged_dimer_turns_as_a_whole(axis, degrees):
    x, symbols, bonds = dimer()
    turned = x @ rotation_about(np.array(axis, float), np.deg2rad(degrees)).T + [0.5, 0, 0]
    y, bonds_final = renumbered(turned, symbols, bonds, 2)
    images, report = paths(x, y, symbols, bonds, bonds_final)
    assert report.sound(), report
    assert report.squeeze > 0.99 and report.stretch < 1.01
    assert report.through_metal > 0.99
    shape = np.linalg.norm(x[:2, None] - x[None], axis=-1)      # from either metal
    for z in images:
        found = np.linalg.norm(z[:2, None] - z[None], axis=-1)
        assert np.allclose(np.sort(found, axis=1), np.sort(shape, axis=1), atol=0.02)


def test_the_methyls_of_the_bridges_turn_and_nothing_else_moves():
    x, symbols, bonds = dimer()
    y = x.copy()
    for o, c, degrees in ((2, 20, 170), (3, 24, -100)):
        y[c + 1:c + 4] = (x[c + 1:c + 4] - x[c]) @ rotation_about(
            x[c] - x[o], np.deg2rad(degrees)).T + x[c]
    images = ligand_images(x, y, symbols, bonds, n_images=9)
    report = image_report(images, symbols, bonds)
    assert report.sound() and report.squeeze > 0.95
    assert np.allclose(images[:, :20], x[:20], atol=1e-6)
