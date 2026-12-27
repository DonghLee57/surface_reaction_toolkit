"""Parts of a ligand turn about their links along the first images."""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

pytest.importorskip("scipy")

from srxnkit.graphs.bonds import bonded_neighbors, reached_atoms
from srxnkit.numerics import rotation_about, unit_vector
from srxnkit.paths import image_report, ligand_images


def _methyl(at, along):
    side = unit_vector(np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))]))
    return [at] + [at + 1.09 * (0.34 * along + 0.94 * rotation_about(
        along, 2 * np.pi * k / 3) @ side) for k in range(3)]


def dimethylamide_on_a_slab():
    """Zr-N(CH3)2 over a held 4 x 4 layer of Al: atom 16 the Zr, 17 the N, then
    two methyls."""
    layer = [[2.86 * i, 2.86 * j, 0.0] for i in range(4) for j in range(4)]
    zr = np.array([4.29, 4.29, 2.3])
    n = zr + [0, 0, 2.05]
    x, symbols, bonds = [*map(np.array, layer), zr, n], ["Al"] * 16 + ["Zr", "N"], [(16, 17)]
    for sign in (1, -1):
        along = np.array([sign * np.sin(np.deg2rad(55)), 0.0, np.cos(np.deg2rad(55))])
        c = len(x)
        x += _methyl(n + 1.46 * along, along)
        symbols += ["C", "H", "H", "H"]
        bonds += [(17, c), (c, c + 1), (c, c + 2), (c, c + 3)]
    return np.array(x), symbols, bonds, dict(
        held=range(16), cell=np.diag([11.44, 11.44, 20.0]), pbc=(True, True, False))


def turned_about(x, bonds, before, joint, degrees):
    """What hangs on ``joint`` turned about ``before-joint``."""
    near = bonded_neighbors(range(len(x)), bonds)
    rows = sorted(reached_atoms(joint, near, blocked={before}))
    y = x.copy()
    y[rows] = (x[rows] - x[joint]) @ rotation_about(
        x[joint] - x[before], np.deg2rad(degrees)).T + x[joint]
    return y


def straight(x, y):
    return x + np.linspace(0, 1, 9)[:, None, None] * (y - x)


@every("degrees", [60, 120, 170])
def test_a_methyl_on_a_slab_turns_about_its_own_bond(degrees):
    """The two methyls of an amide the opposite ways: no turn of the ligand as
    a whole does it, and in straight lines the hydrogens cut through."""
    x, symbols, bonds, setting = dimethylamide_on_a_slab()
    y = turned_about(x, bonds, 17, 18, degrees)
    y = turned_about(y, bonds, 17, 22, -degrees)
    found = image_report(ligand_images(x, y, symbols, bonds, **setting),
                         symbols, bonds, **setting)
    assert found.squeeze >= 0.85 and found.stretch < 1.01 and found.sound()
    if degrees >= 120:
        assert image_report(straight(x, y), symbols, bonds, **setting).squeeze < 0.6


def test_a_turn_beyond_a_turn():
    """Zr-O-CH2-CH2-CH3: three links turned at once, each by its own angle.
    Every bond and every angle keeps what it has at both ends."""
    t = np.deg2rad(109.5) / 2
    chain = np.array([[k * 1.5 * np.sin(t), 0, (k % 2) * 1.5 * np.cos(t)] for k in range(5)])
    x, symbols = list(chain), ["Zr", "O", "C", "C", "C"]
    bonds = [(k, k + 1) for k in range(4)]
    for c in (2, 3, 4):
        back = unit_vector(chain[c - 1] - chain[c])
        for side in (1, -1) if c < 4 else (0, 1, -1):
            ahead = chain[c + 1] - chain[c] if c < 4 else None
            if ahead is None:
                u = rotation_about(back, 2 * np.pi * side / 3) @ unit_vector(
                    np.cross(back, [0, 1, 0]))
                h = 1.09 * (0.94 * u - 0.33 * back)
            else:
                h = 1.09 * (0.82 * side * np.array([0, 1.0, 0])
                            - 0.58 * unit_vector(back + unit_vector(ahead)))
            bonds.append((c, len(x)))
            x.append(chain[c] + h)
            symbols.append("H")
    x = np.array(x)
    y = x
    for before, joint, degrees in ((1, 2, 70), (2, 3, -80), (3, 4, 100)):
        y = turned_about(y, bonds, before, joint, degrees)
    near = bonded_neighbors(range(len(x)), bonds)
    kept = bonds + [(i, j) for c in near for i in near[c] for j in near[c] if i < j]
    i, j = np.array(kept).T
    images = ligand_images(x, y, symbols, bonds)
    r = np.linalg.norm(images[:, i] - images[:, j], axis=-1)
    assert np.allclose(r, r[0], atol=1e-6)
    assert np.allclose(images[-1], y)
