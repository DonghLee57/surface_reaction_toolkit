"""Ligands go around their metal; the numbering that asks least of them."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from srxnkit.numerics import rotation_about
from srxnkit.paths import image_report, ligand_images, match_ligands

CORNERS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)


def _methyl(at, along, spin=0.0):
    side = np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))])
    side /= np.linalg.norm(side)
    out = [at]
    for k in range(3):
        r = rotation_about(along, 2 * np.pi * k / 3 + spin)
        out.append(at + 1.09 * (0.34 * along + 0.94 * r @ side))
    return out


def tetramethyl():
    """Ti(CH3)4: atom 0 the metal, then C, H, H, H four times."""
    x, symbols, bonds = [np.zeros(3)], ["Ti"], []
    for k, u in enumerate(CORNERS):
        c = 1 + 4 * k
        x += _methyl(2.1 * u, u)
        symbols += ["C", "H", "H", "H"]
        bonds += [(0, c), (c, c + 1), (c, c + 2), (c, c + 3)]
    return np.array(x), symbols, bonds


def renumbered(x, symbols, bonds, seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(x))
    for element in set(symbols):
        some = np.array([i for i, s in enumerate(symbols) if s == element])
        order[some] = rng.permutation(some)
    back = np.argsort(order)
    return x[order], [(int(back[i]), int(back[j])) for i, j in bonds]


def straight(a, b, n=9):
    return np.array([(1 - t) * a + t * b for t in np.linspace(0, 1, n)])


def test_a_molecule_that_only_turned_is_only_turned():
    """No ligand moves within the molecule, though each ends elsewhere."""
    x, symbols, bonds = tetramethyl()
    y = x @ rotation_about((1, 2, 0.5), np.pi).T
    images = ligand_images(x, y, symbols, bonds)
    shape = np.linalg.norm(x[:, None] - x[None], axis=-1)
    for z in images:
        assert np.allclose(np.linalg.norm(z[:, None] - z[None], axis=-1), shape, atol=1e-6)


@pytest.mark.slow
def test_a_random_numbering_costs_no_more_than_the_true_one():
    x, symbols, bonds = tetramethyl()
    y = x @ rotation_about((1, 2, 0.5), np.deg2rad(70)).T
    true = match_ligands(x, y, symbols, bonds, bonds)[1]["given"]
    y, bonds_final = renumbered(y, symbols, bonds, 4)
    order, record = match_ligands(x, y, symbols, bonds, bonds_final)
    assert record["assignments"] == 24 and record["price"] <= true + 1e-6
    assert image_report(ligand_images(x, y[order], symbols, bonds), symbols, bonds).sound()


def test_the_numbering_does_not_turn_a_methyl_inside_out():
    """Two hydrogens called by each other's numbers are near enough to be
    taken for a small displacement; the methyl would go through itself."""
    x, symbols, bonds = tetramethyl()
    y = x.copy()
    y[[2, 3]] = y[[3, 2]]
    assert image_report(straight(x, y), symbols, bonds).squeeze < 0.75
    order, record = match_ligands(x, y, symbols, bonds, bonds, exchange_ligands=False)
    assert record["price"] < 0.1 < record["given"]
    assert np.allclose(y[order], x)


@pytest.mark.slow
def test_two_ligands_that_trade_places_do_not_meet():
    x, symbols, bonds = tetramethyl()
    y = x.copy()
    y[1:5], y[5:9] = x[5:9], x[1:5]
    assert image_report(straight(x, y), symbols, bonds).contact < 0.1
    order, _ = match_ligands(x, y, symbols, bonds, bonds, exchange_ligands=False)
    assert order[1] == 1 and order[5] == 5       # the numbers say who goes where
    images = ligand_images(x, y[order], symbols, bonds)
    assert image_report(images, symbols, bonds).sound()
    # left free, there is nothing to do
    order, record = match_ligands(x, y, symbols, bonds, bonds)
    assert record["price"] < 1e-6 and np.allclose(y[order], x)


def test_a_ring_keeps_every_bond_to_its_metal():
    """Five donors: turned about one of them, the others would leave."""
    angle = 2 * np.pi * np.arange(5) / 5
    ring = np.c_[1.2 * np.cos(angle), 1.2 * np.sin(angle), np.full(5, 2.0)]
    x = np.vstack([np.zeros(3), ring, [[0, 0, -1.8]]])
    symbols = ["Zr"] + ["C"] * 5 + ["H"]
    bonds = [(0, k) for k in range(1, 7)] + [(k, k % 5 + 1) for k in range(1, 6)]
    y = x.copy()
    y[1:6] = x[1:6] @ rotation_about((1, 0, 0), np.deg2rad(120)).T
    y[1:6] = y[[2, 3, 4, 5, 1]]
    order, _ = match_ligands(x, y, symbols, bonds, bonds)
    images = ligand_images(x, y[order], symbols, bonds)
    r = np.linalg.norm(images[:, 1:6] - images[:, :1], axis=-1)
    assert np.allclose(r, r[0, 0], atol=1e-6)


def test_a_leaving_ligand_passes_beside_the_metal():
    """A methyl takes a hydrogen and ends as methane behind the metal."""
    x, symbols, bonds = tetramethyl()
    x = np.vstack([x, CORNERS[0] * 4.6])
    symbols = [*symbols, "H"]
    y = x.copy()
    move = [1, 2, 3, 4, 17]
    y[move] = x[move] - 7.5 * CORNERS[0]
    y[17] = y[1] - 1.09 * CORNERS[0]
    after = [b for b in bonds if b != (0, 1)] + [(1, 17)]
    assert image_report(straight(x, y), symbols, bonds, after).through_metal < 0.3
    images = ligand_images(x, y, symbols, bonds, after)
    assert image_report(images, symbols, bonds, after).through_metal > 0.85


def test_a_crossing_between_two_images_is_seen():
    x = np.array([[[0, 0, 0], [0, 0, 3.0]], [[0, 0, 0], [0, 0, -3.0]]])
    report = image_report(x, ["Ti", "C"], [])
    assert report.through_metal < 1e-9 and report.through_pair == (0, 1)
    assert not report.sound()
    assert not image_report(x * np.nan, ["Ti", "C"], []).sound()


def test_ends_are_joined_through_the_nearest_periodic_image():
    x, symbols, bonds = tetramethyl()
    cell = np.eye(3) * 12.0
    y = x + [0.3, 0, 0]
    y[5:9] += cell[0]
    images = ligand_images(x, y, symbols, bonds, cell=cell, pbc=(True, True, True))
    assert np.allclose(images[-1], x + [0.3, 0, 0])


def test_the_ligands_a_step_leaves_alone_are_numbered_without_the_one_it_changes():
    x, symbols, bonds = tetramethyl()
    after = [b for b in bonds if b != (1, 2)]        # the first loses a hydrogen
    order = list(range(17))
    order[5:9], order[9:13] = order[9:13], order[5:9]
    found, _ = match_ligands(x, x[order], symbols, bonds, after)
    assert np.allclose(x[order][found], x)


def test_a_changed_piece_with_other_atoms_at_the_other_end_is_refused():
    x, symbols, bonds = tetramethyl()
    order = list(range(17))
    order[4], order[8] = 8, 4                        # a hydrogen of each
    after = [(order[i], order[j]) for i, j in bonds if (i, j) != (1, 2)]
    with pytest.raises(ValueError, match="number those alike"):
        match_ligands(x, x[order], symbols, bonds, after)
