"""Ligands and obstacles told, not guessed: what holds a ligand need not be a
metal, and an inhibitor stays where it is while the ligands go around it."""

from __future__ import annotations

import numpy as np
import pytest

from srxnkit.geometry import embed_graph
from srxnkit.graphs.roles import StructureRoles, attach_roles
from srxnkit.numerics import rotation_about
from srxnkit.paths import image_report, ligand_images, match_ligands
from srxnkit.paths.ligand_ways import split_pieces

TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
SILANE = ["Si", "F", "Cl", "Br", "I"]
LENGTHS = np.array([1.60, 2.05, 2.20, 2.45])
SPOKES = [(0, k) for k in range(1, 5)]


def _halosilane(places=(0, 1, 2, 3)):
    return np.vstack([np.zeros(3), TETRAHEDRON[list(places)] * LENGTHS[:, None]])


def test_a_silicon_that_is_the_precursor_holds_its_ligands():
    """Two halogens of SiFClBrI change places.  Silicon is no metal, so without
    roles the molecule is one piece that is pressed flat into its mirror image;
    with them each halogen goes around the silicon."""
    a, b = _halosilane(), _halosilane((1, 0, 2, 3))
    roles = StructureRoles.from_atoms({"precursor": [0], "ligand": range(1, 5)})
    assert len(split_pieces(SILANE, set(SPOKES), range(5))) == 1
    pieces = split_pieces(SILANE, set(SPOKES), range(5), roles)
    assert [(p.atoms, p.metal) for p in pieces] == [((k,), 0) for k in range(1, 5)]
    flat = image_report(ligand_images(a, b, SILANE, SPOKES), SILANE, SPOKES)
    around = image_report(ligand_images(a, b, SILANE, SPOKES, roles=roles), SILANE, SPOKES)
    assert not flat.sound() and flat.squeeze < 0.5
    assert around.sound() and around.squeeze > 0.95


def test_a_metal_inside_a_ligand_is_not_a_center():
    """Ti holding SnH3: by its elements two centers, by its roles one."""
    symbols = ["Ti", "Sn", "H", "H", "H", "Cl"]
    bonds = {(0, 1), (1, 2), (1, 3), (1, 4), (0, 5)}
    roles = StructureRoles.from_atoms({"precursor": [0], "ligand": range(1, 6)},
                                      groups={"stannyl": range(1, 5), "chloride": [5]})
    assert {p.atoms for p in split_pieces(symbols, bonds, range(6))} == {(2,), (3,), (4,), (5,)}
    assert [(p.atoms, p.metal) for p in split_pieces(symbols, bonds, range(6), roles)] == [
        ((1, 2, 3, 4), 0), ((5,), 0)]


def test_a_group_no_center_holds_goes_with_the_one_it_hangs_on():
    symbols = ["Ti", "N", "C", "C"]
    bonds = {(0, 1), (1, 2), (0, 3), (2, 3)}
    apart = StructureRoles.from_atoms({"precursor": [0], "ligand": [1, 2, 3]},
                                      groups={"amide": [1, 2], "alkyl": [3]})
    assert [p.atoms for p in split_pieces(symbols, bonds, range(4), apart)] == [(1, 2), (3,)]
    hanging = StructureRoles.from_atoms({"precursor": [0], "ligand": [1, 2, 3]},
                                        groups={"amide": [1], "alkyl": [2], "other": [3]})
    pieces = split_pieces(symbols, bonds - {(2, 3)}, range(4), hanging)
    assert [p.atoms for p in pieces] == [(1, 2), (3,)]


def _swinging_alkoxide(angle):
    """Ti on a surface O, with an O-C that lies ``angle`` about the upright."""
    u = rotation_about([0, 0, 1], angle) @ np.array([1.9, 0, 0.6])
    return np.array([[0, 0, 0], [0, 0, -1.9], u, 1.72 * u])


def _blocker(*center):
    """CF4."""
    return np.vstack([np.zeros(3), 1.33 * TETRAHEDRON]) + center


SURFACE = ["Ti", "O", "O", "C", "C", "F", "F", "F", "F"]
SURFACE_BONDS = [(0, 1), (0, 2), (2, 3), *((4, k) for k in range(5, 9))]
SURFACE_ROLES = StructureRoles.from_atoms(
    {"substrate": [1], "precursor": [0], "ligand": [2, 3], "inhibitor": range(4, 9)},
    groups={"alkoxide": [2, 3], "blocker": range(4, 9)})


def test_a_ligand_goes_around_the_inhibitor():
    """The way over the top of the titanium is shortest, and the CF4 is there."""
    blocker = _blocker(0, 0.5, 4.8)
    a, b = (np.vstack([_swinging_alkoxide(t), blocker]) for t in (0.0, 0.95 * np.pi))
    x = ligand_images(a, b, SURFACE, SURFACE_BONDS, roles=SURFACE_ROLES)
    assert np.abs(x[:, [1, *range(4, 9)]] - a[[1, *range(4, 9)]]).max() == 0.0
    report = image_report(x, SURFACE, SURFACE_BONDS)
    assert report.sound() and report.contact >= 0.95
    # into it, had it not been there
    alone = ligand_images(a[:4], b[:4], SURFACE[:4], SURFACE_BONDS[:3], held=[1])
    crossing = np.concatenate([alone, np.repeat(blocker[None], len(alone), axis=0)], axis=1)
    assert image_report(crossing, SURFACE, SURFACE_BONDS).contact < 0.6


def test_an_inhibitor_is_not_exchanged_for_its_equal():
    """Two methyls lie nearer each other's old place than their own.  Alike,
    they are renumbered; when one is the inhibitor they are not."""
    methyl = np.vstack([np.zeros(3), 1.09 * TETRAHEDRON])
    symbols, bonds = ["C", *"HHHH"] * 2, [(0, k) for k in range(1, 5)]
    bonds += [(5, k) for k in range(6, 10)]
    a = np.vstack([methyl, methyl + [5, 0, 0]])
    b = np.vstack([methyl + [4.8, 0, 0], methyl + [0.2, 0, 0]])
    order, _ = match_ligands(a, b, symbols, bonds, bonds)
    assert order == [*range(5, 10), *range(5)]
    roles = StructureRoles.from_atoms({"coreactant": range(5), "inhibitor": range(5, 10)})
    order, _ = match_ligands(a, b, symbols, bonds, bonds, roles=roles)
    assert set(order[:5]) == set(range(5)) and order[5:] == list(range(5, 10))


def test_an_embedding_moves_no_obstacle_and_is_kept_off_it():
    """A C-O put on the titanium where the blocker is."""
    start = np.vstack([_swinging_alkoxide(np.pi / 2), _blocker(0, 3.4, 1.0)])
    free = embed_graph(start, SURFACE, SURFACE_BONDS, range(9), known_bonds=SURFACE_BONDS)
    got = embed_graph(start, SURFACE, SURFACE_BONDS, range(9), known_bonds=SURFACE_BONDS,
                      roles=SURFACE_ROLES, restarts=4)
    held = [1, *range(4, 9)]
    assert np.abs(got.positions[held] - start[held]).max() == 0.0
    assert np.abs(free.positions[held] - start[held]).max() > 0.05
    assert got.sound() and got.closest >= 0.9


def test_a_band_reads_the_roles_kept_with_its_start():
    ase = pytest.importorskip("ase")
    from srxnkit.atoms.band_start import fragment_images
    from srxnkit.atoms.endpoints import match_endpoint, molecule_atoms
    a, b = (ase.Atoms(SILANE, _halosilane(p)) for p in ((0, 1, 2, 3), (1, 0, 2, 3)))
    attach_roles(a, StructureRoles.from_atoms({"precursor": [0], "ligand": range(1, 5)},
                                              frozen=[0]))
    assert molecule_atoms(a, b, range(5)) == [1, 2, 3, 4]
    attach_roles(a, StructureRoles.from_atoms({"precursor": [0], "ligand": range(1, 5)}))
    images = np.array([image.positions for image in fragment_images(a, b, 7, range(5))])
    assert image_report(images, SILANE, SPOKES).sound()
    again, _ = match_endpoint(a, b, range(5))
    assert again.get_chemical_symbols() == SILANE
