"""The distinct moves of an adsorbate between sites, and their numbers of equivalent ways."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc100, fcc110, fcc111, surface
from every_case import every

from srxnkit.graphs import AtomRole, StructureRoles, attach_roles
from srxnkit.surfaces import diffusion_moves


def counted(slab, **chosen):
    return [(m.mechanism, round(m.distance_A, 2), m.ways, m.reverse_ways)
            for m in diffusion_moves(slab, "Cu", **chosen)]


@every("build, size, moves", [
    (fcc111, (3, 3, 3), [("hop", 1.47, 3, 3), ("exchange", 2.95, 3, 3)]),
    (fcc100, (3, 3, 3), [("hop", 2.55, 4, 4), ("exchange", 3.61, 4, 4)]),
    # along the trough and across the row are not alike
    (fcc110, (3, 3, 4), [("hop", 2.55, 2, 2), ("hop", 3.61, 2, 2), ("exchange", 4.42, 4, 4)]),
])
def test_the_moves_of_a_surface_are_counted_once(build, size, moves):
    assert counted(build("Cu", size, vacuum=8.0), exchange=True) == moves


def test_there_and_back_have_their_own_numbers_of_ways():
    slab = fcc111("Cu", (2, 2, 3), vacuum=8.0)
    moves = {m.origin.kind: m for m in diffusion_moves(slab, "H", kinds=("top", "bridge"))}
    # six bridges around a top site, two top sites beside a bridge
    assert (moves["top"].ways, moves["top"].reverse_ways) == (6, 2)


def test_an_exchange_puts_the_atom_in_the_place_of_another():
    slab = fcc100("Cu", (3, 3, 3), vacuum=8.0)
    move = next(m for m in diffusion_moves(slab, "Pt", exchange=True) if m.mechanism == "exchange")
    n = len(slab)
    apart = move.final.positions[n] - slab.positions[move.through]
    cells = np.linalg.solve(slab.cell[:].T, apart)
    assert np.allclose(cells, np.round(cells), atol=1e-6)
    pushed = move.final.positions[move.through] - slab.positions[move.through]
    assert pushed[:2] == pytest.approx(move.jump_vector_A / 2)
    assert np.array_equal(move.initial.numbers, move.final.numbers)
    with pytest.raises(ValueError, match="only an adsorbate of one atom"):
        diffusion_moves(slab, Atoms("OH", [[0, 0, 0], [0, 0, 1]]), exchange=True)


def test_an_inhibitor_breaks_the_symmetry_and_may_be_in_the_way():
    bare = fcc100("Cu", (3, 3, 3), vacuum=8.0)
    top = bare.positions[-1]
    slab = bare + Atoms("I", [top + [0, 0, 2.6]])
    attach_roles(slab, StructureRoles.from_atoms({
        AtomRole.SUBSTRATE: range(len(bare)), AtomRole.INHIBITOR: [len(bare)]}))
    assert all(m.room_A is None and m.clear for m in diffusion_moves(bare, "Cu"))
    moves = diffusion_moves(slab, "Cu")
    assert len(moves) > 1 and {m.clear for m in moves} == {True, False}
    assert all(m.origin.kind == "hollow" for m in moves)


def test_a_molecule_moves_between_the_hydroxyls_of_a_covalent_slab():
    slab = surface(bulk("Si", "diamond", 5.43, cubic=True), (1, 1, 1), 2).repeat((2, 2, 1))
    slab.center(vacuum=9.0, axis=2)
    top = [a.position for a in slab if a.z > slab.positions[:, 2].max() - 0.1]
    water = Atoms("OH2", [[0, 0, 0], [0.76, 0, 0.59], [-0.76, 0, 0.59]])

    def hydroxylated(h):
        out = slab.copy()
        for x in top:
            out += Atoms("OH", [x + [0, 0, 1.63], x + h])
        return out

    chosen = dict(kinds=("group",), max_jump_A=5.0)
    upright = hydroxylated([0, 0, 2.6])
    assert [m.ways for m in diffusion_moves(upright, water, **chosen)] == [6]
    # leaning to one side they leave the slab no turn: three directions, there and back
    leaning = diffusion_moves(hydroxylated([0.85, 0.3, 1.95]), water, **chosen)
    assert [m.ways for m in leaning] == [2, 2, 2]
    oxygen = next(i for i, a in enumerate(upright) if a.symbol == "O")
    held = upright.positions[oxygen]
    del upright[oxygen + 1]
    n = len(upright)
    upright += Atoms("SiH3", held + [[0, 0, 1.64], [1.4, 0, 2.1], [-0.7, 1.2, 2.1],
                                     [-0.7, -1.2, 2.1]])
    attach_roles(upright, StructureRoles.from_atoms({
        AtomRole.SUBSTRATE: range(n), AtomRole.INHIBITOR: range(n, n + 4)}))
    room = [m.room_A for m in diffusion_moves(upright, water, **chosen)]
    assert len(room) > 3 and min(room) < 0.5 and max(room) > 2.5
