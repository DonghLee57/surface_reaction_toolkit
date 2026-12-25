"""One structure described in many ways: its atoms in another order, turned,
moved, wrapped into its cell, and the same lattice spanned by other vectors.
What the library says of it must not change.  Seeds are fixed; each test draws
several descriptions."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")

from ase import Atoms
from ase.build import bulk, fcc111, fcc211

from srxnkit.graphs.bonds import bond_pairs, connected_pieces
from srxnkit.graphs.identity import graph_name
from srxnkit.graphs.relabeling import whole_piece
from srxnkit.networks import enumerate_gas_network
from srxnkit.numerics import kabsch_align, minimum_image, rotation_about
from srxnkit.paths import image_report, ligand_images
from srxnkit.reactions import BondMetathesis, NetworkState
from srxnkit.surfaces import find_adsorption_sites, find_dangling_bonds, find_groups
from srxnkit.symmetry import layer_operations

SEEDS = range(6)


def _rotation(rng, axis=None):
    return rotation_about(rng.normal(size=3) if axis is None else axis,
                          rng.uniform(0, 2 * np.pi))


def _other_basis(rng, periodic=3):
    """An integer matrix of determinant 1 mixing the first ``periodic`` axes."""
    m = np.eye(3, dtype=int)
    for _ in range(3):
        i, j = rng.permutation(periodic)[:2]
        step = np.eye(3, dtype=int)
        step[i, j] = rng.choice([-1, 1])
        m = step @ m
    return m


def _described_otherwise(atoms, rng):
    """A slab renumbered, on another basis of its plane, turned about its
    normal, moved in the plane and wrapped; and its new order."""
    order = rng.permutation(len(atoms))
    r = _rotation(rng, (0, 0, 1.0))
    cell = _other_basis(rng, 2) @ atoms.cell[:]
    x = atoms.positions[order] + rng.uniform(-9, 9, 2) @ atoms.cell[:2]
    out = Atoms(np.array(atoms.get_chemical_symbols())[order], x @ r.T,
                cell=cell @ r.T, pbc=atoms.pbc)
    out.wrap()
    return out, order


def _hydroxylated():
    slab = fcc111("Al", (2, 2, 3), vacuum=7.0)
    top = slab.positions[np.argmax(slab.positions[:, 2])]
    return slab + Atoms("OH", [top + [0, 0, 1.75], top + [0.5, 0.3, 2.55]])


def _gallium_arsenide():
    from ase.build import surface
    return surface(bulk("GaAs", "zincblende", a=5.65, cubic=True), (1, 1, 0), 3, vacuum=7.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_distance_does_not_depend_on_the_cell_vectors(seed):
    rng = np.random.default_rng(seed)
    cell = np.eye(3) * 6 + rng.uniform(-1.5, 1.5, (3, 3))
    d = rng.uniform(-20, 20, (40, 3))
    r = _rotation(rng)
    shifted = d + rng.integers(-3, 4, (40, 3)) @ cell
    found = np.linalg.norm(minimum_image(d, cell, [True] * 3), axis=1)
    other = np.linalg.norm(minimum_image(
        shifted @ r.T, _other_basis(rng) @ cell @ r.T, [True] * 3), axis=1)
    assert np.allclose(found, other, atol=1e-9)
    images = np.array(np.meshgrid(*[range(-6, 7)] * 3)).reshape(3, -1).T @ cell
    assert np.allclose(found, [np.linalg.norm(minimum_image(v, cell, [True] * 3) + images,
                                              axis=1).min() for v in d], atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_superposition_undoes_any_motion(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(7, 3)) * 2
    moved = x @ _rotation(rng).T + rng.normal(size=3) * 10
    assert np.allclose(kabsch_align(x, moved), x, atol=1e-9)


@pytest.mark.parametrize("build", [_hydroxylated, _gallium_arsenide,
                                   lambda: fcc211("Pt", (3, 1, 3), a=3.92, vacuum=7.0)],
                         ids=["Al(111)-OH", "GaAs(110)", "Pt(211)"])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_slab_is_the_same_surface(build, seed):
    slab = build()
    other, order = _described_otherwise(slab, np.random.default_rng(seed))
    place = np.argsort(order)

    def bonds(atoms):
        return {tuple(sorted(b)) for b in bond_pairs(
            atoms.positions, atoms.get_chemical_symbols(), atoms.cell[:], atoms.pbc)}
    assert bonds(other) == {tuple(sorted((int(place[i]), int(place[j]))))
                            for i, j in bonds(slab)}

    def operations(atoms):
        return layer_operations(atoms.positions, atoms.cell[:], atoms.numbers)
    assert len(operations(other)) == len(operations(slab))

    def sites(atoms):
        return Counter((s.kind, s.coordination, s.beneath_layer, s.multiplicity)
                       for s in find_adsorption_sites(atoms.positions, atoms.cell[:],
                                                      atoms.numbers))
    assert sites(other) == sites(slab)
    if "As" in slab.get_chemical_symbols():
        def dangling(atoms):
            return Counter((b.symbol, b.multiplicity, round(float(b.direction[2]), 6))
                           for b in find_dangling_bonds(atoms))
        assert dangling(other) == dangling(slab)
    groups = [[(g.multiplicity) for g in find_groups(a, "O-H")] for a in (slab, other)]
    assert groups[0] == groups[1]


@pytest.mark.parametrize("seed", SEEDS)
def test_a_molecule_across_the_cell_is_made_whole(seed):
    rng = np.random.default_rng(seed)
    from ase.build import molecule
    atoms = molecule("CH3CH2OH")
    cell = np.eye(3) * 9 + rng.uniform(-1, 1, (3, 3))
    bonds = bond_pairs(atoms.positions, atoms.get_chemical_symbols())
    split = Atoms(atoms.symbols, atoms.positions + rng.uniform(0, 9, 3), cell=cell, pbc=True)
    split.wrap()
    whole = whole_piece(split.positions, list(range(len(atoms))), bonds, cell, [True] * 3)
    r = [np.linalg.norm(x[:, None] - x[None], axis=-1) for x in (whole, atoms.positions)]
    assert np.allclose(r[0], r[1], atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_network_does_not_depend_on_the_numbers_of_the_atoms(seed):
    rng = np.random.default_rng(seed)
    symbols = ["Ti", *["Cl"] * 4, "O", "H", "H"]
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (5, 6), (5, 7)]
    order = rng.permutation(len(symbols))
    place = np.argsort(order)

    def network(names, pairs):
        state = NetworkState.from_graph(dict(enumerate(names)), pairs)
        net = enumerate_gas_network([state], [BondMetathesis()], max_depth=3)
        return set(net.states), {(e.source, e.target, e.family, e.paths, e.depth) for e in net.edges}
    renamed = [(int(place[i]), int(place[j])) for i, j in bonds]
    assert network([symbols[i] for i in order], renamed) == network(symbols, bonds)
    assert (graph_name(dict(enumerate(symbols[i] for i in order)), renamed)
            == graph_name(dict(enumerate(symbols)), bonds))
    assert (sorted(map(len, connected_pieces(range(8), renamed)))
            == sorted(map(len, connected_pieces(range(8), bonds))))


@pytest.mark.parametrize("seed", SEEDS)
def test_first_images_turn_with_the_molecule(seed):
    """Both ends turned and moved alike: the same images, turned and moved."""
    rng = np.random.default_rng(seed)
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    x = np.vstack([np.zeros(3), 2.2 * corners, 3.3 * corners
                   + 0.5 * np.roll(corners, 1, axis=1)])
    symbols = ["Ti", *["O"] * 4, *["H"] * 4]
    bonds = [(0, k) for k in range(1, 5)] + [(k, k + 4) for k in range(1, 5)]
    y = x @ rotation_about((1, 2, 0.3), 1.3).T
    y[[5, 6]] += [[0.2, 0, 0.1], [0, 0.15, 0]]
    r, t = _rotation(rng), rng.normal(size=3) * 5
    here = ligand_images(x, y, symbols, bonds)
    there = ligand_images(x @ r.T + t, y @ r.T + t, symbols, bonds)
    assert np.allclose(there, here @ r.T + t, atol=1e-6)
    a, b = (image_report(z, symbols, bonds) for z in (here, there))
    assert (a.contact, a.squeeze, a.through_metal) == pytest.approx(
        (b.contact, b.squeeze, b.through_metal), abs=1e-6)
