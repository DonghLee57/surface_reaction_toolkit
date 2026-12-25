"""The symmetry package: spglib's groups as operations, the point group and
primitive lattice, and spglib's error handling kept to these calls."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import bulk, fcc100, fcc111, surface

from srxnkit.symmetry import (
    crystal_operations,
    crystal_symmetry,
    face_exchange_operations,
    from_atoms,
    layer_group,
    layer_operations,
    surface_operations,
)


def _maps_onto_itself(op, x, cell, pbc):
    inv = np.linalg.inv(cell)
    d = (op.apply(x) - x[op.permutation]) @ inv
    axes = [i for i in range(3) if pbc[i]]
    d[:, axes] -= np.round(d[:, axes])
    return np.abs(d @ cell).max() < 1e-6


#: counts checked against an independent enumeration of the metric-preserving
#: matrices of each slab (identical operation sets)
@pytest.mark.parametrize("build, keeps, flips", [
    (lambda: fcc111("Cu", size=(2, 2, 3), vacuum=8.0), 6 * 4, 6 * 4),
    (lambda: fcc100("Cu", size=(1, 1, 3), vacuum=8.0), 8, 8),
    (lambda: fcc111("Cu", size=(1, 1, 4), vacuum=8.0), 6, 6),
    (lambda: surface(bulk("ZnS", "zincblende", a=5.41), (0, 0, 1), 3, vacuum=8.0), 6, 0),
], ids=["fcc111-2x2x3", "fcc100", "fcc111-ABCA", "ZnS001"])
def test_a_slab_layer_group_splits_into_kept_and_flipped_normals(build, keeps, flips):
    slab = build()
    x, cell, numbers = from_atoms(slab)
    group = layer_group(x, cell, numbers)
    kept = layer_operations(x, cell, numbers)
    flipped = face_exchange_operations(x, cell, numbers)
    assert (len(kept), len(flipped)) == (keeps, flips)
    assert len(group) == keeps + flips and group[0].is_identity
    # a flipped operation maps the slab onto itself, not onto its periodic image
    for op in group:
        assert _maps_onto_itself(op, x, cell, (True, True, False))
    assert len(surface_operations(slab)) == keeps
    first = face_exchange_operations(x, cell, numbers, first_only=True)
    assert len(first) == min(1, flips)
    if first:
        assert np.allclose(first[0].rotation, flipped[0].rotation)


def test_crystal_operations_and_the_point_group_of_a_supercell():
    si = bulk("Si", "diamond", a=5.43) * (2, 2, 2)
    ops = crystal_operations(si.positions, si.cell, si.numbers)
    assert len(ops) == 48 * 8 and ops[0].is_identity
    assert all(_maps_onto_itself(op, si.positions, np.asarray(si.cell), (1, 1, 1))
               for op in ops[::17])
    sym = crystal_symmetry(si.cell, si.positions, si.numbers)
    assert len(sym.rotations) == 48 and sym.n_translations == 8
    assert abs(np.linalg.det(sym.primitive)) == pytest.approx(5.43 ** 3 / 4)


def test_spglib_errors_are_ours_and_its_old_handling_is_left_alone():
    import spglib.error as errors
    before = errors.OLD_ERROR_HANDLING
    with pytest.raises(ValueError):
        crystal_symmetry(np.zeros((3, 3)), [[0.0, 0.0, 0.0]], [14])
    assert errors.OLD_ERROR_HANDLING == before
    with _no_deprecation():
        cu = bulk("Cu", "fcc", a=3.6)
        crystal_symmetry(cu.cell, cu.positions, cu.numbers)


class _no_deprecation:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings(record=True)
        self.caught = self._w.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
        assert not [w for w in self.caught if issubclass(w.category, DeprecationWarning)
                    and "spglib" in str(w.filename)]


def test_a_slab_whose_first_two_vectors_leave_the_plane_is_refused():
    slab = fcc111("Cu", (1, 1, 3), vacuum=6.0)
    tilted = slab.cell[:] + np.array([[0, 0, 1.0], [0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="xy plane"):
        crystal_symmetry(tilted, slab.positions, slab.numbers, pbc=(True, True, False))
    with pytest.raises(ValueError, match="pbc"):
        crystal_symmetry(slab.cell[:], slab.positions, slab.numbers, pbc=(True, False, False))


def test_the_primitive_cell_of_a_slab_supercell():
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    found = crystal_symmetry(slab.cell[:], slab.positions, slab.numbers,
                             pbc=(True, True, False))
    assert found.n_translations == 4 and len(found.rotations) == 12     # -3m, both faces
    side = 3.61 / np.sqrt(2)
    assert np.linalg.norm(found.primitive[:2], axis=1) == pytest.approx([side, side])
