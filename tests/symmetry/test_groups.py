"""The symmetry package: spglib's groups as operations, the point group and
primitive lattice, and spglib's error handling kept to these calls."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.build import bulk, fcc111

from srxnkit.symmetry import (
    crystal_operations,
    crystal_symmetry,
)


def _maps_onto_itself(op, x, cell, pbc):
    inv = np.linalg.inv(cell)
    d = (op.apply(x) - x[op.permutation]) @ inv
    axes = [i for i in range(3) if pbc[i]]
    d[:, axes] -= np.round(d[:, axes])
    return np.abs(d @ cell).max() < 1e-6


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
