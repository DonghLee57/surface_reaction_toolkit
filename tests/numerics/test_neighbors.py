"""Pairs within a cutoff, against every image counted one by one."""

import itertools

import numpy as np
import pytest

from srxnkit.numerics import neighbors_within, spanning_cell

SLAB = (True, True, False)
RHOMBIC = np.array([[3.0, 0, 0], [1.5, 1.5 * np.sqrt(3), 0], [0, 0, 15.0]])
CELLS = {
    "skewed": (RHOMBIC, SLAB, 4.0),
    "long vectors of the same lattice": (
        np.array([[1, 0, 0], [2, 1, 0], [0, 0, 1]]) @ RHOMBIC, SLAB, 4.0),
    "smaller than the cutoff": (np.diag([2.0, 2.5, 3.0]), (True,) * 3, 5.0),
    "one periodic axis, the others without a length": (
        np.diag([2.5, 0.0, 0.0]), (True, False, False), 4.0),
    "left-handed": (RHOMBIC[[1, 0, 2]], SLAB, 4.0),
}


def _pairs(x, i, j, shift):
    """One name for each pair, whichever of its atoms comes first."""
    out = []
    for a, b, d in zip(i, j, x[j] + shift - x[i]):
        d = np.round(d, 6) + 0.0
        out.append(min((int(a), int(b), *d), (int(b), int(a), *(0.0 - d))))
    return sorted(out)


def _one_by_one(x, cell, pbc, cutoff, of):
    found = set()
    for step in itertools.product(*(range(-12, 13) if p else (0,) for p in pbc)):
        shift = np.array(step) @ cell
        d = np.linalg.norm(x[None] + shift - x[:, None], axis=-1)
        for i, j in np.argwhere(d <= cutoff):
            if (i != j or any(step)) and (i in of or j in of):
                found.update(_pairs(x, [i], np.array([j]), shift[None]))
    return sorted(found)


@pytest.mark.parametrize("some", [False, True], ids=["all atoms", "of two"])
@pytest.mark.parametrize("name", CELLS)
def test_every_image_within_the_cutoff_is_found_once(name, some):
    cell, pbc, cutoff = CELLS[name]
    x = np.random.default_rng(1).uniform(-4, 6, (5, 3))        # outside the cell too
    of = [3, 1] if some else range(5)
    i, j, shift = neighbors_within(x, cutoff, cell=cell, pbc=pbc, of=of)
    assert _pairs(x, i, j, shift) == _one_by_one(x, cell, pbc, cutoff, of)
    assert set(i.tolist()) <= set(of)


def test_an_atom_alone_has_half_of_its_images_around_it():
    """fcc: twelve nearest neighbors, all of them images; six pairs."""
    cell = 2.0 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    i, j, shift = neighbors_within([[0.3, 0, 0]], 2.9, cell=cell, pbc=[True] * 3)
    assert len(i) == 6 and not i.any() and not j.any()
    assert np.allclose(np.linalg.norm(shift, axis=1), 2 * np.sqrt(2))


def test_without_a_cell_the_distances_are_plain():
    x = [[0.0, 0, 0], [1, 0, 0], [3, 0, 0]]
    i, j, shift = neighbors_within(x, 2.0)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2)] and not shift.any()
    # a cell that no axis repeats, whatever it is
    assert len(neighbors_within(x, 2.0, cell=np.zeros((3, 3)))[0]) == 2


@pytest.mark.parametrize("x, of", [(np.zeros((0, 3)), None), (np.zeros((2, 3)), [])])
def test_nothing_to_look_around(x, of):
    i, j, shift = neighbors_within(x, 1.0, of=of)
    assert len(i) == len(j) == 0 and shift.shape == (0, 3)


@pytest.mark.parametrize("kwargs, message", [
    (dict(cutoff=0.0), "cutoff must be positive"),
    (dict(cutoff=np.nan), "cutoff must be positive"),
    (dict(cutoff=np.inf), "cutoff must be finite"),
    (dict(pbc=SLAB), "needs its cell"),
    (dict(pbc=SLAB, cell=np.zeros((3, 3))), "span a lattice"),
    (dict(pbc=SLAB, cell=np.full((3, 3), np.nan)), "finite"),
    (dict(of=[2]), "must be of the 2 atoms"),
    (dict(of=[-1]), "must be of the 2 atoms"),
    (dict(positions=[[0, 0, np.nan]] * 2), "not finite"),
])
def test_input_that_is_no_structure_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        neighbors_within(**{"positions": [[0.0, 0, 0], [1, 0, 0]], "cutoff": 1.5, **kwargs})


def test_a_cell_is_completed_off_its_periodic_axes_only():
    given = np.diag([2.0, 3.0, 0.0])
    cell = spanning_cell(given, SLAB)
    assert np.array_equal(cell[:2], given[:2]) and abs(cell[2, 2]) == pytest.approx(1.0)
    assert not given[2].any()                                  # not changed in place
    with pytest.raises(ValueError, match="span a lattice"):
        spanning_cell(given, (True, True, True))
