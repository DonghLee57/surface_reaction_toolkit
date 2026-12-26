"""The compiled inner loops give what the Python ones give, bit for bit where
both only add and multiply, on any number of threads; and each is there without
the other."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from srxnkit.geometry import embed_graph, embedding
from srxnkit.numerics import (
    accel,
    accel_available,
    accelerated,
    minimum_image,
    neighbors_within,
    set_threads,
)
from srxnkit.paths import image_report, ligand_images

CELLS = {
    "cubic": np.eye(3) * 9.0,
    "hexagonal": np.array([[8.4, 0, 0], [-4.2, 8.4 * np.sqrt(3) / 2, 0], [0, 0, 21.0]]),
    "long vectors of a small cell": np.array([[5.0, 0, 0], [21.3, 4.1, 0], [-7.7, 13.2, 6.0]]),
    "left-handed": np.array([[0.3, 9.0, 1.0], [8.0, 1.0, 0.5], [2.0, -3.0, 9.0]]),
}
PERIODIC = [(True, True, True), (True, True, False), (False, True, False), (False,) * 3]


@pytest.fixture(params=[1, 4], ids=["1 thread", "4 threads"])
def both(request):
    """``f`` run with the compiled loops and without them."""
    if accel.compiled() is None:
        pytest.skip("the compiled loops are not built, or turned off")
    before = set_threads(request.param)

    def run(f):
        fast = f()
        with accelerated(False) as on:
            assert not on
            return fast, f()

    yield run
    set_threads(before)


def _slab(repeat=6, layers=3):
    """An (111) slab of ``repeat**2 * layers`` atoms: ``(positions, cell)``."""
    a = 2.77
    cell = np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 30.0]])
    ij = np.stack(np.meshgrid(range(repeat), range(repeat), range(layers), indexing="ij"),
                  -1).reshape(-1, 3)
    x = (ij[:, :2] + ij[:, 2:] / 3.0) @ cell[:2] + [0, 0, 5] + ij[:, 2:] * [0, 0, 2.26]
    return x, cell * [[repeat], [repeat], [1]]


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("pbc", PERIODIC)
def test_the_shortest_image(cell, pbc, both):
    rng = np.random.default_rng(4)
    d = rng.uniform(-25, 25, (40, 130, 3))
    # and halfway between lattice points, where two images are equally short
    d[0] = rng.integers(-3, 4, (130, 3)) / 2 @ CELLS[cell]
    fast, slow = both(lambda: minimum_image(d, CELLS[cell], pbc))
    assert np.array_equal(fast, slow)
    assert np.array_equal(both(lambda: minimum_image(d[1, 2], CELLS[cell], pbc))[0], slow[1, 2])


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("pbc", PERIODIC)
@pytest.mark.parametrize("cutoff", [1.7, 5.5])
def test_the_neighbors(cell, pbc, cutoff, both):
    x = np.random.default_rng(1).uniform(-0.3, 1.4, (90, 3)) @ CELLS[cell]
    for of in (None, [3, 5, 80], []):
        fast, slow = both(lambda of=of: neighbors_within(
            x, cutoff, cell=CELLS[cell], pbc=pbc, of=of))
        assert all(np.array_equal(p, q) for p, q in zip(fast, slow, strict=True))


def test_the_neighbors_in_a_slab(both):
    x, cell = _slab(12, 4)
    assert len(x) == 576
    # the second shell is at the cutoff, to the last digits
    for cutoff in (3.0, 6.0):
        fast, slow = both(lambda c=cutoff: neighbors_within(
            x, c, cell=cell, pbc=(True, True, False)))
        assert len(fast[0]) and all(np.array_equal(p, q)
                                    for p, q in zip(fast, slow, strict=True))


def _complex(arms=12):
    """A metal with ``arms`` CH3 around it, 49 atoms: ``(x, symbols, bonds)``."""
    k = np.arange(arms) + 0.5
    polar, turn = np.arccos(1 - 2 * k / arms), np.pi * (1 + 5**0.5) * k
    out = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar),
                    np.cos(polar)], axis=1)
    x, symbols, bonds = [np.zeros(3)], ["Zr"], []
    for u in out:
        side = np.cross(u, [0.3, 0.5, 0.8])
        side /= np.linalg.norm(side)
        c = len(x)
        x.append(3.4 * u)
        symbols.append("C")
        bonds.append((0, c))
        for t in np.arange(3) * 2 * np.pi / 3:
            x.append(3.8 * u + 1.03 * (np.cos(t) * side + np.sin(t) * np.cross(u, side)))
            symbols.append("H")
            bonds.append((c, len(x) - 1))
    return np.array(x), symbols, bonds


def _adsorbed():
    """Such a complex over a slab: more than 350 atoms."""
    x, cell = _slab(10, 3)
    y, symbols, bonds = _complex()
    y = y + [*x[:, :2].mean(axis=0), x[:, 2].max() + 6.0]
    n = len(x)
    return (np.vstack([x, y]), ["Pt"] * n + symbols, [(i + n, j + n) for i, j in bonds],
            range(n, n + len(y)), cell)


def test_an_embedding_and_its_energy(both, monkeypatch):
    """The energy and gradient the search is given, and the positions it ends at."""
    x, symbols, bonds, mobile, cell = _adsorbed()
    x = x + np.random.default_rng(0).normal(0, 0.15, x.shape) * np.isin(
        np.arange(len(x)), list(mobile))[:, None]
    seen, found = [], embedding._descended

    def looked_at(energy, x, mobile, iterations):
        rng = np.random.default_rng(len(seen) % 4)
        v = x[mobile].ravel()
        seen.append([energy(v + rng.normal(0, s, len(v))) for s in (0.0, 0.1, 0.8)])
        return found(energy, x, mobile, iterations)

    monkeypatch.setattr(embedding, "_descended", looked_at)

    def run():
        seen.clear()
        got = embed_graph(x, symbols, bonds, mobile, cell=cell, pbc=(True, True, False),
                          known_bonds=[], max_iterations=40)
        return list(seen), got

    (energies, fast), (expected, slow) = both(run)
    assert len(energies) == len(expected) > 0
    for one, other in zip(energies, expected, strict=True):
        for (e, g), (f, h) in zip(one, other, strict=True):
            assert e == f > 0 and np.array_equal(g, h) and np.abs(g).max() > 0
    assert np.array_equal(fast.positions, slow.positions)
    assert (fast.missing, fast.extra, fast.closest) == (slow.missing, slow.extra, slow.closest)


@pytest.mark.parametrize("cell", [None, *CELLS])
def test_images_and_what_they_do_to_the_atoms(cell, both):
    """Halides changing places, in cells they fill and in space."""
    t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    a = np.vstack([np.zeros(3), 2.2 * t])
    b = np.vstack([np.zeros(3), 2.2 * t[[1, 0, 3, 2]]])
    symbols, bonds = ["Ti", *["Cl"] * 4], [(0, k) for k in range(1, 5)]
    given = {} if cell is None else dict(cell=CELLS[cell], pbc=(True, True, False))

    def run():
        images = ligand_images(a, b, symbols, bonds, **given)
        return images, image_report(images, symbols, bonds, **given)

    (fast, said), (slow, expected) = both(run)
    assert np.abs(fast - slow).max() <= 1e-11
    assert (said.contact_pair, said.through_pair) == (expected.contact_pair,
                                                      expected.through_pair)
    assert np.allclose([said.contact, said.closest, said.squeeze, said.length],
                       [expected.contact, expected.closest, expected.squeeze,
                        expected.length], rtol=0, atol=1e-11)


def test_the_overlap_of_two_ways(both):
    from srxnkit.paths.ligand_ways import _Contacts, _Image
    rng = np.random.default_rng(7)
    ways, y = rng.uniform(0, 7, (9, 17, 6, 3)), rng.uniform(0, 7, (17, 40, 3))
    floor = rng.uniform(1.5, 3.2, (6, 40))
    cell = CELLS["hexagonal"]
    # spread over the cell, the image of each pair counts; small, one for all
    for size in (1.0, 0.1):
        contacts = _Contacts([], y[0], y[0], _Image(cell, np.array([True, True, False])))
        fast, slow = both(lambda s=size, c=contacts: c.overlap(s * ways, y, floor))
        assert np.abs(fast - slow).max() <= 1e-11 and slow.min() > 0


def test_input_the_loops_cannot_use_is_refused():
    fast = accel.compiled()
    if fast is None:
        pytest.skip("the compiled loops are not built, or turned off")
    x, one = np.zeros((2, 3)), np.ones(1)
    with pytest.raises(ValueError, match="no such point"):
        fast.Springs(x, [0], [0], [2], np.zeros((1, 3)), one, one, [False])
    with pytest.raises(ValueError, match="wrong shape"):
        fast.Springs(x, [0], [0], [1], np.zeros((1, 3)), one, np.ones(2), [False])
    with pytest.raises(ValueError, match="no such atom"):
        fast.neighbor_pairs(x, [5], np.zeros((1, 3)), [False], 1.0)
    with pytest.raises(ValueError, match="wrong shape"):
        fast.nearest_along(np.zeros((3, 2, 3)), np.zeros((3, 2, 3)))


def test_the_number_of_threads():
    before = set_threads(3)
    assert accel.threads() == 3 and set_threads(before) == 3
    for wrong in (0, 1.5, -2):
        with pytest.raises(ValueError, match="number of threads"):
            set_threads(wrong)


@pytest.mark.parametrize("given, on, threads", [
    ({"SRXNKIT_NO_ACCEL": "1"}, False, 1),
    ({"SRXNKIT_NO_ACCEL": "0", "OMP_NUM_THREADS": "3"}, None, 3),
    ({"OMP_NUM_THREADS": "4,2"}, None, 4),
    ({"OMP_NUM_THREADS": "many"}, None, 1),
])
def test_the_environment_is_heeded(given, on, threads):
    env = {k: v for k, v in os.environ.items()
           if k not in ("SRXNKIT_NO_ACCEL", "OMP_NUM_THREADS")} | given
    code = ("from srxnkit.numerics import accel;"
            "print(accel.accel_available(), accel._kernels is not None, accel.threads())")
    out = subprocess.run([sys.executable, "-c", code], env=env, text=True, check=True,
                         capture_output=True).stdout.split()
    assert out == [str(out[1] == "True" if on is None else on), out[1], str(threads)]


def test_without_the_module_python_does_it(monkeypatch):
    monkeypatch.setattr(accel, "_kernels", None)
    assert not accel_available() and accel.compiled() is None
    with accelerated() as on:
        assert not on
    x = np.array([[0.0, 0, 0], [1, 0, 0]])
    assert [v.tolist() for v in neighbors_within(x, 1.5)[:2]] == [[0], [1]]


def test_a_module_of_another_source_is_left_alone(monkeypatch):
    if accel._kernels is None:
        pytest.skip("the compiled loops are not built")
    monkeypatch.setattr(accel._kernels, "INTERFACE", -1)
    assert accel._loaded() is None


def test_the_build_command(monkeypatch, tmp_path):
    """What it runs, with a compiler that has no OpenMP, and one that fails."""
    pytest.importorskip("pybind11")
    from srxnkit.numerics import build_kernels
    ran = []

    def compiler(command, **_):
        ran.append(command)
        works = "-fopenmp" not in command
        if works:
            open(command[command.index("-o") + 1], "w").close()
        return subprocess.CompletedProcess(command, int(not works), "", "no such option")

    monkeypatch.setattr(build_kernels, "_compiler", lambda: "c++")
    monkeypatch.setattr(build_kernels.subprocess, "run", compiler)
    made = build_kernels.build(tmp_path)
    assert made.parent == tmp_path and made.exists() and len(ran) == 2
    assert "-ffp-contract=off" in ran[0] and "-ffast-math" not in ran[0]
    # built again: the one before makes room, and so does what was left aside
    left = tmp_path / f"old-1-{made.name}"
    left.touch()
    assert build_kernels.build(tmp_path) == made
    assert [p.name for p in tmp_path.iterdir()] == [made.name]
    for platform, option in dict(linux="-fPIC", darwin="-bundle", win32="-static").items():
        with monkeypatch.context() as patch:
            patch.setattr(build_kernels.sys, "platform", platform)
            assert option in build_kernels.compile_command("c++", made)
    monkeypatch.setattr(build_kernels.subprocess, "run",
                        lambda c, **_: subprocess.CompletedProcess(c, 1, "", "bad flag"))
    with pytest.raises(RuntimeError, match="bad flag"):
        build_kernels.build(tmp_path)


def test_no_compiler_is_said(monkeypatch):
    from srxnkit.numerics import build_kernels
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(build_kernels.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="CXX"):
        build_kernels._compiler()
    monkeypatch.setattr(build_kernels.shutil, "which", lambda name: name)
    assert build_kernels._compiler() == "g++"
