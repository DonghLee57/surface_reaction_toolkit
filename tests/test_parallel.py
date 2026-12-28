"""Several processes give what one gives, to the last digit and in its order, and
an error in one of them comes out here and leaves none of them behind."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import time

import numpy as np
import pytest
from every_case import every

from srxnkit.numerics import (
    accel,
    accel_available,
    accelerated,
    parallel_map,
    parallel_tree,
)
from srxnkit.numerics import parallel as in_processes

pytestmark = pytest.mark.xdist_group("processes")
COUNTS = (2, 4)


@pytest.fixture
def small_work_too(monkeypatch):
    """Processes are started for work that is not worth it: these cases are small."""
    from srxnkit.geometry import embedding, state_structures
    from srxnkit.surfaces import bidentate, coverage, starts
    started = []
    real = in_processes._pool
    monkeypatch.setattr(in_processes, "_pool",
                        lambda *given: started.append(given) or real(*given))
    for module, name in ((embedding, "LEAST_RESTARTS"), (state_structures, "LEAST_STATES"),
                         (bidentate, "LEAST_PAIRS"), (coverage, "LEAST_ARRANGEMENTS"),
                         (starts, "LEAST_PLACED")):
        monkeypatch.setattr(module, name, 1)
    return started


def _seen(offset, item):
    """What an item is, and what the process it is in may use."""
    return (item + offset, os.getpid(), accel.threads(), accel_available(),
            *(os.environ.get(name) for name in in_processes.THREAD_VARIABLES[:4]))


def _refuses(item):
    if item == 3:
        raise ArithmeticError("not three")
    time.sleep(0.01)
    return item


def _dies(item):
    os._exit(3)


def _inner(item):
    return parallel_map(_refuses, [item, item + 1], n_workers=4)


def _grown(key, before):
    return None if key == "d" else f"{before}{key}"


@pytest.mark.parametrize("on", [True, False])
def test_the_order_is_kept_and_each_process_has_one_thread(on, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with accelerated(on) as there:
        got = parallel_map(_seen, range(40), 100, n_workers=2)
    assert [g[0] for g in got] == list(range(100, 140))
    assert os.getpid() not in {g[1] for g in got}
    assert {g[2:] for g in got} == {(1, there, "1", "1", "1", "1")}
    assert os.environ["OMP_NUM_THREADS"] == "5" and "MKL_NUM_THREADS" not in os.environ


def test_one_worker_is_this_process():
    assert {g[1] for g in parallel_map(_seen, range(3), 0)} == {os.getpid()}
    assert parallel_map(_seen, [], 0, n_workers=4) == []
    for wrong in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_workers"):
            parallel_map(_refuses, [1], n_workers=wrong)


def _weighs(shared, item):
    return len(shared), os.getpid()


def test_what_is_shared_does_not_travel_with_each_process(monkeypatch):
    """A megabyte written to a process being started waits until that process
    reads it, so the processes would start one after another."""
    from concurrent import futures
    sent = []
    real = futures.ProcessPoolExecutor

    def pool(*given, initargs, **more):
        sent.append(len(pickle.dumps(initargs)))
        return real(*given, initargs=initargs, **more)

    monkeypatch.setattr(futures, "ProcessPoolExecutor", pool)
    got = parallel_map(_weighs, range(4), bytes(10**6), n_workers=2)
    assert [n for n, _ in got] == [10**6] * 4 and os.getpid() not in {p for _, p in got}
    assert sent[0] < 1000


def _calculator_of(atoms, item):
    return atoms.calc, len(atoms)


def test_a_structure_travels_without_its_calculator():
    """Used, EMT does not pickle; by itself it is refused with the reason."""
    pytest.importorskip("ase")
    from ase.build import bulk
    from ase.calculators.emt import EMT
    atoms = bulk("Cu")
    atoms.calc = EMT()
    atoms.get_potential_energy()
    assert parallel_map(_calculator_of, range(2), atoms, n_workers=2) == [(None, 1)] * 2
    assert atoms.calc is not None
    with pytest.raises(TypeError, match="before its first use"):
        parallel_map(_calculator_of, range(2), atoms.calc, n_workers=2)


@every("n_workers", [1, 3])
def test_a_tree_grows_from_what_is_there(n_workers):
    """``d`` gives nothing, so what would grow from it is left out; ``x`` comes
    before its parent and is left out too."""
    parents = {"a": "", "x": "c", "b": "", "c": "a", "d": "a", "e": "d", "f": "c"}
    got = parallel_tree(_grown, parents, {"": "."}, n_workers=n_workers)
    assert list(got.items()) == [("", "."), ("a", ".a"), ("b", ".b"), ("c", ".ac"),
                                 ("f", ".acf")]


def test_errors_come_out_and_no_process_stays():
    with pytest.raises(ArithmeticError, match="not three"):
        parallel_map(_refuses, range(100), n_workers=2)
    with pytest.raises(ArithmeticError, match="not three"):
        parallel_map(_inner, [0, 2], n_workers=2)      # and none starts its own
    with pytest.raises(RuntimeError, match="__main__"):
        parallel_map(_dies, range(4), n_workers=2)
    with pytest.raises(TypeError, match="must pickle"):
        parallel_map(lambda x: x, range(4), n_workers=2)
    assert not multiprocessing.active_children()


def _same(one, other):
    """Records equal in every number, structures atom for atom."""
    from ase import Atoms
    if isinstance(one, Atoms):
        assert one.get_chemical_symbols() == other.get_chemical_symbols()
        assert np.abs(one.positions - other.positions).max() <= 1e-12
    elif isinstance(one, dict):
        assert list(one) == list(other)
        for key in one:
            _same(one[key], other[key])
    elif isinstance(one, (list, tuple)):
        assert len(one) == len(other)
        for a, b in zip(one, other):
            _same(a, b)
    elif isinstance(one, np.ndarray):
        assert np.abs(one - other).max(initial=0) <= 1e-12
    elif isinstance(one, float) and np.isfinite(one):
        assert abs(one - other) <= 1e-12
    elif hasattr(one, "__dict__") and type(one).__module__.startswith("srxnkit"):
        _same(vars(one), vars(other))
    elif isinstance(one, (str, int, bool, frozenset, type(None), float)):
        assert one == other or (np.isnan(one) and np.isnan(other))


@pytest.mark.parametrize("kind", ["adsorption", "bidentate", "coverage"])
def test_the_candidates(kind, small_work_too):
    pytest.importorskip("ase")
    from ase.build import fcc111, molecule

    from srxnkit.surfaces import (
        adsorption_candidates,
        bidentate_candidates,
        coverage_candidates,
    )
    search = {
        "adsorption": lambda n: adsorption_candidates(
            fcc111("Cu", (2, 2, 3), vacuum=8), molecule("H2O"), binding="all", n_workers=n),
        "bidentate": lambda n: bidentate_candidates(
            fcc111("Cu", (2, 2, 3), vacuum=8), molecule("HCOOH"), donors=(1, 2),
            tilts_deg=(0, 20), n_workers=n),
        "coverage": lambda n: coverage_candidates(
            fcc111("Cu", (2, 2, 3), vacuum=8), [(molecule("CO"), 2, 1)], n_workers=n)}[kind]
    one = search(1)
    assert len(one.candidates) > 2
    for n in COUNTS:
        _same(vars(one), vars(search(n)))
    assert len(small_work_too) == len(COUNTS)


def test_an_embedding_tried_again(small_work_too):
    """Six H2 piled on one point over a held layer: the best of the tries is the
    same whoever makes them."""
    from srxnkit.geometry import embed_graph
    layer = [[i * 2.8, j * 2.8, 0.0] for i in range(3) for j in range(3)]
    pile = [4.2, 4.2, 1.6] + 0.05 * np.random.default_rng(3).standard_normal((12, 3))
    given = (np.vstack([layer, pile]), ["Pt"] * 9 + ["H"] * 12,
             [(9 + 2 * k, 10 + 2 * k) for k in range(6)], range(9, 21))
    few = dict(max_iterations=3)                # too few to come to rest
    first = embed_graph(*given, **few)
    one, *others = (embed_graph(*given, restarts=6, n_workers=n, **few) for n in (1, *COUNTS))
    assert not first.sound() and not np.array_equal(first.positions, one.positions)
    for other in others:
        _same(vars(one), vars(other))
    assert len(small_work_too) == len(COUNTS)


def _until_used(monkeypatch, kind):
    """A calculator of ``kind`` that, like ASE's EMT, pickles until its first use."""
    calculate = kind.calculate

    def once(self, *given, **more):
        self.scratch = lambda: None
        calculate(self, *given, **more)

    monkeypatch.setattr(kind, "calculate", once)
    return kind()


@pytest.mark.slow
def test_a_network_computed(monkeypatch, small_work_too):
    """Its structures, states, levels, bands and verdicts, on a toy potential."""
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import fcc111
    from ase.constraints import FixAtoms
    from pair_morse import PairMorse

    from srxnkit.geometry import network_structures
    from srxnkit.networks import (
        SurfaceExplorationSettings,
        explore_network,
        half_reaction_network,
    )
    from srxnkit.paths import NEBSettings
    from srxnkit.saddles import FollowingSettings
    slab = fcc111("Al", size=(3, 3, 1), vacuum=8.0)
    for at in slab.positions[[0, 4]].copy():
        slab += Atoms("OH", [at + [0, 0, 1.9], at + [0, 0, 2.87]])
    slab.set_constraint(FixAtoms([*range(10), 11]))
    chloride = Atoms("TiCl4", 1.27 * np.array(
        [[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]))
    gas = {"Cl4Ti": chloride, "ClH": Atoms("HCl", [[0, 0, 0], [0, 0, 1.27]])}
    network = half_reaction_network(slab, chloride, max_depth=2)
    assert len(network.states) > 3 and max(network.depth.values()) == 2

    def run(n):
        built = network_structures(network, slab, gas, n_workers=n)
        out = explore_network(network, slab, gas, _until_used(monkeypatch, PairMorse), tag="toy",
                              options=SurfaceExplorationSettings(
                                  max_step_eV=10.0, refine=None, n_workers=n,
                                  neb_settings=NEBSettings(n_images=3, fmax=0.5, max_steps=20),
                                  settings=FollowingSettings(fmax=0.1)))
        return dict(built=built, realized=out["realized"], bands=out["bands"],
                    verdicts=out["guards"].verdicts, kept=list(out["pruned"].states))

    one = run(1)
    assert one["bands"] and sum(np.isfinite(v) for v in one["realized"]["levels_eV"].values()) > 2
    for n in COUNTS:
        _same(one, run(n))
    # structures are at rest on the calculator that was given, as with one process
    assert all(s.atoms.calc is not None for s in one["realized"]["states"].values())
