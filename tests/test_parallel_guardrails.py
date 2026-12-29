"""When ``n_workers`` starts no process: work too small to pay for it, more workers
than processors, a calculator that cannot be in several, and a worker itself."""

from __future__ import annotations

import os
import warnings
from concurrent import futures
from types import SimpleNamespace

import numpy as np
import pytest
from every_case import every

from srxnkit.numerics import (
    accel,
    calculator_parallel_safe,
    calculator_workers,
    effective_workers,
    parallel_map,
    parallel_tree,
)
from srxnkit.numerics import parallel as in_processes


@pytest.fixture
def no_process(monkeypatch):
    """Starting one is an error, on a machine with eight processors."""
    def refuse(*given, **more):
        raise AssertionError("a process was started")
    monkeypatch.setattr(futures, "ProcessPoolExecutor", refuse)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)


def _square(item):
    return item * item


def _joined(key, before):
    return before + key


def _inner(item):
    """In a worker: the processes it would use, its threads, and what a map gives."""
    return (effective_workers(4, 100), accel.threads(), os.environ["OMP_NUM_THREADS"],
            parallel_map(_pid, range(3), n_workers=4), os.getpid())


def _pid(item):
    return os.getpid()


def test_the_number_of_processes(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert effective_workers(4, 100) == 4
    assert effective_workers(4, 3) == 3
    assert effective_workers(64, 100) == 6
    assert effective_workers(4, 1) == effective_workers(1, 100) == 1
    assert effective_workers(4, 9, min_items=10) == 1
    assert effective_workers(4, 10, min_items=10) == 4
    monkeypatch.setattr(os, "cpu_count", lambda: None)         # not known
    assert effective_workers(4, 100) == 1
    for wrong in (0, 1.5, True):
        with pytest.raises(ValueError, match="min_items"):
            effective_workers(2, 2, min_items=wrong)


def test_no_more_processes_than_processors(monkeypatch):
    asked = []

    def refuse(n, **more):
        asked.append(n)
        raise RuntimeError("not started")
    monkeypatch.setattr(futures, "ProcessPoolExecutor", refuse)
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    with pytest.raises(RuntimeError, match="not started"):
        parallel_map(_square, range(100), n_workers=1000)
    assert asked == [3]


def test_few_items_stay_here(no_process):
    assert parallel_map(_square, range(5), n_workers=4, min_items=6) == [0, 1, 4, 9, 16]
    got = parallel_tree(_joined, {"a": "", "b": "a"}, {"": "."}, n_workers=4, min_items=3)
    assert got == {"": ".", "a": ".a", "b": ".ab"}
    with pytest.raises(AssertionError, match="was started"):
        parallel_map(_square, range(6), n_workers=4, min_items=6)


def test_small_searches_start_no_process(no_process):
    """They are done before a process has started."""
    pytest.importorskip("ase")
    from ase.build import fcc111, molecule

    from srxnkit.geometry import embed_graph
    from srxnkit.surfaces import (
        adsorption_candidates,
        bidentate_candidates,
        coverage_candidates,
    )
    slab, co = fcc111("Cu", (2, 2, 3), vacuum=8), molecule("CO")
    for search in (lambda n: adsorption_candidates(slab, co, n_workers=n),
                   lambda n: bidentate_candidates(slab, molecule("HCOOH"), donors=(1, 2),
                                                  n_workers=n),
                   lambda n: coverage_candidates(slab, [(co, 2, 1)], n_workers=n)):
        one, four = search(1).candidates, search(4).candidates
        assert [c.name for c in one] == [c.name for c in four]
        assert all(np.array_equal(a.structure.positions, b.structure.positions)
                   for a, b in zip(one, four))
    pile = 0.05 * np.random.default_rng(3).standard_normal((6, 3))
    given = pile, ["H"] * 6, [(0, 1), (2, 3), (4, 5)], range(6)
    one, four = (embed_graph(*given, restarts=8, max_iterations=2, n_workers=n)
                 for n in (1, 4))
    assert np.array_equal(one.positions, four.positions)


def test_a_large_molecule_on_few_sites_is_shared_out(no_process):
    """Three sites, but every atom of ethanol to bind by, and 9 to place each time."""
    pytest.importorskip("ase")
    from ase.build import fcc111, molecule

    from srxnkit.surfaces import adsorption_candidates
    with pytest.raises(AssertionError, match="was started"):
        adsorption_candidates(fcc111("Cu", (2, 2, 3), vacuum=8), molecule("CH3CH2OH"),
                              binding="all", n_workers=4)


class _Weights:
    """A model as PyTorch has them: its device is that of its parameters."""

    def __init__(self, device):
        self.on = device

    def parameters(self):
        yield SimpleNamespace(device=self.on)


@every("calculator, why", [
    (SimpleNamespace(device="cuda:0"), "cuda:0"),
    (SimpleNamespace(device="mps"), "mps"),
    (SimpleNamespace(device="privateuseone:0"), "privateuseone"),
    (SimpleNamespace(parameters={"device": "gpu"}), "gpu"),
    (SimpleNamespace(models=[_Weights("cpu"), _Weights("cuda:1")]), "cuda:1"),
    (SimpleNamespace(mixer=SimpleNamespace(calcs=[SimpleNamespace(device="xpu")])), "xpu"),
    (SimpleNamespace(comm=SimpleNamespace(size=8)), "8 MPI processes"),
    (SimpleNamespace(write_input=None), "files in one directory"),
    (SimpleNamespace(scratch=lambda: None), "does not pickle"),
])
def test_a_calculator_that_cannot_be_copied(calculator, why):
    assert not calculator_parallel_safe(calculator)
    with pytest.warns(UserWarning, match="one process instead of n_workers=4") as told:
        assert calculator_workers(calculator, 4) == 1
    assert why in str(told[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert calculator_workers(calculator, 1) == 1          # nothing to say


def test_a_calculator_that_can():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for safe in (None, SimpleNamespace(device="cpu", models=[_Weights("cpu")]),
                     SimpleNamespace(comm=SimpleNamespace(size=1), device=None)):
            assert calculator_parallel_safe(safe) and calculator_workers(safe, 4) == 4


def test_ase_calculators():
    pytest.importorskip("ase")
    from ase.build import bulk
    from ase.calculators.calculator import FileIOCalculator
    from ase.calculators.emt import EMT
    from ase.calculators.mixing import SumCalculator
    assert calculator_parallel_safe(EMT())
    assert calculator_parallel_safe(SumCalculator([EMT(), EMT()]))
    assert not calculator_parallel_safe(FileIOCalculator(command="run"))
    atoms = bulk("Cu")
    atoms.calc = EMT()
    atoms.get_potential_energy()
    assert not calculator_parallel_safe(atoms.calc)
    on_card = EMT()
    on_card.device = "cuda:0"
    assert not calculator_parallel_safe(SumCalculator([EMT(), on_card]))


def test_a_network_and_candidates_on_a_graphics_card_stay_here(no_process, tmp_path,
                                                                monkeypatch):
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.networks import compute_shared
    from srxnkit.surfaces import adsorption_candidates, relax_candidates
    on_card = EMT()
    on_card.device = "cuda:0"
    assert compute_shared.own_calculator(on_card, 4) is on_card          # no copy
    assert compute_shared.own_calculator(EMT(), 4) is not on_card
    slab = fcc100("Cu", (1, 1, 2), vacuum=7.0)
    slab.set_constraint(FixAtoms(range(2)))
    found = adsorption_candidates(slab, Atoms("O"), kinds=("bridge", "hollow"))
    with pytest.warns(UserWarning, match="cuda:0") as told:
        records = relax_candidates(found, on_card, tmp_path, n_workers=4)
    assert told[0].filename == __file__                    # it points at the call
    assert len(records) == 2 and all(r.converged for r in records)

    monkeypatch.setattr(compute_shared, "_edge_band", lambda *given: dict(
        record=dict(edge="a->b"), verdicts=[]))
    from srxnkit.networks import NetworkEdge
    edges = [NetworkEdge(0, k, "hop", "", 1, 0) for k in (1, 2)]
    states = dict.fromkeys(range(3), SimpleNamespace(survived=True))
    with pytest.warns(UserWarning, match="cuda:0"):
        done = compute_shared.edge_bands(SimpleNamespace(edges=edges, states=dict.fromkeys(
            range(3), SimpleNamespace(gas_dict={}))), states, None, on_card,
                                         n_workers=4)
    assert len(done["bands"]) == 2


@pytest.mark.xdist_group("processes")
def test_a_worker_uses_one_thread_and_starts_nothing(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    before = accel.set_threads(4)
    try:
        for would, threads, openmp, pids, own in parallel_map(_inner, range(4), n_workers=2):
            assert (would, threads, openmp) == (1, 1, "1")
            assert set(pids) == {own} and own != os.getpid()
    finally:
        accel.set_threads(before)
    assert not in_processes._job                               # this one is no worker
