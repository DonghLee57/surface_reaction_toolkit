"""The same function of many items, in several processes.

What comes back is what one process gives, in the same order: an item's result
depends on the item and on what is shared, never on which process had it.

The processes are started afresh (``spawn``, on every platform), so the function
must be one of a module, and it, the items and what is shared must pickle.  A
program that asks for more than one keeps its own top level under ``if __name__ ==
"__main__":``, or each process would run it again.  Each calculates on one thread:
the number of processes is the number of cores used.  A structure that is shared
goes without the calculator attached to it.

Starting two to four processes took 1.1 s, eight 1.6 s (Windows, Python 3.11), so
work of less than about two seconds is done sooner by this one.  Each caller knows
what an item of its own costs and says from how many on it is worth it
(``min_items``); :func:`effective_workers` is how many processes that comes to.
A calculator that cannot be in several processes at once stays in this one
(:func:`calculator_parallel_safe`, :func:`calculator_workers`).
"""

from __future__ import annotations

import os
import pickle
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

from . import accel

__all__ = ["MODEL_RECORD", "calculator_parallel_safe", "calculator_workers", "effective_workers",
           "parallel_map", "parallel_tree", "single_threaded"]

#: what the numerical libraries read, once, when they are loaded
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

#: parts of the names of devices that hold one copy of a model for each process that
#: uses them; ``privateuseone`` is what PyTorch calls DirectML
ACCELERATORS = ("cuda", "gpu", "mps", "dml", "directml", "privateuseone", "xpu", "hpu",
                "rocm", "hip", "tpu")
#: where a calculator keeps the model, or the other calculators, it is made of
INNER = ("model", "models", "calc", "calcs", "calculator", "calculators", "mixer",
         "potential", "predictor")

#: where a calculator says what model it is: a dict, with the ``device`` it runs on
MODEL_RECORD = "srxnkit_model"

#: of a worker process: the function and what it is given beside the item
_job: dict = {}


@contextmanager
def single_threaded() -> Iterator[None]:
    """Within the block, a process that is started calculates on one thread;
    this one goes on as it was."""
    before = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class _Bare(pickle.Pickler):
    """Structures go without the calculator attached to them: what calculates is
    given one by itself, and many no longer pickle once they were used."""

    def reducer_override(self, obj) -> object:
        if not isinstance(obj, type) and hasattr(obj, "positions") \
                and getattr(obj, "calc", None) is not None:
            return obj.copy().__reduce_ex__(pickle.HIGHEST_PROTOCOL)
        return NotImplemented


def _start(job: str, compiled: bool) -> None:
    accel.set_threads(1)
    accel.switch(compiled)
    _job["function"], _job["shared"] = pickle.loads(Path(job).read_bytes())


def _run(*item):
    return _job["function"](*_job["shared"], *item)


def _workers(n_workers) -> int:
    if isinstance(n_workers, bool) or int(n_workers) != n_workers or n_workers < 1:
        raise ValueError(f"n_workers must be a whole number above 0, not {n_workers!r}")
    return 1 if _job else int(n_workers)       # a worker starts none of its own


def effective_workers(n_workers: int, n_items: int, min_items: int = 2) -> int:
    """How many processes ``n_items`` are shared out over when ``n_workers`` are asked
    for: no more than there are items or processors, and one, this one, for fewer than
    ``min_items`` items or within a worker."""
    if isinstance(min_items, bool) or int(min_items) != min_items or min_items < 1:
        raise ValueError(f"min_items must be a whole number above 0, not {min_items!r}")
    n = min(_workers(n_workers), n_items, os.cpu_count() or 1)
    return n if n > 1 and n_items >= min_items else 1


def _devices(thing, depth: int = 3) -> Iterator[str]:
    """The devices ``thing`` and what it is made of say they are on."""
    if isinstance(thing, (list, tuple)):
        for one in thing:
            yield from _devices(one, depth)
        return
    parameters = getattr(thing, "parameters", None)
    if isinstance(parameters, Mapping):
        yield str(parameters.get("device"))
    elif callable(parameters):                 # a PyTorch module: where its weights are
        try:
            yield str(getattr(next(iter(parameters())), "device", None))
        except (TypeError, StopIteration):
            pass
    yield str(getattr(thing, "device", None))
    yield str((getattr(thing, MODEL_RECORD, None) or {}).get("device"))
    for name in INNER if depth else ():
        inner = getattr(thing, name, None)
        if inner is not None and not isinstance(inner, (str, bytes)):
            yield from _devices(inner, depth - 1)


def _kept_from_processes(calculator) -> str:
    """Why ``calculator`` cannot be in several processes; empty when it can."""
    for device in _devices(calculator):
        if any(name in device.lower() for name in ACCELERATORS):
            return (f"it is on the device {device!r}, whose memory would hold a copy of "
                    "the model for each process")
    for name in ("comm", "world", "communicator"):
        size = getattr(getattr(calculator, name, None), "size", 1)
        if isinstance(size, int) and size > 1:
            return f"it is itself shared out over {size} MPI processes"
    if hasattr(calculator, "write_input") or hasattr(calculator, "template"):
        return "it works with files in one directory, which the processes would overwrite"
    try:
        _Bare(BytesIO(), pickle.HIGHEST_PROTOCOL).dump(calculator)
    except Exception as err:  # noqa: BLE001 -- any type may refuse in its own way
        return f"it does not pickle ({err}); one that was not used yet may"
    return ""


def calculator_parallel_safe(calculator: object) -> bool:
    """Whether each of several processes can have a copy of ``calculator``.

    Not one on a graphics card or another accelerator, one that runs under MPI, one
    that works with files in one directory (ASE's ``FileIOCalculator``), or one that
    does not pickle, as ASE's ``EMT`` once it was used.  It goes by what the calculator
    says of itself: ``device``, there or on its model, ``comm`` or ``world``."""
    return not _kept_from_processes(calculator)


def calculator_workers(calculator: object, n_workers: int) -> int:
    """``n_workers``, or 1 with a warning that says why when ``calculator`` cannot be
    in several processes (:func:`calculator_parallel_safe`)."""
    n = _workers(n_workers)
    why = _kept_from_processes(calculator) if n > 1 else ""
    if why:
        warnings.warn(f"one process instead of n_workers={n}: {why}", UserWarning,
                      stacklevel=3)
    return 1 if why else n


@contextmanager
def _pool(function, shared, n: int) -> Iterator:
    # imported here: most programs start no process
    from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
    from multiprocessing import get_context
    from tempfile import TemporaryDirectory
    job = BytesIO()
    try:
        _Bare(job, pickle.HIGHEST_PROTOCOL).dump((function, shared))
    except (pickle.PicklingError, TypeError, AttributeError) as err:
        raise TypeError(f"with n_workers above 1 everything given must pickle, a function "
                        f"by the name it has in its module, a calculator as it was before "
                        f"its first use: {err}") from err
    with TemporaryDirectory(prefix="srxnkit-") as folder:
        # by a file: a process being started takes no more than its pipe holds, and
        # the next would not be started until this one had read the rest
        path = Path(folder, "job")
        path.write_bytes(job.getbuffer())
        pool = ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_start,
                                   initargs=(str(path), accel.accel_available()))
        try:
            with single_threaded():
                yield pool
        except BrokenExecutor as err:
            raise RuntimeError(
                "a worker process ended before its work was done.  A program that asks for "
                "n_workers above 1 keeps what it does under if __name__ == '__main__':; "
                "otherwise the process was stopped or ran out of memory") from err
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def parallel_map(function: Callable, items: Iterable, *shared, n_workers: int = 1,
                 min_items: int = 2) -> list:
    """``[function(*shared, item) for item in items]``, in ``n_workers``
    processes, or in this one for fewer than ``min_items`` items
    (:func:`effective_workers`).  The first item that raises, in their order,
    raises here, and what has not begun is not."""
    items = list(items)
    n = effective_workers(n_workers, len(items), min_items)
    if n < 2:
        return [function(*shared, item) for item in items]
    with _pool(function, shared, n) as pool:
        return list(pool.map(_run, items, chunksize=max(1, len(items) // (8 * n))))


def parallel_tree(function: Callable, parents: Mapping, known: Mapping, *shared,
                  n_workers: int = 1, min_items: int = 2) -> dict:
    """What grows from ``known``, ``{key: value}``, one item from another:
    ``function(*shared, key, value of its parent)`` for each key of ``parents``,
    ``{key: parent}``, whose parent has a value.  ``None`` is no value, and what
    would grow from it is left out.  The order is that of ``parents``, in which a
    parent comes before what grows from it; an item begins when its parent is done.
    ``min_items`` is that of :func:`parallel_map`."""
    found = dict(known)
    order = [k for k in parents if k not in found]
    n = effective_workers(n_workers, len(order), min_items)
    if n < 2:
        for key in order:
            if parents[key] in found:
                value = function(*shared, key, found[parents[key]])
                if value is not None:
                    found[key] = value
        return found
    place = {k: i for i, k in enumerate(order)}
    children: dict = {}
    for key in order:
        parent = parents[key]
        if parent in found or place.get(parent, len(order)) < place[key]:
            children.setdefault(parent, []).append(key)
    from concurrent.futures import FIRST_COMPLETED, wait
    with _pool(function, shared, n) as pool:
        running = {pool.submit(_run, key, found[parent]): key
                   for parent in known for key in children.get(parent, ())}
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda f: place[running[f]]):
                key, value = running.pop(future), future.result()
                if value is None:
                    continue
                found[key] = value
                running.update({pool.submit(_run, child, value): child
                                for child in children.get(key, ())})
    return {k: found[k] for k in [*known, *order] if k in found}
