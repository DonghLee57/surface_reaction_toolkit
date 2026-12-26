"""Whether the compiled inner loops are used, and on how many threads.

The loops of ``kernels.cpp`` are optional.  Where they have been built
(``python -m srxnkit.numerics.build_kernels``: a C++17 compiler and pybind11)
they are used; where not, NumPy and SciPy do the same, slower.  Either way the
result is the same, since both add and multiply in the same order, and it does
not depend on the number of threads.

``SRXNKIT_NO_ACCEL=1`` in the environment, or :func:`accelerated`, turns them
off.  They run on one thread unless ``OMP_NUM_THREADS`` or :func:`set_threads`
says otherwise: a search over many structures is quicker with one process each
(``n_workers``) than with threads inside.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

__all__ = ["accel_available", "accelerated", "compiled", "set_threads", "switch",
           "threads"]

#: of the functions and their arguments in ``kernels.cpp``; one built from
#: another version of the source is left alone
INTERFACE = 1


def _loaded():
    try:
        from . import kernels
    except ImportError:            # not built, or not for this Python
        return None
    return kernels if getattr(kernels, "INTERFACE", None) == INTERFACE else None


def _threads_asked_for() -> int:
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    return max(1, int(first)) if first.isdigit() else 1


_kernels = _loaded()
_state = {"on": os.environ.get("SRXNKIT_NO_ACCEL", "").strip() in ("", "0"),
          "threads": _threads_asked_for()}


def accel_available() -> bool:
    """Whether the compiled loops are there and not turned off."""
    return _kernels is not None and _state["on"]


def compiled() -> ModuleType | None:
    """The module of the compiled loops, or ``None``: use Python."""
    return _kernels if _state["on"] else None


@contextmanager
def accelerated(on: bool = True) -> Iterator[bool]:
    """Within the block, use the compiled loops, or with ``on`` false do not;
    gives whether they are used."""
    before = switch(on)
    try:
        yield accel_available()
    finally:
        switch(before)


def switch(on: bool) -> bool:
    """Use the compiled loops from here on, or do not; returns whether they
    were to be used before."""
    before, _state["on"] = _state["on"], bool(on)
    return before


def threads() -> int:
    """How many threads a compiled loop may use."""
    return _state["threads"]


def set_threads(n: int) -> int:
    """Let a compiled loop use ``n`` threads; returns how many it might before."""
    if int(n) != n or n < 1:
        raise ValueError(f"the number of threads must be a whole number above 0, not {n!r}")
    before, _state["threads"] = _state["threads"], int(n)
    return before
