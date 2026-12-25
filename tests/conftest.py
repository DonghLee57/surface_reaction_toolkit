"""Shared test setup.

This file puts ``tests/`` on ``sys.path`` (pytest's default import mode does
that for a conftest's directory), so test modules in any subdirectory import
the surfaces they share, such as ``muller_brown``.
"""

from __future__ import annotations

import os

import pytest

#: the workers of ``pytest -n`` already fill the machine; threads of the linear
#: algebra library beside them only wait for each other
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Under ``pytest -n``, tests of one ``xdist_group`` run on one worker, so
    that a costly fixture they share is built once; the rest are spread as
    usual."""
    if hasattr(config, "workerinput"):
        config.option.loadgroup = True          # a worker is told by its arguments only
    elif getattr(config.option, "dist", None) == "load":
        config.option.dist = "loadgroup"
