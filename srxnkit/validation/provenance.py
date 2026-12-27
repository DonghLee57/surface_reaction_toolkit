"""The record that says which binary, which files and which code produced a number.

Two rules, both from defects.

**Only arguments that were actually read may be recorded.**  Options that
nothing consumed, written into the artifact wholesale from ``vars(args)``,
archive settings as though they described the run.  :func:`record` therefore
takes an explicit mapping, and :func:`check_unread` exists to catch the pattern
in a driver.

**The runtime is part of the result.**  A barrier computed with a different
calculator, model or package version is not the same number.  The versions of
every third-party package loaded are recorded, with what the caller supplies
about its backend: :func:`runtime_metadata` and :func:`calculator_record` for
an ASE calculator.  Potential-file hashes are recorded alongside.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..numerics import MODEL_RECORD

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from ase.calculators.calculator import Calculator

__all__ = ["calculator_record", "check_unread", "environment", "git_describe",
           "package_versions", "record", "runtime_metadata", "sha256"]


#: how long what git said about a folder is taken to hold, s
GIT_KEPT_S = 60.0


def sha256(path: str | Path) -> str | None:
    """The hash of a file's bytes; ``None`` when there is no such file."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_describe(cwd: str | Path | None = None) -> dict:
    """Commit and dirty flag, or a clear statement that there is no repo.
    Asked of git at most once in :data:`GIT_KEPT_S` for one folder: a network
    records hundreds of structures, and git takes longer than some of them."""
    folder = str(Path(cwd or ".").resolve())
    return dict(_git_state(folder, int(time.monotonic() // GIT_KEPT_S)))


@lru_cache(maxsize=16)
def _git_state(cwd: str, _period: int) -> dict:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd,
                           capture_output=True, text=True, timeout=20, check=False)
        if h.returncode != 0:
            return dict(commit=None, dirty=None, note="not a git repository")
        d = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain"], cwd=cwd,
                           capture_output=True, text=True, timeout=20, check=False)
        return dict(commit=h.stdout.strip(), dirty=bool(d.stdout.strip()))
    except Exception as exc:                       # pragma: no cover - env  # noqa: BLE001 -- provenance records what it cannot read
        return dict(commit=None, dirty=None, note=str(exc))


def package_versions() -> dict:
    """``{name: version}`` of every third-party package loaded in this
    process (top-level modules outside the standard library that carry a
    ``__version__``): what the result was computed with, whichever program
    drove the calculation."""
    out = {}
    for name, module in sorted(sys.modules.items()):
        if "." in name or name.startswith("_") or name in sys.stdlib_module_names:
            continue
        version = getattr(module, "__version__", None)
        if isinstance(version, str):
            out[name] = version
    return out


def environment(runtime: dict | None = None) -> dict:
    """Python, platform and package versions plus supplied runtime metadata."""
    out = dict(python=sys.version.split()[0], platform=platform.platform(),
               **package_versions())
    out.update(runtime or {})
    return out


def record(args: dict, potentials: Any = None, runtime: dict | None = None,
           extra: dict | None = None, cwd: str | Path | None = None) -> dict:
    """Assemble the provenance block for an artifact.

    ``args`` must contain **only** parameters the run actually consumed.
    ``potentials`` is a sequence of objects with a ``provenance()`` record,
    e.g. a potential file and its hash.  ``runtime`` is supplied by the
    backend that executed the calculation.
    """
    return dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        args=dict(args),
        git=git_describe(cwd),
        environment=environment(runtime),
        potentials=[p.provenance() for p in (potentials or [])],
        **(extra or {}))


def check_unread(declared: dict, consumed: Iterable[str]) -> list[str]:
    """Names present in ``declared`` that no code path claims to have read.

    Call it in a driver with the set of keys the driver actually used.  The
    return value is a list of names that would otherwise be archived as if they
    described the run.
    """
    consumed = set(consumed)
    return sorted(k for k in declared if k not in consumed)


def runtime_metadata() -> dict:
    """The backend and the ASE version, for :func:`record`."""
    import ase
    return dict(backend="ase", ase=ase.__version__)


def calculator_record(calc: Calculator | None) -> dict:
    """What can be said about an arbitrary ASE calculator, without guessing:
    its class, its module, those of its parameters that are plain values, and the
    ``model`` that :func:`srxnkit.atoms.load_umlip` loaded, when it did."""
    if calc is None:
        return {}
    parameters = getattr(calc, "parameters", None) or {}
    safe = {}
    for key, value in dict(parameters).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
    out = dict(calculator=type(calc).__name__,
               calculator_module=type(calc).__module__, parameters=safe)
    model = getattr(calc, MODEL_RECORD, None)
    return {**out, "model": dict(model)} if model else out
