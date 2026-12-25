"""Names of a subpackage loaded when they are first asked for (PEP 562).

A program that draws one graph needs neither the band searches nor the surface
builders, and all of :mod:`srxnkit.networks` takes a third of a second to import.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.util import find_spec

__all__ = ["on_demand"]


def on_demand(package: str, names: Mapping[str, tuple]) -> tuple[Callable, Callable]:
    """``__getattr__`` and ``__dir__`` of ``package``: ``names`` -- ``{module:
    names it defines}``; every module of the package is to be had too, by its own
    name."""
    home = {name: module for module, some in names.items() for name in some}

    def of_package(name: str) -> object:
        if name not in home:
            if name in names or (name[:1] != "_" and find_spec(f"{package}.{name}")):
                return import_module(f"{package}.{name}")
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(f"{package}.{home[name]}"), name)
        setattr(sys.modules[package], name, value)     # asked for once
        return value

    def listed() -> list:
        return sorted({*vars(sys.modules[package]), *names, *home})

    return of_package, listed
