"""The package's layering, checked on its source: each subpackage imports
only the layers before it in ``srxnkit.LAYERS``, so the layers stay a stack
and the import graph has no cycle across them.
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import srxnkit

SRC = Path(srxnkit.__file__).resolve().parent


def _modules():
    for path in sorted(SRC.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = ("srxnkit",) + path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        yield name, package, ast.parse(path.read_text(encoding="utf-8"), str(path))


def _imports(package, tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield (resolve_name("." * node.level + (node.module or ""), package)
                   if node.level else node.module or "")


def test_every_layer_is_a_subpackage():
    found = {p.name for p in SRC.iterdir() if (p / "__init__.py").is_file()}
    assert found == set(srxnkit.LAYERS)


def test_each_layer_imports_only_the_layers_below_it():
    rank = {layer: k for k, layer in enumerate(srxnkit.LAYERS)}
    bad = []
    for name, package, tree in _modules():
        parts = name.split(".")
        if len(parts) < 2:
            continue
        own = rank[parts[1]]
        for target in _imports(package, tree):
            t = target.split(".")
            if t[0] == "srxnkit" and len(t) > 1 and t[1] in rank and rank[t[1]] > own:
                bad.append((name, target))
    assert not bad, bad
