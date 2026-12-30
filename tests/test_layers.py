"""The package's layering, checked on its source: each subpackage imports
only the layers before it in ``srxnkit.LAYERS``, so the layers stay a stack
and the import graph has no cycle across them; and the package imports
nothing but the standard library, itself and its declared dependencies.
Within a layer no two modules import each other, and no module takes a name
with a leading underscore from another.

Every import statement counts, at the top of a module or inside a function.
``from srxnkit import networks`` names the layer in the imported name, not
in the module, so each imported name is checked as a possible submodule
too.  An import built at run time (``importlib.import_module``) is not seen.
"""

from __future__ import annotations

import ast
import re
import sys
from importlib.util import resolve_name
from pathlib import Path

from every_case import every

import srxnkit

SRC = Path(srxnkit.__file__).resolve().parent
PYPROJECT = SRC.parent / "pyproject.toml"


def _declared_dependencies() -> frozenset:
    """Import names of the runtime dependencies and the optional extras,
    read from ``pyproject.toml`` (every one imports under its own name)."""
    text = PYPROJECT.read_text(encoding="utf-8")
    project = text.split("[project]", 1)[1]
    runtime = re.search(r"^dependencies\s*=\s*\[(.*?)\]", project, re.DOTALL | re.MULTILINE)
    extras = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    extras = "\n".join(line for line in extras.splitlines()
                       if not line.lstrip().startswith(("dev", "#")))
    names = re.findall(r'"([A-Za-z0-9_.-]+)', runtime.group(1) + extras)
    return frozenset(n.lower().replace("-", "_") for n in names)


ALLOWED_TOP = frozenset(sys.stdlib_module_names) | _declared_dependencies() | {"srxnkit"}


#: the subpackage beside the layers: it uses them all, and none may import it
BESIDE = "studio"


def _modules():
    for path in sorted(SRC.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = ("srxnkit",) + path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        yield name, package, ast.parse(path.read_text(encoding="utf-8"), str(path))


def _imports(package, tree):
    """Every module an import statement may load: ``import a.b`` gives
    ``a.b``; ``from a import b`` gives ``a`` and ``a.b``, since ``b`` may be
    a submodule."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = (resolve_name("." * node.level + (node.module or ""), package)
                    if node.level else node.module or "")
            yield base
            yield from (f"{base}.{a.name}" for a in node.names if a.name != "*")


def _violations(name, package, tree):
    """``(module, import, why)`` for each import ``name`` may not make."""
    rank = {layer: k for k, layer in enumerate(srxnkit.LAYERS)}
    parts = name.split(".")
    own = rank.get(parts[1]) if len(parts) > 1 else None
    for target in _imports(package, tree):
        t = target.split(".")
        if t[0] not in ALLOWED_TOP:
            yield name, target, "not the standard library or a declared dependency"
        elif (own is not None and t[0] == "srxnkit" and len(t) > 1
              and t[1] in rank and rank[t[1]] > own):
            yield name, target, f"layer {t[1]} is above {parts[1]}"
        elif own is not None and t[:2] == ["srxnkit", BESIDE]:
            yield name, target, f"{BESIDE} is beside the layers"


def _private_names(name, package, tree):
    """``(module, import)`` for each underscore name of the package that
    ``name`` imports, or reads from a module it imported."""
    modules = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        base = (resolve_name("." * node.level + (node.module or ""), package)
                if node.level else node.module or "")
        if base.split(".")[0] != "srxnkit":
            continue
        for a in node.names:
            modules.add(a.asname or a.name)
            if a.name.startswith("_") and not a.name.startswith("__"):
                yield name, f"{base}.{a.name}"
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in modules and node.value.id.islower()
                and node.attr.startswith("_") and not node.attr.startswith("__")):
            yield name, f"{node.value.id}.{node.attr}"


def _mutual_imports(modules):
    """Pairs of modules of which each imports the other."""
    imported = {name: set(_imports(package, tree)) for name, package, tree in modules}
    # a package names its modules, and a module may name its package: no pair
    return sorted((a, b) for a in imported for b in imported[a]
                  if a < b and a in imported.get(b, ()) and not b.startswith(a + "."))


def test_no_module_takes_a_private_name_from_another():
    assert not [v for m in _modules() for v in _private_names(*m)]


def test_no_two_modules_import_each_other():
    assert not _mutual_imports(_modules())


@every("source", [
    "from .neighbor import _hidden", "from srxnkit.numerics.neighbor import _hidden",
    "def f():\n    from . import neighbor\n    return neighbor._hidden()"])
def test_a_private_name_of_another_module_is_seen(source):
    assert list(_private_names("srxnkit.numerics.probe", "srxnkit.numerics", ast.parse(source)))


def test_two_modules_that_import_each_other_are_seen():
    pair = [("srxnkit.numerics.a", "srxnkit.numerics", ast.parse("from .b import f")),
            ("srxnkit.numerics.b", "srxnkit.numerics",
             ast.parse("def g():\n    from . import a"))]
    assert _mutual_imports(pair) == [("srxnkit.numerics.a", "srxnkit.numerics.b")]


def test_every_layer_is_a_subpackage():
    found = {p.name for p in SRC.iterdir() if (p / "__init__.py").is_file()}
    assert found == {*srxnkit.LAYERS, BESIDE}


def test_each_layer_imports_only_the_layers_below_it():
    bad = [v for m in _modules() for v in _violations(*m)]
    assert not bad, bad


@every("source, module", [
    ("from srxnkit import networks", "srxnkit.numerics.probe"),
    ("from .. import networks", "srxnkit.numerics.probe"),
    ("from ..networks import states", "srxnkit.numerics.probe"),
    ("import srxnkit.networks", "srxnkit.numerics.probe"),
    ("def f():\n    from srxnkit.paths import x", "srxnkit.numerics.probe"),
    ("from ..studio.edits import path_below", "srxnkit.export.probe"),
    ("import undeclared_package.units", "srxnkit.numerics.probe"),
    ("from pandas import DataFrame", "srxnkit.numerics.probe"),
])
def test_the_check_catches_each_kind_of_bad_import(source, module):
    package = module.rpartition(".")[0]
    assert list(_violations(module, package, ast.parse(source)))


@every("source", [
    "import numpy as np",
    "from scipy.optimize import minimize",
    "from ase.mep.neb import idpp_interpolate",
    "import itertools",
    "from .primitives import minimum_image",
    "from srxnkit.numerics import units",
    "def f():\n    import rdkit",
])
def test_the_check_passes_what_a_bottom_layer_may_import(source):
    assert not list(_violations("srxnkit.numerics.probe", "srxnkit.numerics",
                                ast.parse(source)))


MAX_MODULE_LINES = 650
MAX_FUNCTION_LINES = 120


def test_no_module_exceeds_line_limit():
    oversized = [
        (path.relative_to(SRC).as_posix(), len(path.read_text(encoding="utf-8").splitlines()))
        for path in sorted(SRC.rglob("*.py"))
        if "__pycache__" not in path.parts
        and len(path.read_text(encoding="utf-8").splitlines()) > MAX_MODULE_LINES
    ]
    assert not oversized, f"modules over {MAX_MODULE_LINES} lines: {oversized}"


def test_no_function_exceeds_line_limit():
    oversized = []
    for path in sorted(SRC.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.end_lineno is not None:
                length = node.end_lineno - node.lineno + 1
                if length > MAX_FUNCTION_LINES:
                    oversized.append((f"{path.relative_to(SRC).as_posix()}::{node.name}",
                                      length))
    assert not oversized, f"functions over {MAX_FUNCTION_LINES} lines: {oversized}"
