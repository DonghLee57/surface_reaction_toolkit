"""A subpackage loaded on demand looks like one that was not."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from srxnkit import atoms, networks, surfaces

ON_DEMAND = [atoms, networks, surfaces]


@pytest.mark.parametrize("package", ON_DEMAND)
def test_names_and_modules_are_there(package):
    home = Path(package.__file__).parent
    modules = {p.stem for p in home.glob("*.py")} - {"__init__"}
    # every module, listed among the names or not
    assert all(getattr(package, m).__name__ == f"{package.__name__}.{m}" for m in modules)
    assert set(package.__all__) <= set(dir(package))
    with pytest.raises(AttributeError, match="no attribute 'nothing_like_it'"):
        _ = package.nothing_like_it


@pytest.mark.parametrize("package", ON_DEMAND)
def test_a_type_checker_sees_the_names_a_program_gets(package):
    """The imports under ``TYPE_CHECKING`` and the names loaded on demand are
    written down twice; they are the same."""
    checked = {}
    for node in ast.walk(ast.parse(Path(package.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.If):
            for line in node.body:
                checked.update({n.name: line.module for n in line.names})
    assert set(package.__all__) == set(checked)
    for name, module in checked.items():
        thing = getattr(package, name)
        if module is not None:
            assert thing is getattr(getattr(package, module), name)


