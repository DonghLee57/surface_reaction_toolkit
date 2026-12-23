"""The examples, read and not run: most need a calculator the tests do not."""

import ast
from collections import Counter
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").rglob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_function_replaces_another_of_its_name(path):
    """The later of two functions with one name is the one every caller gets."""
    body = ast.parse(path.read_text(encoding="utf-8")).body
    names = Counter(n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    assert [n for n, count in names.items() if count > 1] == []
