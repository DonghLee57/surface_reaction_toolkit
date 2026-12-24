"""The Python programs in the README and the user guide run as they stand.

The blocks of one file are one program, in order, as a reader would type them.
A block after a ``<!-- not run: why -->`` line is only compiled.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
BLOCK = re.compile(r"(<!-- not run: .+? -->\n)?```python\n(.*?)```", re.DOTALL)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["README.md", "docs/USER_GUIDE.md"])
def test_the_programs_run(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    blocks = list(BLOCK.finditer(text))
    assert blocks
    names: dict = {"__name__": name}
    for block in blocks:
        # as many empty lines first as stand above it: errors give the line
        source = "\n" * text[:block.start(2)].count("\n") + block[2]
        program = compile(source, name, "exec")
        if not block[1]:
            exec(program, names)  # noqa: S102 -- our own text


@pytest.mark.parametrize("name", ["README.md", "docs/USER_GUIDE.md", "docs/MODULE_MAP.md"])
def test_every_name_of_the_library_exists(name):
    """``layer.module.name`` and ``layer.name`` in code marks can be found."""
    import importlib

    import srxnkit
    text = (ROOT / name).read_text(encoding="utf-8")
    layers = "|".join(srxnkit.LAYERS)
    missing = []
    for path in set(re.findall(rf"`(?:srxnkit\.)?((?:{layers})(?:\.\w+)+)", text)):
        head, *rest = path.split(".")
        found = importlib.import_module(f"srxnkit.{head}")
        where = found.__name__
        for part in rest:
            if not hasattr(found, part):
                try:
                    importlib.import_module(f"{where}.{part}")
                except ImportError:
                    missing.append(path)
                    break
            found, where = getattr(found, part), f"{where}.{part}"
    assert not missing
