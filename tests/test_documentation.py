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
@pytest.mark.parametrize("name", ["README.md", "docs/USER_GUIDE.md",
                                  "docs/MSDEP_CROSS_AUDIT.md"])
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


@pytest.mark.parametrize("name", ["README.md", "docs/USER_GUIDE.md", "docs/MODULE_MAP.md",
                                  "docs/MSDEP_HANDOFF.md", "docs/MSDEP_CROSS_AUDIT.md"])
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


def test_every_reference_in_the_docstrings_exists():
    """``:func:`srxnkit.layer.name``` in full, or, after a dot, the end of the
    path of any module, function, class or attribute of the library."""
    import importlib
    known = set()
    for path in (ROOT / "srxnkit").rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        where = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        module = importlib.import_module(where)
        known.add(where)
        for name, thing in ((name, getattr(module, name)) for name in dir(module)):
            known.add(f"{where}.{name}")
            if isinstance(thing, type):
                known |= {f"{where}.{name}.{k}" for k in
                          [*dir(thing), *getattr(thing, "__dataclass_fields__", ())]}
    ends = {name[i:] for name in known for i, c in enumerate(name) if c == "."}
    missing = [f"{path.name}: {name}" for path in sorted((ROOT / "srxnkit").rglob("*.py"))
               for name in re.findall(r":\w+:`~?((?:srxnkit)?\.[\w.]+)`",
                                      path.read_text(encoding="utf-8"))
               if name not in known and name not in ends]
    assert not missing
