"""What belongs in srxnkit and what in ``msdep``, held in the code and in the documents."""

import ast
import re
from pathlib import Path

from every_case import every

import srxnkit

ROOT = Path(__file__).parents[1]
SRC = Path(srxnkit.__file__).parent
DOCUMENTS = ("CLAUDE.md", "README.md", "CONTRIBUTING.md", "docs/USER_GUIDE.md",
             "docs/MODULE_MAP.md", "docs/MSDEP_HANDOFF.md")
#: the boundary, word for word in each document
INSIDE = """
analysis of reactions on a potential energy surface: numerics, validation by verdicts,
symmetry, bond graphs and chemical roles, reaction families and steps without templates,
structures from graphs, searches for saddles and paths, vibrational modes and descents,
slabs, sites, coordination and placements, geometric checks of steric fit and of the
sites a precursor reaches, and structure matching."""
OUTSIDE = """
thermochemistry (partition functions, free energies, chemical potentials), rate
constants, microkinetics, grand canonical and kinetic Monte Carlo, deposition cycles
with their growth and selectivity, and process simulation."""
#: in the name of a module, a function, a class, an argument or a field
OUT_OF_SCOPE = re.compile(
    r"gcmc|kmc|monte_?carlo|metropolis|gillespie|kinetic|partition_?function|free_?energ"
    r"|chemical_?potential|delta_?mu|rate_?(constant|law|fn|coefficient)|arrhenius|eyring"
    r"|selectivity|deposition|growth_?per_?cycle|(^|_)gpc(_|$)|n_cycles")


def _names(path):
    yield path.stem
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            yield node.name
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id


def test_nothing_in_the_package_is_named_for_what_msdep_does():
    """A name found here is mostly a feature that belongs there: see CLAUDE.md.  Code
    under another name is not seen."""
    found = [f"{path.relative_to(SRC)}: {name}" for path in sorted(SRC.rglob("*.py"))
             for name in _names(path) if OUT_OF_SCOPE.search(name.lower())]
    assert not found


def test_the_package_does_not_import_what_is_built_on_it():
    found = [path.name for path in SRC.rglob("*.py")
             if re.search(r"^\s*(import|from)\s+msdep", path.read_text(encoding="utf-8"), re.MULTILINE)]
    assert not found


def test_what_writes_files_for_others_computes_no_energy():
    """``export`` takes results: no calculator, and none of the searches that ask for one."""
    asks = re.compile(r"Calculator|get_(potential_energy|forces)|relax_to_minimum|find_saddle|minimum_energy_path\(")
    found = [f"{path.name}: {match[0]}" for path in sorted((SRC / "export").glob("*.py"))
             if (match := asks.search(path.read_text(encoding="utf-8")))]
    assert not found


@every("name", DOCUMENTS)
def test_every_document_draws_the_same_line(name):
    text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
    for part in (INSIDE, OUTSIDE):
        assert " ".join(part.split()) in text
    assert "`msdep`" in text


def test_every_name_promised_to_msdep_is_there():
    """The table of the user guide, imported."""
    import importlib
    text = (ROOT / "docs/USER_GUIDE.md").read_text(encoding="utf-8")
    table = text.split("### 8.2 ")[1].split("What `msdep` adds")[0]
    rows = re.findall(r"^\| (`srxnkit.+?) \| (.+) \|$", table, re.MULTILINE)
    assert len(rows) == 10
    for modules, names in rows:
        found = [importlib.import_module(m) for m in re.findall(r"`([\w.]+)`", modules)]
        for name in re.findall(r"`(\w+)`", names):
            assert any(hasattr(module, name) for module in found), name
