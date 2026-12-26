"""The examples run: with a potential without forces where they need one, and
into a temporary folder."""

import argparse
import ast
import csv
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes
from ase.io import read

import srxnkit
from srxnkit.graphs import read_roles

FOLDER = Path(__file__).parents[1] / "examples"
EXAMPLES = sorted(FOLDER.rglob("*.py"))
#: those that write the files ``examples/README.md`` lists
NUMBERED = sorted(p.name for p in FOLDER.iterdir() if re.match(r"\d\d_", p.name))


class NoForces(Calculator):
    """Every structure is a minimum of energy zero."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = dict(energy=0.0, forces=np.zeros((len(self.atoms), 3)))


def example(path, monkeypatch, tmp_path):
    """The script as a module, its modules importable, writing to ``tmp_path``."""
    file = FOLDER / path
    monkeypatch.syspath_prepend(str(file.parent))
    spec = importlib.util.spec_from_file_location(f"example_{file.parent.name}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path)
    return module


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_function_replaces_another_of_its_name(path):
    """The later of two functions with one name is the one every caller gets."""
    body = ast.parse(path.read_text(encoding="utf-8")).body
    names = Counter(n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    assert [n for n, count in names.items() if count > 1] == []


def test_ligand_images_are_compared_and_drawn(monkeypatch, tmp_path):
    run = example("ligand_images/compare.py", monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare.py", "--case", "3"])
    # a numbering that tears bonds takes minutes to follow
    monkeypatch.setattr(run, "NUMBERINGS", {"by path": run.NUMBERINGS["by path"]})
    run.main()
    done = json.loads((tmp_path / "3.json").read_text(encoding="utf-8"))
    sound = {(r["numbering"], r["images"]): r["sound"] for r in done["results"]}
    assert sound["by path", "ligands"] and len(sound) == 3
    assert "/*DATA*/[]" not in (tmp_path / "review.html").read_text(encoding="utf-8")


@pytest.fixture
def exchange(monkeypatch, tmp_path):
    """The gas exchange example with its two molecules built."""
    pytest.importorskip("rdkit")
    run = example("gas_ligand_exchange/run.py", monkeypatch, tmp_path)
    monkeypatch.setattr(run, "calculator", NoForces)
    run.build(argparse.Namespace())
    return run


def test_the_molecules_of_the_gas_exchange_and_their_steps(exchange, tmp_path):
    assert len(read(tmp_path / "btbmmo.extxyz")) == 47
    network = exchange._network()
    assert {"association", "bond_metathesis"} <= {e.family for e in network.edges}


@pytest.mark.slow
def test_the_gas_network_is_relaxed_and_its_states_listed(exchange, tmp_path):
    exchange.network(argparse.Namespace())
    edges = json.loads((tmp_path / "network.json").read_text(encoding="utf-8"))["edges"]
    assert {"association", "bond_metathesis"} <= {e["family"] for e in edges}


@pytest.mark.slow
def test_the_half_reaction_network_passes_its_checks(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    run = example("half_reaction_network/run.py", monkeypatch, tmp_path)
    run.main()                                   # exits when a check of its own fails
    assert len(list((tmp_path / "states").glob("*.extxyz"))) == 8
    assert "FAIL" not in (tmp_path / "verification.md").read_text(encoding="utf-8")


def numbers(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            yield from numbers(v)
    elif isinstance(value, float):
        yield value


def test_there_are_eight_numbered_examples():
    assert len(NUMBERED) == 8


@pytest.mark.parametrize("name", NUMBERED)
def test_a_numbered_example_runs_and_writes_its_files(name, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-W", "error", str(FOLDER / name / "run.py"),
         "--quick", "--out", str(out)], capture_output=True, text=True, encoding="utf-8",
        check=False,
        cwd=tmp_path, timeout=120, env={
            **os.environ, "PYTHONPATH": str(FOLDER.parent), "PYTHONIOENCODING": "utf-8",
            "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Warning" not in done.stderr, done.stderr

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["example"] == name and manifest["trusted"] is True
    assert manifest["srxnkit_version"] == srxnkit.__version__
    assert not any(manifest["overlapping_labels"].values())
    written = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert set(manifest["files"]) | {"manifest.json"} == written
    assert {"summary.md", "data/results.json", "data/table.csv"} <= written

    def refuse(constant):
        raise AssertionError(f"{constant} in results.json")
    results = json.loads((out / "data/results.json").read_text(encoding="utf-8"),
                         parse_constant=refuse)
    assert results["trusted"] is True and results["verdicts"]
    found = list(numbers(results))
    assert found and all(map(math.isfinite, found))
    with (out / "data/table.csv").open(encoding="utf-8", newline="") as file:
        assert len(list(csv.reader(file))) > 1

    # none cut short, and no adsorbate in pieces
    relaxed = {"02": "relaxed", "06": "states"}.get(name[:2])
    if relaxed:
        assert results[relaxed]
        for row in results[relaxed]:
            assert row["converged"] is True
            assert row.get("whole", True) is row.get("minimum", True) is True
            assert row.get("fmax_eV_A", 0.0) <= 0.05

    summary = (out / "summary.md").read_text(encoding="utf-8")
    drawn = [p for p in written if p.startswith("figures/") and p.endswith(".png")]
    assert len(drawn) >= 2
    for figure in drawn:
        assert f"({figure})" in summary
        assert (out / figure).read_bytes().startswith(b"\x89PNG")
        assert "<svg" in (out / figure).with_suffix(".svg").read_text(encoding="utf-8")
    structures = [p for p in written if p.endswith(".extxyz")]
    assert structures
    for path in structures:
        images = read(out / path, ":")
        assert images and all(len(atoms) for atoms in images)
        if name.startswith("04"):
            assert all(read_roles(atoms).of("inhibitor") for atoms in images)


@pytest.mark.parametrize("name", NUMBERED)
def test_every_name_in_a_readme_exists(name):
    text = (FOLDER / name / "README.md").read_text(encoding="utf-8")
    names = set(re.findall(r"`(srxnkit(?:\.\w+)+)", text))
    assert names
    for path in names:
        module, _, last = path.rpartition(".")
        if not hasattr(importlib.import_module(module), last):
            importlib.import_module(path)
