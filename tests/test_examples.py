"""The examples run: with a potential without forces where they need one, and
into a temporary folder."""

import argparse
import ast
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes
from ase.io import read

FOLDER = Path(__file__).parents[1] / "examples"
EXAMPLES = sorted(FOLDER.rglob("*.py"))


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
