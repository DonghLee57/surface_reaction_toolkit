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
from every_case import every

ase = pytest.importorskip("ase")

from ase.calculators.calculator import Calculator, all_changes
from ase.io import read

import srxnkit
from srxnkit.graphs import read_roles

FOLDER = Path(__file__).parents[1] / "examples"
EXAMPLES = sorted(FOLDER.rglob("*.py"))
#: those that write the files ``examples/README.md`` lists
CHECKED = sorted(p.parent.relative_to(FOLDER).as_posix() for p in FOLDER.glob("*/*/run.py")
                 if p.parts[-3] != "studies")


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


@every("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_function_replaces_another_of_its_name(path):
    """The later of two functions with one name is the one every caller gets."""
    body = ast.parse(path.read_text(encoding="utf-8")).body
    names = Counter(n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    assert [n for n, count in names.items() if count > 1] == []


def test_ligand_images_are_compared_and_drawn(monkeypatch, tmp_path):
    run = example("studies/ligand_images/compare.py", monkeypatch, tmp_path)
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
    run = example("studies/gas_ligand_exchange/run.py", monkeypatch, tmp_path)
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
    run = example("studies/aminosilane_on_silica/run.py", monkeypatch, tmp_path)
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


def test_the_overview_lists_every_example_and_only_these():
    assert len(CHECKED) >= 15
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    there = {p.parent.relative_to(FOLDER).as_posix() for p in FOLDER.glob("*/*/*.py")}
    assert set(re.findall(r"^\| \[([\w/]+)\]\(\1/README\.md\)", text, re.MULTILINE)) == there
    assert all((FOLDER / name / "README.md").is_file() for name in there)


def published_counts(results):
    """Terminations, sites and coordination numbers, all but the plane of Pd3Cu on which
    CatKit defines the surface otherwise."""
    rows = [r for key in ("slabs", "ideal_metals", "alloy", "coordination")
            for r in results[key]]
    apart = {r["surface"] for r in rows if r["agree"] is False}
    assert apart == {"Pd3Cu(321)"}
    got = {(r["surface"], r["what"]): r["srxnkit"] for r in rows}
    assert got["fcc(111)", "hollow"] == "[1, 1]" and got["Pd3Cu(211)", "all"] == "32"
    assert got["Pt", "terrace (111)"] == "7.500" and got["Pt", "beside a vacancy"] == "6.500"


def published_volumes(results):
    """Clavier and Nolan 2010, at 2.00 and 2.28 A; carbenes at 2.00 A."""
    got = {(r["ligand"], r["distance_A"]): r["percent_buried"] for r in results["buried"]}
    said = dict(PMe3=(27.3, 23.3), PEt3=(31.7, 27.1), PPh3=(34.8, 29.9), PtBu3=(43.9, 38.1),
                IMes=(36.5,), IPr=(45.4,))
    for ligand, values in said.items():
        for distance, value in zip((2.00, 2.28), values):
            assert got[ligand, distance] == pytest.approx(value, abs=1.4), ligand
    order = [got[n, 2.28] for n in ("PH3", "PMe3", "PEt3", "PPh3", "PtBu3")]
    assert order == sorted(set(order)) and got["IMes", 2.0] < got["IPr", 2.0]


def published_mechanisms(results):
    assert len(results["steps"]) == 15 and all(r["found"] for r in results["steps"])
    assert {g["gas"] for g in results["ozone_half"]["gases"] if g["found"] != "not found"} \
        == {"CH4", "CO", "CO2", "H2O"}
    assert set(results["ozone_half"]["groups"]) == {"OCH3", "OCHO", "OCO2H", "OH"}
    for amide in ("TDMAT", "TEMAZ"):
        assert {"metallaziridine", "beta_h_elimination"} <= set(results["families"][amide])


def published_metal_barriers(results):
    """Table 2 of Tchakoua et al. 2023."""
    said = {r["system"]: r["barrier_eV"] for r in results["sbh17"]}
    assert len(said) == 17
    assert [said[s] for s in ("H2 + Cu(111)", "CH4 + Pt(111)", "CH4 + Ni(111)",
                              "N2 + Ru(0001)")] == [0.628, 0.815, 1.015, 1.840]


def published_deposition(results):
    """The ranges of Widjaja and Musgrave 2002; 7.4 kcal/mol of Kang and Musgrave 2001."""
    said = {r["quantity"]: (r["low_eV"], r["high_eV"]) for r in results["published"]}
    assert said["TMA cycle, barrier to CH4"] == (0.52, 0.91)
    assert said["SiH4, one dimer"][0] == pytest.approx(0.321, abs=5e-4)
    rings = {r["step"]: r["ring"] for r in results["steps"]}
    assert rings["TMA_OH_methane"] == rings["DIPAS_OH_amine"] == 4


PUBLISHED = {"literature/slab_and_site_counts": published_counts,
             "literature/buried_volumes": published_volumes,
             "literature/reaction_mechanisms": published_mechanisms,
             "literature/metal_surface_barriers": published_metal_barriers,
             "literature/deposition_barriers": published_deposition}


def test_what_the_readmes_show_is_what_was_published(monkeypatch):
    """The text between the markers comes from the summary, and every figure is there."""
    monkeypatch.syspath_prepend(str(FOLDER / "_common"))
    publish = importlib.import_module("publish")
    for name in CHECKED:
        summary = (FOLDER / name / "results/summary.md").read_text(encoding="utf-8")
        found = publish.MARKED.findall((FOLDER / name / "README.md").read_text(encoding="utf-8"))
        assert len(found) == 1, name
        _, figure, heading, columns, text, _ = found[0]
        assert text == publish.shown(summary, figure, heading, columns or None), name
        assert "All checks passed: **yes**" in summary, name
    for page in [*FOLDER.rglob("results/summary.md"), *FOLDER.glob("*/*/README.md")]:
        for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            assert (page.parent / link).is_file(), f"{page}: {link}"
    wide = "| a | trusted |\n|---|---|\n| 1 | no |"
    with pytest.raises(ValueError, match="trusted"):
        publish.with_columns(wide, "a")


@pytest.mark.parametrize("name", CHECKED)
def test_an_example_runs_and_writes_its_files(name, tmp_path):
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
    assert manifest["srxnkit"]["version"] == srxnkit.__version__ and manifest["srxnkit"]["commit"]
    assert not any(manifest["overlapping_labels"].values())
    written = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert set(manifest["files"]) | {"manifest.json"} == written
    assert {"summary.md", "data/results.json", "data/table.csv"} <= written

    def refuse(constant):
        raise AssertionError(f"{constant} in results.json")
    results = json.loads((out / "data/results.json").read_text(encoding="utf-8"),
                         parse_constant=refuse)
    assert results["trusted"] is True and results["verdicts"]
    PUBLISHED.get(name, lambda _: None)(results)
    found = list(numbers(results))
    assert found and all(map(math.isfinite, found))
    with (out / "data/table.csv").open(encoding="utf-8", newline="") as file:
        assert len(list(csv.reader(file))) > 1

    # none cut short, and no adsorbate in pieces
    relaxed = {"surfaces/adsorption_and_coverage": "relaxed",
               "running/parallel_speed": "states"}.get(name)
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
        if name == "networks/half_reaction_with_inhibitor":
            assert all(read_roles(atoms).of("inhibitor") for atoms in images)


@every("name", CHECKED)
def test_every_name_in_a_readme_exists(name):
    text = (FOLDER / name / "README.md").read_text(encoding="utf-8")
    names = set(re.findall(r"`(srxnkit(?:\.\w+)+)", text))
    assert names
    for path in names:
        module, _, last = path.rpartition(".")
        if not hasattr(importlib.import_module(module), last):
            importlib.import_module(path)
