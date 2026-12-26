"""What a caller may rely on: every public name is there and says what it is,
importing the package costs nothing, and input that is no structure is refused
by name instead of coming back as a number."""

from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import srxnkit
from srxnkit.atoms import match_structures
from srxnkit.graphs.bonds import bond_pairs
from srxnkit.networks import enumerate_network
from srxnkit.numerics import (
    kabsch_align,
    minimum_image,
    on_one_line,
    rotation_about,
    unit_vector,
)
from srxnkit.paths import (
    ConnectionGraph,
    NEBSettings,
    ligand_images,
    match_ligands,
    nudged_elastic_band,
)
from srxnkit.reactions import NetworkState
from srxnkit.saddles import (
    ARTnSettings,
    DimerSettings,
    EigenvectorFollowingSettings,
    dimer_search,
    eigenvector_following,
    minimize,
)
from srxnkit.surfaces import (
    bidentate_candidates,
    coordination_numbers,
    coverage_candidates,
    generate_slabs,
)
from srxnkit.surfaces.dangling_bonds import vsepr_directions
from srxnkit.symmetry import analyze_molecule, distinct_arrangements
from srxnkit.validation.modes import (
    displacement_plan,
    modes_from_hessian,
    region_above_height,
    region_within_radius,
)

NAN, INF = float("nan"), float("inf")
CELL, PERIODIC = np.eye(3) * 8.0, (True, True, True)
PAIR = [[0.0, 0, 0], [0.74, 0, 0]]
HOLE = [[0.0, 0, 0], [NAN, 0, 0]]
NONE = np.zeros((0, 3))
HH, BOND = ["H", "H"], {(0, 1)}


@pytest.mark.parametrize("layer", srxnkit.LAYERS)
def test_every_public_name_is_there_and_documented(layer):
    module = importlib.import_module(f"srxnkit.{layer}")
    assert module.__doc__ and len(set(module.__all__)) == len(module.__all__)
    for name in module.__all__:
        thing = getattr(module, name)
        if not (callable(thing) or inspect.ismodule(thing)):
            continue                                    # a constant
        text = (inspect.getdoc(thing) or "").strip()
        assert text, f"{layer}.{name} has no docstring"
        # the signature a dataclass writes for itself says nothing
        assert not text.startswith(f"{name}("), f"{layer}.{name} has no docstring"


def _public_definitions():
    """``(where, node)`` of every function, class and method that the package
    defines under a public name, as :mod:`ast` nodes."""
    root = Path(srxnkit.__file__).parent
    for path in sorted(root.rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name[0] == "_":
                continue
            where = f"{path.relative_to(root).as_posix()}: {node.name}"
            yield where, node
            if isinstance(node, ast.ClassDef):
                yield from ((f"{where}.{m.name}", m) for m in node.body
                            if isinstance(m, ast.FunctionDef) and m.name[0] != "_")


def test_every_public_function_says_what_it_does_takes_and_gives():
    defined = list(_public_definitions())
    assert len(defined) > 600
    assert not [where for where, node in defined if not ast.get_docstring(node)]
    functions = [(where, node) for where, node in defined if isinstance(node, ast.FunctionDef)]
    assert not [where for where, node in functions if node.returns is None]
    assert not [f"{where}({a.arg})" for where, node in functions
                for a in (*node.args.args, *node.args.kwonlyargs)
                if a.annotation is None and a.arg not in ("self", "cls")]


#: seconds; about twice what it takes on a desktop with nothing else to do
IMPORT_LIMITS = {"srxnkit": 0.05, "srxnkit.atoms": 0.6, "srxnkit.networks": 0.7}


@pytest.mark.parametrize("module", IMPORT_LIMITS)
def test_a_layer_is_imported_quickly(module):
    """And without the parts of SciPy and Python that only some calls need."""
    code = (f"import time, sys; t = time.perf_counter(); import {module}; "
            "print(time.perf_counter() - t, *[m for m in ('ase', 'matplotlib', 'rdkit', "
            "'networkx', 'spglib', 'scipy', 'multiprocessing') if m in sys.modules])")
    runs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           check=True).stdout.split() for _ in range(3)]
    assert all(len(r) == 1 for r in runs), runs
    assert min(float(r[0]) for r in runs) <= IMPORT_LIMITS[module]


def test_importing_the_package_is_quick_and_brings_no_heavy_library():
    code = ("import time, sys; t = time.perf_counter(); import srxnkit; "
            "print(time.perf_counter() - t, *[m for m in ('matplotlib', 'rdkit', "
            "'scipy.optimize', 'networkx') if m in sys.modules])")
    runs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           check=True).stdout.split() for _ in range(3)]
    assert min(float(r[0]) for r in runs) <= 0.25
    assert all(len(r) == 1 for r in runs), runs


def _bowl(x):
    return float(x @ x), -2 * x


def _hydrogen():
    return NetworkState.from_graph({0: "H"}, [])


REFUSED = {
    "a displacement of NaN": lambda: minimum_image([NAN, 0, 0], CELL, PERIODIC),
    "an infinite displacement": lambda: minimum_image([INF, 0, 0], CELL, PERIODIC),
    "a cell of NaN": lambda: minimum_image([1.0, 0, 0], CELL * NAN, PERIODIC),
    "a cell without volume": lambda: minimum_image([1.0, 0, 0], CELL * 0, PERIODIC),
    "a direction of NaN": lambda: unit_vector([NAN, 0, 1]),
    "a direction of zero": lambda: unit_vector([0, 0, 0]),
    "an angle of NaN": lambda: rotation_about([0, 0, 1], NAN),
    "a line through NaN": lambda: on_one_line([*HOLE, [1, 1, 1]]),
    "superposing NaN": lambda: kabsch_align(HOLE, PAIR),
    "superposing two lengths": lambda: kabsch_align(np.ones((3, 3)), np.ones((4, 3))),
    "bonds of NaN": lambda: bond_pairs(HOLE, HH),
    "bonds of infinity": lambda: bond_pairs([[0, 0, 0], [INF, 0, 0]], HH),
    "bonds without a symbol": lambda: bond_pairs(PAIR, ["H"]),
    "bonds of no element": lambda: bond_pairs(PAIR, ["H", "Qq"]),
    "a negative bond scale": lambda: bond_pairs(PAIR, HH, scale=-1.0),
    "a molecule of NaN": lambda: analyze_molecule(HH, HOLE, [1, 1]),
    "a molecule of nothing": lambda: analyze_molecule([], [], []),
    "a molecule without mass": lambda: analyze_molecule(HH, PAIR, [0, 0]),
    "a molecule short of a mass": lambda: analyze_molecule(HH, PAIR, [1]),
    "two atoms at one point": lambda: analyze_molecule(HH, [PAIR[0]] * 2, [1, 1]),
    "a negative tolerance": lambda: analyze_molecule(HH, PAIR, [1, 1], -0.1),
    "a bond to no atom": lambda: NetworkState.from_graph({0: "H"}, [(0, 1)]),
    "a negative depth": lambda: enumerate_network(_hydrogen(), [], framework=(),
                                                  max_depth=-1),
    "images from NaN": lambda: ligand_images(HOLE, PAIR, HH, BOND),
    "images to NaN": lambda: ligand_images(PAIR, HOLE, HH, BOND),
    "images of nothing": lambda: ligand_images(NONE, NONE, [], set()),
    "images of two lengths": lambda: ligand_images(PAIR, NONE, HH, BOND),
    "no images": lambda: ligand_images(PAIR, PAIR, HH, BOND, n_images=0),
    "matching NaN": lambda: match_ligands(HOLE, PAIR, HH, BOND, BOND),
    "a band without images": lambda: NEBSettings(n_images=0),
    "a band with a negative force": lambda: NEBSettings(fmax=-0.1),
    "a band with a negative step": lambda: NEBSettings(max_step=-0.1),
    "a band from NaN": lambda: nudged_elastic_band(_bowl, [NAN, 0, 0], np.ones(3)),
    "a band of two lengths": lambda: nudged_elastic_band(_bowl, np.ones(3), np.ones(6)),
    "a band between equal ends": lambda: nudged_elastic_band(_bowl, np.ones(3), np.ones(3)),
    "a band without springs": lambda: NEBSettings(spring_eV_A2=0.0),
    "a band short of images": lambda: nudged_elastic_band(
        _bowl, np.zeros(3), np.ones(3), images=[np.zeros(3), np.ones(3)]),
    "a dimer of negative length": lambda: DimerSettings(separation_A=-0.01),
    "a dimer with a force of NaN": lambda: DimerSettings(fmax=NAN),
    "a dimer from NaN": lambda: dimer_search(_bowl, [NAN, 0, 0], [1.0, 0, 0]),
    "a dimer along two atoms of one": lambda: dimer_search(_bowl, np.ones(3), np.ones(6)),
    "a negative push": lambda: ARTnSettings(push_step_A=-0.1),
    "a negative trust radius": lambda: EigenvectorFollowingSettings(trust_radius_A=-0.1),
    "relaxing NaN": lambda: minimize(_bowl, [NAN, 0, 0]),
    "relaxing nothing": lambda: minimize(_bowl, []),
    "relaxing to a negative force": lambda: minimize(_bowl, np.ones(3), fmax=-1.0),
    "a minimum of NaN": lambda: ConnectionGraph().add_minimum([NAN, 0, 0], 0.0),
    "a minimum without energy": lambda: ConnectionGraph().add_minimum([0, 0, 0], NAN),
    "a tolerance of NaN": lambda: ConnectionGraph(tolerance_A=NAN),
    "a Hessian of no atoms": lambda: displacement_plan(0),
    "a negative displacement": lambda: displacement_plan(2, delta_A=-0.01),
    "a Hessian of NaN": lambda: modes_from_hessian(np.eye(3) * NAN, [1.0],
                                                   displacement_plan(1)),
    "a Hessian of another size": lambda: modes_from_hessian(np.eye(6), [1.0],
                                                            displacement_plan(1)),
    "a displacement of other atoms": lambda: displacement_plan(2).displaced(
        np.zeros((3, 3)), (0, 0, 1)),
    "a region about nothing": lambda: region_within_radius(PAIR, CELL, [], 1.0),
    "a region of negative radius": lambda: region_within_radius(PAIR, CELL, [0], -1.0),
    "a region wider than the cell": lambda: region_within_radius(PAIR, CELL, [0], 5.0),
    "a negative height": lambda: region_above_height(PAIR, -1.0),
    "a saddle of order two": lambda: eigenvector_following(_bowl, np.ones(3), order=2),
    "no dangling bond": lambda: vsepr_directions([[0, 0, 1.0]], 0),
    "a mass of NaN": lambda: modes_from_hessian(np.eye(3), [NAN], displacement_plan(1)),
}


def _refuses(call):
    """A ``ValueError`` with words of its own, and no warning on the way."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as refused:
            call()
    assert not isinstance(refused.value, np.linalg.LinAlgError)
    assert len(str(refused.value)) > 10


@pytest.mark.parametrize("what", REFUSED)
def test_input_that_is_no_structure_is_refused(what):
    _refuses(REFUSED[what])


def _crystal(hole=False):
    from ase.build import bulk
    atoms = bulk("Cu", cubic=True)
    if hole:
        atoms.positions[1, 0] = NAN
    return atoms


def _surface(hole=False):
    from ase.build import fcc111
    slab = fcc111("Cu", (2, 2, 3), vacuum=7.0)
    if hole:
        slab.positions[0, 0] = NAN
    return slab


THICK = dict(min_thickness_A=5.0, vacuum_A=8.0)
REFUSED_ATOMS = {
    "a slab of NaN": lambda: generate_slabs(_crystal(True), (1, 1, 1), **THICK),
    "a plane of zeros": lambda: generate_slabs(_crystal(), (0, 0, 0), **THICK),
    "a negative thickness": lambda: generate_slabs(_crystal(), (1, 1, 1),
                                                   min_thickness_A=-1.0, vacuum_A=8.0),
    "a crystal that is a slab": lambda: generate_slabs(_surface(), (1, 1, 1), **THICK),
    "two donors on NaN": lambda: bidentate_candidates(_surface(True), _oxygen()),
    "a donor that is not there": lambda: bidentate_candidates(_surface(), _oxygen(),
                                                              donors=(0, 5)),
    "coverage of NaN": lambda: coverage_candidates(_surface(True), [("O", 1)]),
    "coverage by nothing": lambda: coverage_candidates(_surface(), []),
    "coverage by a negative number": lambda: coverage_candidates(_surface(), [("O", -1)]),
    "arrangements of too many": lambda: distinct_arrangements(np.arange(3)[None], [4]),
    "neighbors of NaN": lambda: coordination_numbers(_surface(True)),
    "neighbors within a negative distance": lambda: coordination_numbers(_surface(),
                                                                         cutoff_A=-2.0),
    "matching a slab of NaN": lambda: match_structures(_surface(), _surface(True)),
    "matching within NaN": lambda: match_structures(_surface(), _surface(),
                                                    max_tol_A=NAN),
}


def _oxygen():
    from ase import Atoms
    return Atoms("O2", [[0, 0, 0], [0, 0, 1.21]])


@pytest.mark.parametrize("what", REFUSED_ATOMS)
def test_atoms_that_are_no_structure_are_refused(what):
    _refuses(REFUSED_ATOMS[what])


def _on_slab(change):
    from ase.build import fcc111
    slab = fcc111("Cu", (2, 2, 3), vacuum=7.0)
    x, cell, numbers = slab.positions.copy(), slab.cell[:].copy(), slab.numbers
    if change == "NaN":
        x[0, 0] = NAN
    elif change == "infinite cell":
        cell[2, 2] = INF
    elif change == "flat cell":
        cell[1] = 2 * cell[0]
    elif change == "a number short":
        numbers = numbers[:-1]
    else:
        x, numbers = NONE, numbers[:0]
    return x, cell, numbers


@pytest.mark.parametrize("change", ["NaN", "infinite cell", "flat cell", "a number short",
                                    "no atoms"])
def test_a_slab_that_is_none_does_not_reach_the_symmetry_library(change):
    """Coordinates that are not finite ended the whole process inside it."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from srxnkit.surfaces import find_adsorption_sites
    from srxnkit.symmetry import crystal_operations, crystal_symmetry, layer_operations
    x, cell, numbers = _on_slab(change)
    _refuses(lambda: layer_operations(x, cell, numbers))
    _refuses(lambda: crystal_operations(x, cell, numbers))
    _refuses(lambda: crystal_symmetry(cell, x, numbers))
    _refuses(lambda: find_adsorption_sites(x, cell, numbers))


def test_structures_and_graphs_that_do_not_fit_are_refused():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import fcc111
    from ase.calculators.emt import EMT

    from srxnkit.atoms import relax_to_minimum
    from srxnkit.geometry import embed_graph
    from srxnkit.surfaces import find_dangling_bonds, find_groups
    slab = fcc111("Cu", (2, 2, 3), vacuum=7.0)
    slab.positions[0, 0] = NAN
    _refuses(lambda: find_dangling_bonds(slab))
    _refuses(lambda: find_groups(slab))
    _refuses(lambda: relax_to_minimum(Atoms("Cu2", HOLE), EMT()))
    _refuses(lambda: embed_graph(HOLE, HH, BOND, [1]))
    _refuses(lambda: embed_graph(PAIR, ["H"], BOND, [1]))
    _refuses(lambda: embed_graph(PAIR, HH, {(0, 5)}, [1]))
    _refuses(lambda: embed_graph(NONE, [], set(), []))


def test_searches_and_paths_refuse_what_they_cannot_start_from():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.atoms import minimum_energy_path, relax_to_minimum
    from srxnkit.surfaces.orientations import orientations
    from srxnkit.surfaces.starts import binding_alternatives
    a, b = Atoms("Cu2", [[0, 0, 0], [2.2, 0, 0]]), Atoms("Cu2", [[0, 0, 0], [0, 2.2, 0]])
    a.calc = EMT()
    for wrong in (dict(max_bands=0), dict(interpolation="none"), dict(refine="none"),
                  dict(refine_start="none"), dict(relabel="none"), dict(rigid="none at all"),
                  dict(active=[]), dict(active=[2])):
        _refuses(lambda wrong=wrong: minimum_energy_path(a, b, **wrong))
    _refuses(lambda: minimum_energy_path(a, a.copy()))
    _refuses(lambda: minimum_energy_path(a, Atoms("Cu3", np.eye(3) * 3)))
    _refuses(lambda: minimum_energy_path(a, Atoms("CuAu", b.positions)))
    moved = b.copy()
    moved.positions[0] += 0.5
    _refuses(lambda: minimum_energy_path(a, moved, active=[1]))
    held = a.copy()
    held.calc = EMT()
    held.set_constraint(FixAtoms([0, 1]))
    _refuses(lambda: relax_to_minimum(held))
    _refuses(lambda: relax_to_minimum(b))                    # no calculator
    _refuses(lambda: orientations(tilts_deg=(120.0,)))
    _refuses(lambda: orientations(azimuth_step_deg=-30.0))
    _refuses(lambda: binding_alternatives("none", 2))
