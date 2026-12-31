"""A workflow: steps of srxnkit written down as data, and what is allowed in one.

    TASKS                what a step can be, with the schema of its parameters
    task_catalog         the same for a page that draws forms of it
    validated_workflow   a workflow checked, with every default filled in

A workflow is a JSON object that runs the same on Windows and Linux, since every path in it
is relative to the folder of the workspace and written with ``/``::

    {"schema_version": "srxnkit.workflow.v1", "name": "Cu(100)", "out_dir": "runs/cu100",
     "steps": [{"task": "generate_slabs", "parameters": {"element": "Cu", "crystal": "fcc",
                                                         "a_A": 3.61, "miller": [1, 0, 0]}},
               {"task": "surface_sites_and_sterics",
                "parameters": {"structure": "$step.0.slab"}}]}

A structure is a file (``slabs/a.extxyz``), what an earlier step made (``$step.0.slab``,
steps counted from 0), or a small molecule known to ASE (``$molecule.CO``).  ``[2]`` after a
file or a step's structure takes its third frame.

Nothing here runs a program: a step is one of :data:`TASKS`, its parameters are numbers,
choices and names, and a calculator is one of :data:`CALCULATORS` by name.  A module to
import or a file of weights, both of which can hold a program, are refused.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .edits import STRUCTURE_SUFFIXES, path_below

__all__ = ["CALCULATORS", "SCHEMA_VERSION", "TASKS", "check_calculator", "split_frame",
           "task_catalog", "validated_workflow"]

SCHEMA_VERSION = "srxnkit.workflow.v1"
#: the calculators a workflow may name, and the package each needs
CALCULATORS = {"emt": "ase", "sevennet": "sevenn", "mace": "mace", "chgnet": "chgnet",
               "mattersim": "mattersim"}
#: what to offer for each of them
EXAMPLES = {"emt": "emt", "sevennet": "sevennet:7net-omni", "mace": "mace:medium",
            "chgnet": "chgnet", "mattersim": "mattersim"}
MAX_STEPS = 50
#: letters and digits; a dot only before a digit, so no name of a file with an ending
_MODEL = re.compile(r"[A-Za-z0-9][\w+-]*(\.\d[\w+-]*)*", re.ASCII)
_REFERENCE = re.compile(r"\$step\.(\d{1,3})\.(\w+)")
_MOLECULE = re.compile(r"\$molecule\.(\w+)")
_FRAME = re.compile(r"(.+)\[(\d{1,6})\]")
#: one folder of ``out_dir``: a name both systems take
_FOLDER = re.compile(r"\w[\w .()+=,-]*(?<![ .])")
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def _structure(title: str, **more: Any) -> dict:
    return dict(type="string", format="structure", title=title, **more)


def _number(title: str, default: float | None = None, low: float = 0.0,
            high: float = 1e6, **more: Any) -> dict:
    """A number above ``low``."""
    out = dict(type="number", title=title, exclusiveMinimum=low, maximum=high, **more)
    return out if default is None else dict(out, default=default)


def _whole(title: str, default: int | None = None, low: int = 0, high: int = 10**6,
           **more: Any) -> dict:
    out = dict(type="integer", title=title, minimum=low, maximum=high, **more)
    return out if default is None else dict(out, default=default)


def _choice(title: str, choices: tuple, default: str | None = None, **more: Any) -> dict:
    out = dict(type="string", title=title, enum=list(choices), **more)
    return out if default is None else dict(out, default=default)


def _yes(title: str, default: bool, **more: Any) -> dict:
    return dict(type="boolean", title=title, default=default, **more)


def _list(title: str, items: dict, low: int = 1, high: int = 50, **more: Any) -> dict:
    return dict(type="array", title=title, items=items, minItems=low, maxItems=high, **more)


def _text(title: str, pattern: str = r"[^\x00-\x1f]*", **more: Any) -> dict:
    return dict(type="string", title=title, pattern=pattern, maxLength=200, **more)


_WORKERS = _whole("Processes", 1, 1, 64)
_GROUP = _text("Surface group, parent-terminal", r"[A-Z][a-z]?-[A-Z][a-z]?", default="O-H")
_CHARGES = dict(type="object", additionalProperties=dict(type="number", minimum=-9, maximum=9))
_DEVICE = _choice("Device", ("auto", "cpu", "cuda"), "auto")


def _calculator(title: str, **more: Any) -> dict:
    return dict(_text(title, r"[\w.+:-]+", **more), format="calculator")


#: every task: ``parameters`` as JSON Schema has them, those a page shows at once (``main``),
#: the ``required`` ones, and ``outputs``, the structures a later step can take
TASKS: dict[str, dict] = {
    "generate_slabs": dict(
        title="Slabs of a crystal",
        summary="Every distinct termination of a plane, with its polarity and symmetry.",
        parameters=dict(
            bulk=_structure("Crystal from a file"),
            element=_text("or element or formula", r"([A-Z][a-z]?\d*)+"),
            crystal=_choice("Crystal structure", (
                "fcc", "bcc", "hcp", "sc", "diamond", "zincblende", "rocksalt",
                "cesiumchloride", "fluorite", "wurtzite")),
            a_A=_number("Lattice constant a, Å", high=100.0),
            c_A=_number("Lattice constant c, Å", high=100.0),
            miller=_list("Miller indices", _whole("", low=-20, high=20), 3, 3,
                         default=[1, 0, 0]),
            min_thickness_A=_number("Least thickness, Å", 8.0, high=200.0),
            vacuum_A=_number("Vacuum, Å", 14.0, high=300.0),
            repeat=_list("Surface cell, repeats", _whole("", low=1, high=20), 2, 2,
                         default=[1, 1]),
            fixed_layers=_whole("Atomic planes held from below", 0, high=100),
            oxidation_states=dict(_CHARGES, title="Oxidation states (Mg=2, O=-2)"),
            termination=_whole("Termination passed on", 0, high=100),
            max_terminations=_whole("Terminations at most", 10, 1, 100)),
        main=("bulk", "element", "crystal", "a_A", "miller", "min_thickness_A", "vacuum_A",
              "repeat", "fixed_layers"),
        required=("miller", "min_thickness_A", "vacuum_A"),
        outputs=dict(slab="the termination passed on", slabs="every termination")),
    "surface_sites_and_sterics": dict(
        title="Sites, coordination and room",
        summary="Sites by symmetry, coordination numbers, and what a probe can reach.",
        parameters=dict(
            structure=_structure("Slab"),
            sites=_choice("Sites", ("adsorption", "dangling_bonds", "groups"), "adsorption"),
            group=_GROUP,
            valences=dict(_CHARGES, title="Bonds of each element (Si=4, O=2)"),
            buried_volume=_yes("Buried volume of each distinct site", False),
            sphere_radius_A=_number("Its sphere, Å", 3.5, high=20.0),
            probe=_structure("Molecule that comes to the sites", molecule=True),
            probe_atom=_whole("Its atom that binds"),
            occupied=_whole("Sites an inhibitor holds"),
            orientation_tries=_whole("Orientations tried", 24, 1, 5000)),
        main=("structure", "sites", "probe"),
        required=("structure",),
        outputs=dict(structure="the slab, coordination numbers with it")),
    "place_adsorbates": dict(
        title="Adsorbates on a slab",
        summary="Every symmetry-distinct start of a molecule, with how many each stands for.",
        parameters=dict(
            slab=_structure("Slab"),
            molecule=_structure("Molecule", molecule=True),
            mode=_choice("Adsorption", ("monodentate", "bidentate", "dissociated", "coverage"),
                         "monodentate"),
            binding=_whole("Atom of the molecule that binds", 0),
            site_kinds=_list("Sites", _choice("", ("top", "bridge", "hollow", "dangling",
                                                   "group")), 1, 5,
                             default=["top", "bridge", "hollow"]),
            group=_GROUP,
            height_A=_number("Height, Å (empty: a bond length)", high=20.0),
            tilts_deg=_list("Tilts, degrees", dict(type="number", minimum=0, maximum=180), 1, 20,
                            default=[0.0]),
            donors=_list("Two binding atoms (bidentate)", _whole(""), 2, 2),
            distance_tol_A=_number("Misfit of the two, Å (bidentate)", 0.4, high=5.0),
            fragments=_list("Atoms it splits into (dissociated)",
                            _text("", r"[A-Z][a-z]?"), 1, 6),
            count=_whole("Molecules in the cell (coverage)", 1, 1, 24),
            min_distance_A=_number("Least distance of two, Å (coverage, dissociated)",
                                   high=100.0),
            n_workers=_WORKERS),
        main=("slab", "molecule", "mode", "binding", "site_kinds"),
        required=("slab",),
        outputs=dict(candidates="every candidate, a frame each", first="the first candidate")),
    "reaction_network": dict(
        title="Reaction network",
        summary="States and steps from bonds alone, each state with a structure.",
        parameters=dict(
            mode=_choice("Reaction", ("half_reaction", "coreactant", "decomposition",
                                      "gas_phase"), "half_reaction"),
            slab=_structure("Slab"),
            molecule=_structure("Precursor, co-reactant or gas molecule", molecule=True),
            second_molecule=_structure("Second gas molecule", molecule=True),
            group=_GROUP,
            center=_text("Center: element, or atom number (decomposition)",
                         r"[A-Z][a-z]?|\d{1,6}"),
            side=_choice("Side of the slab", ("top", "bottom"), "top"),
            families=_choice("Steps", ("default", "bond_change"), "default"),
            max_depth=_whole("Steps from the start", 1, 1, 6),
            max_states=_whole("States at most", 2000, 1, 50000),
            reach_A=_number("Neighbors that react with each other, Å", high=20.0),
            use_roles=_yes("Use the roles kept with the slab", True),
            include_radicals=_yes("Radicals too (decomposition, gas)", False),
            divalent=_list("Elements that may keep two bonds (gas: Si for silylenes)",
                           _text("", r"[A-Z][a-z]?"), 1, 6),
            embed_structures=_yes("Build a structure of each state", True),
            n_workers=_WORKERS),
        main=("mode", "slab", "molecule", "max_depth"),
        required=("mode",),
        outputs=dict(structures="a structure of each state, a frame each")),
    "network_barriers": dict(
        title="Barriers of a network",
        summary="The states of a network relaxed, and a band on each of its steps.",
        parameters=dict(
            step=_whole("Step that made the network (empty: the last)"),
            calculator=_calculator("Calculator", default="emt"),
            refine_calculator=_calculator("Accurate calculator for the saddles"),
            device=_DEVICE,
            max_step_eV=_number("Steps uphill by more get no band, eV", 1.0, high=100.0),
            max_level_eV=_number("Nor states higher above the start, eV", high=100.0),
            bands=_yes("Bands (off: only the energies of the states)", True),
            connect_intermediates=_yes("Look for the steps between where one band is not "
                                       "enough (slow)", False),
            n_images=_whole("Images between the ends", 7, 1, 64),
            fmax=_number("Largest force on a band, eV/Å", 0.05, high=10.0),
            max_steps=_whole("Steps of a band at most", 2000, 1, 100000),
            relax_fmax=_number("Largest force of a state, eV/Å", 0.01, high=10.0),
            identity=_choice("Same minimum when alike in", ("positions", "bond_graph"),
                             "positions"),
            n_workers=_WORKERS),
        main=("step", "calculator", "max_step_eV", "n_images"),
        required=("calculator",),
        outputs=dict(states="the states that are minima, a frame each")),
    "relax_structures": dict(
        title="Relax",
        summary="Each structure to a true minimum; those that end alike are merged.",
        parameters=dict(
            structures=_structure("Structures, every frame"),
            slab=_structure("Clean slab they stand on (reads the sites back)"),
            calculator=_calculator("Calculator", default="emt"),
            device=_DEVICE,
            fmax=_number("Largest force, eV/Å", 0.02, high=10.0),
            max_steps=_whole("Steps at most", 2000, 1, 100000),
            check_modes=_yes("Count imaginary modes", False),
            n_workers=_WORKERS),
        main=("structures", "slab", "calculator", "fmax"),
        required=("structures", "calculator"),
        outputs=dict(relaxed="the distinct minima, a frame each",
                     lowest="the lowest minimum")),
    "minimum_energy_path": dict(
        title="Minimum energy path",
        summary="A band between two minima, its saddle, the modes and both descents.",
        parameters=dict(
            initial=_structure("Start"), final=_structure("End"),
            calculator=_calculator("Calculator", default="emt"),
            refine_calculator=_calculator("Accurate calculator for the saddle"),
            device=_DEVICE,
            n_images=_whole("Images between the ends", 7, 1, 64),
            interpolation=_choice("First images", ("idpp", "linear", "fragments", "fsm", "gsm"),
                                  "idpp"),
            fmax=_number("Largest force on the band, eV/Å", 0.05, high=10.0),
            max_steps=_whole("Steps at most", 2000, 1, 100000),
            relax_ends=_yes("Relax both ends first", True),
            relax_fmax=_number("Largest force at the ends, eV/Å", 0.01, high=10.0),
            identity=_choice("Same minimum when alike in", ("positions", "bond_graph"),
                             "positions"),
            compute_modes=_yes("Modes of the saddle and of the ends", True)),
        main=("initial", "final", "calculator", "n_images", "fmax"),
        required=("initial", "final", "calculator"),
        outputs=dict(band="the band", saddle="the saddle", initial="the start, relaxed",
                     final="the end, relaxed")),
    "export_handoff": dict(
        title="File for msdep",
        summary="The paths and networks of the steps before, in data/handoff.json.",
        parameters=dict(
            system=_text("System", default="srxnkit workflow"),
            level_of_theory=_text("Level of theory (empty: the calculator)"),
            channel=_choice("Channel", ("a_exchange", "b_clean", "decomp", "impurity_burn",
                                        "adsorption", "desorption"), "a_exchange"),
            precursor=_text("Precursor"), reactant=_text("Co-reactant"),
            surface_model=_text("Model of the surface"),
            mechanism_tag=_choice("Mechanism of the paths", (
                "protonolysis", "beta_h_imine", "gamma_h_alkene", "alpha_h_carbide",
                "metallaziridine", "cn_co_cleavage", "homolysis", "tfmc_discovered", "other"),
                "other"),
            count_ways=_yes("Count the equivalent ways of a path (slow on a slab)", False),
            step=_whole("Only this step (empty: all before)")),
        main=("system", "channel"),
        required=("system", "channel"), outputs={}),
}


def task_catalog() -> dict:
    """:data:`TASKS` with ``properties`` as JSON Schema, and which calculators are
    installed, found without importing any."""
    return dict(
        schema_version=SCHEMA_VERSION,
        tasks=[dict(name=name, title=task["title"], summary=task["summary"],
                    schema=dict(type="object", properties=task["parameters"],
                                required=list(task["required"]), additionalProperties=False),
                    main=list(task["main"]), outputs=task["outputs"]) for name, task in TASKS.items()],
        calculators=[dict(name=name, spec=EXAMPLES[name], package=package,
                          available=_installed(package))
                     for name, package in CALCULATORS.items()])


def _installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def check_calculator(spec: str) -> None:
    """Refuse a ``spec`` that is not one of :data:`CALCULATORS` with, at most, the name of
    a model: :func:`srxnkit.atoms.load_umlip` would also import any module, or read weights
    from any file."""
    backend, colon, model = spec.partition(":")
    if backend not in CALCULATORS:
        raise ValueError(f"no calculator {spec!r}: one of {', '.join(CALCULATORS)}")
    if colon and (backend == "emt" or not _MODEL.fullmatch(model) or Path(model).exists()):
        raise ValueError(f"{spec!r}: after the colon goes the name of a model, not a file")
    if not _installed(CALCULATORS[backend]):
        raise ValueError(f"{backend} needs the package {CALCULATORS[backend]!r}, which is not "
                         "installed")


def split_frame(text: str) -> tuple[str, int | None]:
    """``("a.extxyz", 2)`` of ``"a.extxyz[2]"``; ``None`` where no frame is given."""
    found = _FRAME.fullmatch(text)
    if found and (found[1].startswith("$") or found[1].lower().endswith(STRUCTURE_SUFFIXES)):
        return found[1], int(found[2])
    return text, None


def _relative(root: Path, text: str) -> Path:
    """A path of a workflow, below ``root`` and written so that every system reads it."""
    path = path_below(root, text)
    if "\\" in text:
        raise ValueError(f"{text!r}: write paths with /")
    return path


def _check_structure(value: str, schema: Mapping, root: Path, before: list) -> None:
    """Whether ``value`` names a structure that is there, or will be."""
    name, _ = split_frame(value)
    if name.startswith("$"):
        made, molecule = _REFERENCE.fullmatch(name), _MOLECULE.fullmatch(name)
        if made:
            k, output = int(made[1]), made[2]
            if k >= len(before):
                raise ValueError(f"{value!r}: only steps before this one have made something")
            if output not in TASKS[before[k]]["outputs"]:
                raise ValueError(f"{value!r}: step {k}, {before[k]}, makes "
                                 f"{', '.join(TASKS[before[k]]['outputs']) or 'no structure'}")
        elif molecule and schema.get("molecule"):
            from ase.collections import g2
            if molecule[1] not in g2.names:
                raise ValueError(f"ASE knows no molecule {molecule[1]!r}")
        else:
            raise ValueError(f"{value!r} is no structure: a file, $step.<number>.<output>"
                             + (", $molecule.<formula>" if schema.get("molecule") else ""))
        return
    path = _relative(root, name)
    if path.suffix.lower() not in STRUCTURE_SUFFIXES:
        raise ValueError(f"{name}: not a {', '.join(STRUCTURE_SUFFIXES)} file")
    if not path.is_file():
        raise ValueError(f"there is no {name}")


def _check_number(value: Any, schema: Mapping) -> int | float:
    whole = schema["type"] == "integer"
    low, high = schema.get("minimum", schema.get("exclusiveMinimum")), schema["maximum"]
    # the range first: a whole number of JSON can be too long for a float
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not low <= value <= high or ("exclusiveMinimum" in schema and value == low)):
        raise ValueError(f"{value!r} is no number "
                         f"{'above' if 'exclusiveMinimum' in schema else 'from'} {low} to {high}")
    if whole and int(value) != value:
        raise ValueError(f"{value!r} is no whole number")
    return int(value) if whole else float(value)


def _checked(value: Any, schema: Mapping, root: Path, before: list) -> Any:
    """``value`` when it fits ``schema``, of which only what :data:`TASKS` uses is known."""
    kind = schema["type"]
    if kind in ("number", "integer"):
        return _check_number(value, schema)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} is neither true nor false")
        return value
    if kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError(f"{value!r} is no list of {schema['minItems']} to "
                             f"{schema['maxItems']}")
        return [_checked(v, schema["items"], root, before) for v in value]
    if kind == "object":
        if not isinstance(value, dict) or not all(re.fullmatch("[A-Z][a-z]?", k) for k in value):
            raise ValueError(f"{value!r} does not give a number for each element")
        return {k: _checked(v, schema["additionalProperties"], root, before)
                for k, v in value.items()}
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError(f"{value!r} is no short text")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{value!r} is none of {', '.join(schema['enum'])}")
    if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
        raise ValueError(f"{value!r} is not of the form asked for")
    if schema.get("format") == "structure":
        _check_structure(value, schema, root, before)
    elif schema.get("format") == "calculator":
        check_calculator(value)
    return value


def _check_together(task: str, given: Mapping, before: list) -> None:
    """What no single parameter says."""
    def needs(*names: str) -> None:
        missing = [n for n in names if n not in given]
        if missing:
            raise ValueError(f"{', '.join(missing)} needed")
    if task == "generate_slabs":
        if ("bulk" in given) == ("element" in given):
            raise ValueError("give either bulk, a file, or element with crystal and a_A")
        if "element" in given:
            needs("crystal", "a_A")
        if not any(given["miller"]):
            raise ValueError("miller 0 0 0 is no plane")
    elif task == "place_adsorbates":
        if given["mode"] != "dissociated":
            needs("molecule")
        elif "molecule" not in given:
            needs("fragments")
    elif task == "reaction_network":
        needs(*{"gas_phase": ("molecule",), "decomposition": ("slab",)}.get(
            given["mode"], ("slab", "molecule")))
        if given["mode"] == "coreactant" and given.get("center", "Al").isdecimal():
            raise ValueError("center is an element here")
    elif task == "network_barriers":
        chosen = before if "step" not in given else before[given["step"]:given["step"] + 1]
        if "reaction_network" not in chosen:
            raise ValueError("no network was made by "
                             + ("the steps before" if "step" not in given else "that step"))
    elif task == "export_handoff":
        chosen = before if "step" not in given else before[given["step"]:given["step"] + 1]
        if not {"minimum_energy_path", "reaction_network", "network_barriers"} & set(chosen):
            raise ValueError("no path and no network to export among those steps")


def _checked_step(k: int, step: Any, root: Path, before: list) -> dict:
    if (not isinstance(step, dict) or set(step) - {"task", "parameters"}
            or not isinstance(step.get("parameters", {}), dict)):
        raise ValueError(f"step {k}: a step has a task, and parameters, an object")
    task, given = step.get("task"), step.get("parameters", {})
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError(f"step {k}: no task {task!r}: one of {', '.join(TASKS)}")
    schema, out = TASKS[task]["parameters"], {}
    unknown = sorted(set(given) - set(schema))
    if unknown:
        raise ValueError(f"step {k} ({task}): no parameter {', '.join(unknown)}")
    for name, rule in schema.items():
        value = given.get(name, rule.get("default"))
        if value is None:
            if name in TASKS[task]["required"]:
                raise ValueError(f"step {k} ({task}): {name} needed")
            continue
        try:
            out[name] = _checked(value, rule, root, before)
        except ValueError as error:
            raise ValueError(f"step {k} ({task}), {name}: {error}") from None
    try:
        _check_together(task, out, before)
    except ValueError as error:
        raise ValueError(f"step {k} ({task}): {error}") from None
    return dict(task=task, parameters=out)


def _checked_folder(root: Path, out_dir: Any) -> str:
    """``out_dir``, a folder below ``root`` whose name every system takes."""
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir is the folder of the results, runs/<name>")
    _relative(root, out_dir)
    for part in out_dir.split("/"):
        if not _FOLDER.fullmatch(part) or _RESERVED.fullmatch(part):
            raise ValueError(f"out_dir: {part!r} is no name for a folder on every system")
    return out_dir


def validated_workflow(workflow: Any, root: Path) -> dict:
    """``workflow`` with every default filled in, once all of it is found to be allowed.

    A ``ValueError`` says which step and parameter is wrong; a path that leads out of
    ``root`` is a :class:`~srxnkit.studio.edits.RequestError` 403.  Nothing is written.
    """
    if not isinstance(workflow, dict) or workflow.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"a workflow is a JSON object with schema_version {SCHEMA_VERSION!r}")
    unknown = sorted(set(workflow) - {"schema_version", "name", "out_dir", "steps"})
    if unknown:
        raise ValueError(f"a workflow has no {', '.join(unknown)}")
    name, steps = workflow.get("name"), workflow.get("steps")
    if not isinstance(name, str) or not name.strip() or len(name) > 100 or not name.isprintable():
        raise ValueError("a workflow has a name of up to 100 characters")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"a workflow has 1 to {MAX_STEPS} steps")
    out_dir = _checked_folder(root, workflow.get("out_dir"))
    checked: list = []
    for k, step in enumerate(steps):
        checked.append(_checked_step(k, step, root, [s["task"] for s in checked]))
        # what the run writes there, it also deletes when it is run again
        for value in checked[-1]["parameters"].values():
            if isinstance(value, str) and value.startswith(out_dir + "/"):
                raise ValueError(f"step {k}: {value} is in the folder of the results")
    return dict(schema_version=SCHEMA_VERSION, name=name, out_dir=out_dir, steps=checked)
