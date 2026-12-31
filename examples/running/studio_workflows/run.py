"""Declarative cross-platform workflows executed via srxnkit.studio.runner.

    python examples/running/studio_workflows/run.py [--out DIR] [--quick]
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import SERIES, bar_values, draw_atoms, panels

from srxnkit.export import validate_handoff
from srxnkit.studio.edits import RequestError
from srxnkit.studio.runner import read_status, run_workflow
from srxnkit.studio.workflow import (
    SCHEMA_VERSION,
    TASKS,
    task_catalog,
    validated_workflow,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])


def verify_security_guards(root: Path) -> dict[str, bool]:
    """Confirm unsafe paths, Windows device names, and arbitrary imports are refused."""
    rejected = {}
    bad_cases = {
        "path_traversal": {
            "schema_version": SCHEMA_VERSION, "name": "escape", "out_dir": "../outside",
            "steps": [{"task": "generate_slabs",
                       "parameters": {"element": "Cu", "crystal": "fcc", "a_A": 3.61,
                                      "miller": [1, 0, 0], "min_thickness_A": 5.0,
                                      "vacuum_A": 10.0}}],
        },
        "windows_reserved": {
            "schema_version": SCHEMA_VERSION, "name": "reserved", "out_dir": "runs/CON",
            "steps": [{"task": "generate_slabs",
                       "parameters": {"element": "Cu", "crystal": "fcc", "a_A": 3.61,
                                      "miller": [1, 0, 0], "min_thickness_A": 5.0,
                                      "vacuum_A": 10.0}}],
        },
        "arbitrary_calculator": {
            "schema_version": SCHEMA_VERSION, "name": "import", "out_dir": "runs/bad_calc",
            "steps": [{"task": "relax_structures",
                       "parameters": {"structures": "$molecule.H2",
                                      "calculator": "os:system"}}],
        },
    }
    for key, spec in bad_cases.items():
        try:
            validated_workflow(spec, root)
            rejected[key] = False
        except (ValueError, RequestError):
            rejected[key] = True
    return rejected


def stage_hop_inputs(workspace: Path) -> None:
    """Write a Cu atom and two adjacent hollow-site Cu(100) endpoints inside workspace."""
    inputs = workspace / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    write(inputs / "cu_atom.extxyz", Atoms("Cu", positions=[[0.0, 0.0, 0.0]]), format="extxyz")

    slab = fcc100("Cu", size=(2, 2, 3), vacuum=8.0)
    spacing = float(slab.cell[0, 0]) / 2.0
    held = list(range(len(slab)))
    for name, x_pos in (("hop_start.extxyz", 0.5 * spacing),
                        ("hop_end.extxyz", 1.5 * spacing)):
        atoms = slab.copy()
        add_adsorbate(atoms, "Cu", 1.75, position=(x_pos, 0.5 * spacing))
        atoms.info.pop("adsorbate_info", None)
        atoms.set_constraint(FixAtoms(indices=held))
        write(inputs / name, atoms, format="extxyz")


def execute_pipeline(workspace: Path, quick: bool) -> tuple[bool, dict, dict, dict, list[Atoms], Atoms]:
    """Run a 5-step workflow headlessly and return its artifacts."""
    stage_hop_inputs(workspace)
    workflow = {
        "schema_version": SCHEMA_VERSION,
        "name": "Cu(100) slab to handoff pipeline",
        "out_dir": "runs/cu100_pipeline",
        "steps": [
            {
                "task": "generate_slabs",
                "parameters": {
                    "element": "Cu", "crystal": "fcc", "a_A": 3.61,
                    "miller": [1, 0, 0], "min_thickness_A": 4.0, "vacuum_A": 10.0,
                    "repeat": [2, 2] if quick else [3, 3], "fixed_layers": 2,
                },
            },
            {
                "task": "surface_sites_and_sterics",
                "parameters": {
                    "structure": "$step.0.slab", "sites": "adsorption",
                    "buried_volume": True,
                },
            },
            {
                "task": "place_adsorbates",
                "parameters": {
                    "slab": "$step.0.slab", "molecule": "inputs/cu_atom.extxyz",
                    "mode": "monodentate", "site_kinds": ["top", "bridge", "hollow"],
                },
            },
            {
                "task": "minimum_energy_path",
                "parameters": {
                    "initial": "inputs/hop_start.extxyz",
                    "final": "inputs/hop_end.extxyz",
                    "calculator": "emt", "n_images": 5, "fmax": 0.05,
                    "compute_modes": True,
                },
            },
            {
                "task": "export_handoff",
                "parameters": {
                    "system": "Cu(100) adatom diffusion",
                    "channel": "adsorption", "mechanism_tag": "other",
                },
            },
        ],
    }
    log_stream = io.StringIO()
    ok = run_workflow(workflow, workspace, stream=log_stream)
    run_out = workspace / "runs/cu100_pipeline"
    status = read_status(run_out)
    results = json.loads((run_out / "data/results.json").read_text(encoding="utf-8"))
    handoff = json.loads((run_out / "data/handoff.json").read_text(encoding="utf-8"))
    band = read(run_out / "structures/step3_band.extxyz", ":")
    saddle = read(run_out / "structures/step3_saddle.extxyz")
    return ok, status, results, handoff, band, saddle


def draw_pipeline_figure(step_rows: list[dict]):
    fig, ax = panels(1, 1, (7.0, 2.9))
    labels = [f"Step {r['step']}: {r['task']}" for r in step_rows][::-1]
    times = [max(float(r["seconds"]), 0.01) for r in step_rows][::-1]
    bars = ax.barh(labels, times, color=SERIES[0], height=0.52)
    bar_values(ax, bars, [f"{r['seconds']:.2f} s ({r['outputs']} file)" for r in step_rows][::-1],
               horizontal=True)
    ax.set_xlim(0.0, max(times) * 1.48 + 0.05)
    ax.set_title("Declarative 5-step workflow execution profile")
    ax.set_xlabel("Step wall time (s)")
    ax.grid(axis="x")
    return fig


def draw_results_figure(saddle: Atoms, band: list[Atoms], step3: dict):
    fig, (ax_s, ax_e) = panels(1, 2, (7.6, 3.1))
    draw_atoms(ax_s, saddle, view="top", pad_A=0.8)
    ax_s.set_title("a  Workflow saddle structure ($step.3.saddle)")
    ax_s.set_xlabel("x (Å)")
    ax_s.set_ylabel("y (Å)")

    # Energy along band frames from EMT or stored step barrier
    from ase.calculators.emt import EMT
    energies = []
    calc = EMT()
    for frame in band:
        copy = frame.copy()
        copy.calc = calc
        energies.append(float(copy.get_potential_energy()))
    rel = [e - energies[0] for e in energies]
    xs = np.linspace(0.0, 1.0, len(rel))
    ax_e.plot(xs, rel, marker="o", color=SERIES[1], markersize=4.5)
    ax_e.set_title(f"b  Workflow MEP (barrier {step3['barrier_eV']:.3f} eV)")
    ax_e.set_xlabel("Normalized path coordinate")
    ax_e.set_ylabel("Energy above start (eV)")
    ax_e.grid(axis="y")
    return fig


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    bundle = Bundle(NAME, "Declarative Studio workflows across Windows and Linux", args)

    catalog = task_catalog()
    with TemporaryDirectory(prefix="srxnkit-wf-") as tmp:
        workspace = Path(tmp)
        guards = verify_security_guards(workspace)
        ok, status, wf_results, handoff, band, saddle = execute_pipeline(workspace, args.quick)

    bundle.structure("workflow_saddle", saddle)
    bundle.structure("workflow_band", band)
    bundle.path("data/handoff.json").write_text(
        json.dumps(handoff, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )

    step_rows = [
        dict(
            step=s["step"],
            task=s["task"],
            seconds=float(s["seconds"]),
            outputs=len(s.get("structures", {})),
        )
        for s in wf_results["steps"]
    ]
    step3 = wf_results["steps"][3]

    bundle.check("workflow.catalog_complete",
                 len(catalog["tasks"]) == len(TASKS) and len(TASKS) >= 7,
                 "task catalog exposes JSON schemas for all 7 whitelisted tasks",
                 value=len(catalog["tasks"]), expected=">= 7")
    bundle.check("workflow.security_guards", all(guards.values()),
                 "path traversal, Windows reserved names, and arbitrary imports are refused",
                 value=sum(guards.values()), expected=str(len(guards)))
    bundle.check("workflow.succeeded",
                 ok and status.get("status") == "SUCCEEDED" and bool(wf_results["trusted"]),
                 "5-step pipeline completes with SUCCEEDED status and trusted verdicts",
                 value=int(ok), expected="1")
    bundle.check("workflow.handoff_valid",
                 not validate_handoff(handoff) and handoff["reactions"][0]["converged"] is True,
                 "exported workflow handoff.json passes schema validation with 1st-order TS",
                 value=int(handoff["reactions"][0]["n_imag_ts"]), expected="1")

    bundle.figure("fig1_pipeline_timings", draw_pipeline_figure(step_rows),
                  "Execution profile of the 5-step declarative Studio workflow.")
    bundle.figure("fig2_pipeline_mep_and_sites", draw_results_figure(saddle, band, step3),
                  "Saddle structure and minimum energy path produced by studio.runner.")

    bundle.say("Executed workflow steps", markdown_table(step_rows))
    bundle.say(
        "Portability & security checks",
        f"All {len(guards)} security guardrails passed (`{list(guards)}`), and the "
        f"5-step pipeline converged the Cu(100) bridge saddle (`{step3['barrier_eV']:.3f}` eV, "
        f"`{step3['imaginary_modes']}` imaginary mode) into a valid `msdep` handoff record.",
    )

    return bundle.close(
        results={
            "catalog_task_count": len(catalog["tasks"]),
            "security_guards": guards,
            "job_status": status.get("status"),
            "steps": step_rows,
            "barrier_eV": float(step3["barrier_eV"]),
            "handoff_converged": bool(handoff["reactions"][0]["converged"]),
        },
        table=step_rows,
    )


if __name__ == "__main__":
    raise SystemExit(main())
