# 10 — Declarative Studio workflows across Windows and Linux

`srxnkit.studio` (`python -m srxnkit.studio`) edits structures in the browser and
assembles multi-step pipelines as plain JSON data (`srxnkit.studio.workflow.SCHEMA_VERSION`,
`"srxnkit.workflow.v1"`). The exact same `workflow.json` runs without a browser
on Windows and Linux through `srxnkit.studio.runner`:

```sh
python -m srxnkit.studio.runner workflow.json
```

## How the pipeline stays portable and safe

* **Whitelisted task catalog** (`srxnkit.studio.workflow.TASKS`,
  `srxnkit.studio.workflow.task_catalog`): every step names one verified
  operation (`generate_slabs`, `surface_sites_and_sterics`, `place_adsorbates`,
  `reaction_network`, `relax_structures`, `minimum_energy_path`,
  `export_handoff`) and passes later steps its structures through `$step.k.name`
  references.
* **Path & platform guardrails** (`srxnkit.studio.workflow.validated_workflow`):
  all paths use relative `/` separators, and traversal (`..`), Windows reserved
  device names (`CON`, `NUL`), or arbitrary Python module imports in calculator
  strings are refused before anything runs.

## What runs

1. Verifies that `validated_workflow` rejects path traversal, reserved folder
   names, and arbitrary module-import calculator specs.
2. Runs a 5-step pipeline with `srxnkit.studio.runner.run_workflow` (`generate_slabs`
   $\to$ `surface_sites_and_sterics` $\to$ `place_adsorbates` $\to$
   `minimum_energy_path` $\to$ `export_handoff`) on Cu(100) with EMT, confirming
   that `job_status.json` reaches `SUCCEEDED` and `data/handoff.json` validates.

## Run

```sh
python examples/10_declarative_studio_workflows/run.py --quick
python examples/10_declarative_studio_workflows/run.py --out runs/studio_workflow_demo
```
