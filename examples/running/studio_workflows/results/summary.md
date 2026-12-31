# Declarative Studio workflows across Windows and Linux

All checks passed: **yes**.

## Executed workflow steps

| step | task | seconds | outputs |
|---|---|---|---|
| 0 | generate_slabs | 0.280 | 2 |
| 1 | surface_sites_and_sterics | 0.840 | 1 |
| 2 | place_adsorbates | 0.160 | 2 |
| 3 | minimum_energy_path | 1.360 | 4 |
| 4 | export_handoff | 0.020 | 0 |

## Portability & security checks

All 3 security guardrails passed (`['path_traversal', 'windows_reserved', 'arbitrary_calculator']`), and the 5-step pipeline converged the Cu(100) bridge saddle (`0.431` eV, `1` imaginary mode) into a valid `msdep` handoff record.

## Figures

![Execution profile of the 5-step declarative Studio workflow.](figures/fig1_pipeline_timings.png)

*Execution profile of the 5-step declarative Studio workflow.*

![Saddle structure and minimum energy path produced by studio.runner.](figures/fig2_pipeline_mep_and_sites.png)

*Saddle structure and minimum energy path produced by studio.runner.*

## Checks

| check | result | what |
|---|---|---|
| workflow.catalog_complete | PASS | task catalog exposes JSON schemas for all 7 whitelisted tasks |
| workflow.security_guards | PASS | path traversal, Windows reserved names, and arbitrary imports are refused |
| workflow.succeeded | PASS | 5-step pipeline completes with SUCCEEDED status and trusted verdicts |
| workflow.handoff_valid | PASS | exported workflow handoff.json passes schema validation with 1st-order TS |
