# Contributing to srxnkit

Issues and pull requests are welcome. By contributing you agree that your
contribution is licensed under the LGPL-2.1-or-later license of this
repository.

## Before you open a pull request

- Open an issue first for anything larger than a fix, so that the design
  can be agreed before the code is written.
- One change per pull request, with its tests.
- `python -m pytest -q -n auto` and `python -m ruff check srxnkit tests`
  pass (CI runs both). ruff is pinned to 0.16.4.

## How the code is written

- **Layers**: each subpackage imports only the layers before it in
  `srxnkit.LAYERS`. `tests/test_layers.py` checks this. A new module goes
  in the lowest layer that can hold it.
- **General code**: an algorithm works for any molecule, crystal or
  surface. Symmetry operations are passed as data. Nothing in the package
  is written for one example.
- **Names**: a name says the physical quantity or the method
  (`minimum_energy_path`, `relax_to_minimum`), not a step of a workflow.
- **Evidence**: a result that can be wrong carries the check it was judged
  by (a verdict), made independently of the search that produced it.
- **Spelling**: American English throughout, code and text.

## Commits

Short imperative subjects, scoped like `paths: ...` or `surfaces: ...`.
Work assisted by a code assistant says so in an `Assisted-by:` trailer.
