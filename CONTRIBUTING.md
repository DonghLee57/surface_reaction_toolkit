# Contributing to srxnkit

Issues and pull requests are welcome. By contributing you agree that your
contribution is licensed under the LGPL-2.1-or-later license of this
repository.

## Before you open a pull request

- Open an issue first for anything larger than a fix, so that the design
  can be agreed before the code is written.
- **Scope check**: a pull request that adds thermochemistry,
  microkinetics, grand canonical or kinetic Monte Carlo (GCMC, kMC) or
  multi-cycle deposition loops is out of scope for `srxnkit` and should
  target `msdep` instead. The boundary is below.
- One change per pull request, with its tests. A test holds something no other test
  does; cases that take milliseconds go into one with `every` (`tests/every_case.py`),
  those of a second or more into `pytest.mark.parametrize`.
- `python -m pytest -q -n auto` and `python -m ruff check srxnkit tests`
  pass (CI runs both). ruff is pinned to 0.16.4.

## Scope

- **In `srxnkit`**: analysis of reactions on a potential energy surface:
  numerics, validation by verdicts, symmetry, bond graphs and chemical
  roles, reaction families and steps without templates, structures from
  graphs, searches for saddles and paths, vibrational modes and descents,
  slabs, sites, coordination and placements, geometric checks of steric
  fit and of the sites a precursor reaches, and structure matching.
- **In `msdep`, or another package built on srxnkit**: thermochemistry
  (partition functions, free energies, chemical potentials), rate
  constants, microkinetics, grand canonical and kinetic Monte Carlo,
  deposition cycles with their growth and selectivity, and process
  simulation.

`tests/test_scope.py` keeps these words the same in every document and
looks for names of the second kind in the package.
[docs/MSDEP_HANDOFF.md](docs/MSDEP_HANDOFF.md) says what `msdep` builds
on.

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

A pull request becomes one commit on `main`: it is merged by squashing, with
its title as the subject. Commit within the branch as often as you like.
