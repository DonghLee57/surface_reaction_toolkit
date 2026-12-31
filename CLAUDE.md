# srxnkit: working rules

- **Rule held by a test**: each layer imports only the layers before it in
  `srxnkit.LAYERS` (`tests/test_layers.py`).
- **Scope boundary** (`tests/test_scope.py`):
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
  - Before adding a new module or feature, verify it belongs to PES
    reaction/structure/geometry analysis. If it requires
    temperature/pressure ensembles, chemical potentials, rate laws, or
    time-evolving deposition cycles, it belongs in `msdep`, not `srxnkit`.
  - `docs/MSDEP_HANDOFF.md` says what `msdep` imports.
- **General code**:
  - library code works for any crystal, surface or molecule, and is reduced
    by symmetry;
  - symmetry operations are passed as data;
  - no example-only logic in the package.
- **Names** say the physical quantity or the method, never a process code
  (no route, anchor, gate or stage names).
- **Spelling**: American English. Repository text is in English.
- **Tests and lint**:
  - `PYTHONPATH="$PWD" python -m pytest -q -n auto`
  - `python -m ruff check srxnkit tests`; ruff is pinned to 0.16.4.
- **Git**:
  - commit, merge or push only when asked;
  - one commit on `main` for each pull request: merge with
    `gh pr merge N --squash`, never `--merge` or `--rebase`; its subject is
    the title of the pull request, and its message keeps the trailer below;
  - the commits before 2026-12-30, which the documents, `msdep` and earlier
    results name, are on no branch: `git fetch origin refs/pull/66/head`;
  - never bare `git stash`;
  - never `git add -A` on a shared checkout;
  - commit trailer `Assisted-by: Claude Code, <model> (<scope>)`, never
    Co-Authored-By.
- Ask before installing packages or downloading anything.
