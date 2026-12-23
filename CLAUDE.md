# srxnkit: working rules

- **Rule held by a test**: each layer imports only the layers before it in
  `srxnkit.LAYERS` (`tests/test_layers.py`).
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
  - never bare `git stash`;
  - never `git add -A` on a shared checkout;
  - commit trailer `Assisted-by: Claude Code, <model> (<scope>)`, never
    Co-Authored-By.
- Ask before installing packages or downloading anything.
