## What this changes

<!-- One change per pull request. Link the issue: "Closes #..." -->

## How it is checked

<!-- The tests added or changed; for a method, the known answer or the
independent verdict a result is judged by. -->

## Checklist

- [ ] `python -m pytest -q -n auto` passes
- [ ] `python -m ruff check srxnkit tests` passes
- [ ] New code sits in the lowest layer that can hold it and imports only layers below
- [ ] The code is general (any molecule, crystal or surface), with no example-only logic
- [ ] Names say the quantity or the method; American spelling
- [ ] `CHANGELOG.md` has an entry under Unreleased
- [ ] The code is my own or carries its source and a license compatible with LGPL-2.1-or-later
