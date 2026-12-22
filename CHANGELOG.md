# Changelog

## Unreleased

### Added

- The scaffold: the layers as subpackages, lowest first in
  `srxnkit.LAYERS`, each stating what it will hold; `tests/test_layers.py`
  (each layer imports only the layers below it); CI running ruff and the
  tests on Python 3.10 and 3.12; contribution guidelines, issue forms and a
  pull request template. Licensed LGPL-2.1-or-later.
