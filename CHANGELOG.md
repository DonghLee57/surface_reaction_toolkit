# Changelog

## Unreleased

### Added

- The scaffold: the layers as subpackages, lowest first in
  `srxnkit.LAYERS`, each stating what it will hold; `tests/test_layers.py`
  (each layer imports only the layers below it); CI running ruff and the
  tests on Python 3.10 and 3.12; contribution guidelines, issue forms and a
  pull request template. Licensed LGPL-2.1-or-later.
- `srxnkit.numerics`: the shortest periodic image of a displacement in any
  cell (exact in skewed ones, where rounding fractional coordinates is not),
  proper rotations (Rodrigues, onto a direction without mirroring, Kabsch
  without reflection), and the trapezoid rule under either NumPy spelling;
  `srxnkit.numerics.units`: CODATA 2018 constants and the conversions
  between eV, K, THz, bar and amu, the mode energy of a dynamical-matrix
  eigenvalue refusing an imaginary mode.
