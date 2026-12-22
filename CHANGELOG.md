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
- `srxnkit.evidence`: the verdict a check returns (`Verdict`, its
  `Severity`, with `LAW` apart from `FAIL`; what the check is blind to) and
  the `GuardReport` a result carries, which absorbs the reports of the
  results it was built from without lowering their severity;
  `evidence.transitions`: the order of a stationary point, whether a band
  connects its endpoints, a band's start and its climbing image;
  `evidence.modes`: vibrational modes from a finite-displacement Hessian,
  full or partial (an active region), with its asymmetry, numerical zero
  modes, participation and inverse participation, MAC matching and the
  harmonic state energies, refusing to guess how many zero modes to drop;
  `evidence.reduction`: the displacements a symmetric structure needs and
  the force columns rebuilt from them; `evidence.mode_checks`: the verdicts
  on a finished set of modes; `evidence.provenance`: hashes, git state, the
  versions of every loaded package, the ASE calculator and only the
  arguments a run read; `evidence.files`: JSON records written atomically
  that keep their previous revisions.
- `srxnkit.symmetry`: a symmetry operation as data (Cartesian rotation,
  translation and the atom permutation it induces), orbits and stabilizers;
  the space group of a crystal and the layer group of a slab from spglib,
  split into the operations that keep the surface and those that exchange
  its faces, with the point group and primitive lattice; the rotational
  symmetry number of a molecule from its coordinates, robust to relaxation
  noise; and the lattice of adsorption sites on a surface, whose pair
  classes are orbits of pairs and whose supercell permutations reduce
  adsorbate arrangements to orbits with their multiplicities.
