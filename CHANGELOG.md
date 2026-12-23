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
- `srxnkit.networks.bond_changes`: elementary steps without reaction
  templates. `enumerate_bond_edits` lists every way to break and form up to
  two bonds each that valence, reach and ring size allow, with exact
  degeneracies; pi bonds are solved for, so additions and insertions need no
  third bond change. `BondChange` applies it to network states, with gas
  molecules reacting on arrival and the surface framework held.
- `srxnkit.geometry`: starting structures from bond graphs over a held
  substrate. `embed_graph` keeps the lengths and angles two graphs share and
  sets contacts by van der Waals radii; `reaction_pairs` builds the reactant
  and product of one step together, from several orientations, and returns
  only pairs whose bonds, handedness and contacts are right.
- `srxnkit.paths.saddle_from_band`: from a band to the saddle that joins its
  ends. A band across which a bond jumps between two images is refined there;
  a stalled saddle search is restarted afresh; a descent that stops at neither
  end is relaxed further before it counts as another minimum. The band, the
  search and the minimizer are passed in as functions.
- `srxnkit.networks.metal_surfaces`: elementary steps over a metal. The
  surface is one bonding partner whatever the site, so that an adsorbate
  leaves a hollow in one change; atop, bridge and hollow sites are assigned to
  each step afterwards.
