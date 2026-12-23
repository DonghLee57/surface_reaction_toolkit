# srxnkit

Reaction analysis on a potential energy surface, driven by bond graphs.

* **Networks to structures**: reaction families on bond graphs generate
  the states of a reaction, in the gas phase, on a surface or at an oxide's
  reactive groups. Each state's graph is turned into a structure.
* **Bands that start well**: the endpoints are renumbered without breaking
  a bond, and the first images come from the graph. A ligand turns rigidly
  about the metal that holds it instead of being dragged through it, so
  that NEB and the strings converge from a sound start.
* **Paths and saddles with evidence**: NEB with a climbing image, the
  freezing and growing strings, dimer, ARTn, eigenvector following, and
  connected paths through intermediates. Each result is judged by an
  independent vibrational analysis and by a descent to the minima it joins.
* **Surface states**: sites, symmetry-reduced placements, dissociated
  candidates, slab sizes that are measured, and relaxed end states that are
  read back.

Thermochemistry is out of scope: partition functions, free energies,
rates, coverage and microkinetics belong to the packages that build on
srxnkit.

## Status

Scaffold: the layers are in place and empty, and are filled from the
bottom up.

## Layers

Each subpackage imports only the layers before it (`tests/test_layers.py`):

| layer | holds |
|---|---|
| `numerics` | minimum images, units |
| `evidence` | verdicts, the judgments of paths and saddles, vibrational modes from a Hessian, provenance |
| `symmetry` | space, layer and molecular point groups |
| `graphs` | bond graphs, element tables, contact distances, bond-preserving relabeling |
| `networks` | reaction families, states, canonical keys, enumeration |
| `saddles` | dimer, ARTn, eigenvector following, curvature, FIRE |
| `paths` | first images with ligands going around their metal, NEB with a climbing image, strings, connected paths |
| `atoms` | ASE structures as objectives, endpoints, graph band starts, searches and their verification |
| `surfaces` | sites, reactive groups, placements, dissociated candidates, slab size, end states |
| `geometry` | structures for network states and ligand exchanges |
| `computed_networks` | networks relaxed, pruned, banded; drawings |

## Development

    python -m pip install -e ".[dev]"     # once; or PYTHONPATH="$PWD"
    python -m pytest -q -n auto
    python -m ruff check srxnkit tests

## License

GNU Lesser General Public License, version 2.1 or (at your option) any
later version (`LGPL-2.1-or-later`, `LICENSE`). Software that imports
srxnkit may carry any license; a modified srxnkit that is distributed is
distributed under the LGPL, with its source.
