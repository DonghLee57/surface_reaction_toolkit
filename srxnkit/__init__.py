"""srxnkit: reaction analysis on a potential energy surface, driven by bond graphs.

Where to start, by what is wanted:

    a barrier, a minimum, a saddle       :mod:`srxnkit.atoms`
    slabs, sites, adsorbed molecules     :mod:`srxnkit.surfaces`
    a reaction network, generated,
    computed and drawn                   :mod:`srxnkit.networks`
    the structure of a bond graph        :mod:`srxnkit.geometry`
    why a result is not trusted          :mod:`srxnkit.validation`

The others are what these are built of, on plain arrays and graphs:
:mod:`~srxnkit.numerics`, :mod:`~srxnkit.symmetry`, :mod:`~srxnkit.graphs`,
:mod:`~srxnkit.reactions` (states and the rules by which they react),
:mod:`~srxnkit.saddles`, :mod:`~srxnkit.paths`, :mod:`~srxnkit.surrogate`
(saddles with few evaluations of a costly potential).

The subpackages are layers: each imports only those before it in
:data:`LAYERS` (``tests/test_layers.py``).
"""

__version__ = "0.3.0.dev0"

#: the subpackages, lowest first: each may import only those before it
LAYERS = ("numerics", "validation", "symmetry", "graphs", "reactions", "geometry",
          "saddles", "paths", "surrogate", "atoms", "surfaces", "networks",
          "export")

__all__ = ["LAYERS", "__version__"]
