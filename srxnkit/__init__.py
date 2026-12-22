"""srxnkit: reaction analysis on a potential energy surface, driven by bond graphs.

Reaction networks generate the states of a reaction; each state's graph is
turned into a structure; bands between two states start from the graph, so
that a ligand turns about the metal holding it instead of passing through
it; paths and saddles come with the evidence they are judged by.  Surfaces
are one substrate among others.

The subpackages are layers: each imports only those before it in
:data:`LAYERS` (``tests/test_layers.py``).
"""

__version__ = "0.0.1.dev0"

#: the subpackages, lowest first: each may import only those before it
LAYERS = ("numerics", "evidence", "symmetry", "graphs", "networks", "saddles",
          "paths", "atoms", "surfaces", "geometry", "computed_networks")

__all__ = ["LAYERS", "__version__"]
