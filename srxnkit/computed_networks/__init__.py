"""A generated network computed: every state built and relaxed, levels,
pruning by reaction energy, bands on the kept edges, ARTn around chosen
states; drawings.

    surface   :func:`explore_network`: the states of a network on a slab
              relaxed (:func:`realize_network`), pruned by reaction energy,
              bands on the kept edges (:func:`network_bands`), ARTn around
              chosen states for what the families did not generate
              (:func:`artn_exploration`)
    gas       :func:`explore_gas_network`: the gas-phase counterpart -- each
              molecule relaxed alone, pruned, bands between reactant and
              product complexes, ARTn coverage
    shared    what the two have in common: the band on each edge, the order
              of the stages, ARTn's verdict
    drawings  2D structural formulas of network states and of routes through
              a network (RDKit, imported when a drawing is made; the ``draw``
              extra)

A step's rate is not computed here: ``rate`` is passed in as a function of
the relaxed endpoints and the saddle.  Needs ASE.
"""

from __future__ import annotations

from . import drawings, gas, shared, surface
from .gas import (
    band_complexes,
    explore_gas_network,
    gas_artn_exploration,
    gas_network_bands,
    realize_gas_network,
)
from .shared import RealizedState
from .surface import (
    artn_exploration,
    explore_network,
    network_bands,
    realize_network,
)

__all__ = [
    "RealizedState",
    "artn_exploration",
    "band_complexes",
    "drawings",
    "explore_gas_network",
    "explore_network",
    "gas",
    "gas_artn_exploration",
    "gas_network_bands",
    "network_bands",
    "realize_gas_network",
    "realize_network",
    "shared",
    "surface",
]
