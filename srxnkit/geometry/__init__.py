"""Structures from bond graphs: positions for the states of a network, the
reactant and product of one step, the structures of one ligand exchange.
Networks themselves are :mod:`srxnkit.networks`.

    state_structures    :func:`build_structure`: a state's structure from its
                        parent's; :func:`state_of`: the state of a structure;
                        :func:`network_structures`: every state's start;
                        :func:`placement_verdict`: which bonds of a start are
                        wrong, and whether the held atoms leave a place
    embedding           :func:`embed_graph`: positions for a bond graph with
                        part of the structure held, and whether they are sound
    reaction_pairs      reactant and product of one step, differing only by it
    exchange            the structures of one ligand exchange: a precursor's
                        ligands, the product, the band's end with the
                        by-product formed
"""

from __future__ import annotations

from . import embedding, exchange, state_structures
from .embedding import APART_SCALE, Embedding, embed_graph
from .exchange import LIFT_A, Ligand, band_end_structure, ligands, product_structure
from .reaction_pairs import ReactionPair, reaction_pairs
from .state_structures import (
    build_structure,
    network_structures,
    placement_verdict,
    state_of,
)

__all__ = [
    "APART_SCALE",
    "LIFT_A",
    "Embedding",
    "Ligand",
    "ReactionPair",
    "band_end_structure",
    "build_structure",
    "embed_graph",
    "embedding",
    "exchange",
    "ligands",
    "network_structures",
    "placement_verdict",
    "product_structure",
    "reaction_pairs",
    "state_of",
    "state_structures",
]
