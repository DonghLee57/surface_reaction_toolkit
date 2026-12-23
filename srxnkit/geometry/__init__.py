"""Structures for reaction networks: networks generated from a slab and a
molecule, positions for their states' graphs, the reactant and product of
one step, the structures of one ligand exchange.

    structure_networks  :func:`half_reaction_network`,
                        :func:`coreactant_network`,
                        :func:`coadsorbed_network`,
                        :func:`gas_phase_network`: every state a slab and its
                        molecules (or molecules alone) reach in a few steps,
                        by reaction families on their bond graphs, reduced by
                        the slab's symmetry
    network_states      :func:`build_structure`: a state's structure from its
                        parent's; :func:`state_of`: the state of a structure;
                        :func:`network_structures`: every state's start
    embedding           :func:`embed_graph`: positions for a bond graph with
                        part of the structure held, and whether they are sound
    reaction_pairs      reactant and product of one step, differing only by it
    exchange            the structures of one ligand exchange: a precursor's
                        ligands, the product, the band's end with the
                        by-product formed
"""

from __future__ import annotations

from . import embedding, exchange, network_states, structure_networks
from .embedding import APART_SCALE, Embedding, embed_graph
from .exchange import LIFT_A, Ligand, band_end_structure, ligands, product_structure
from .network_states import build_structure, network_structures, state_of
from .reaction_pairs import ReactionPair, reaction_pairs
from .structure_networks import (
    coadsorbed_network,
    coreactant_network,
    gas_phase_network,
    half_reaction_network,
)

__all__ = [
    "APART_SCALE",
    "LIFT_A",
    "Embedding",
    "Ligand",
    "ReactionPair",
    "band_end_structure",
    "build_structure",
    "coadsorbed_network",
    "coreactant_network",
    "embed_graph",
    "embedding",
    "exchange",
    "gas_phase_network",
    "half_reaction_network",
    "ligands",
    "network_states",
    "network_structures",
    "product_structure",
    "reaction_pairs",
    "state_of",
    "structure_networks",
]
