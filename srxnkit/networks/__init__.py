"""Reaction networks from beginning to end: generated, computed, drawn.

    1. generate  :func:`half_reaction_network`, :func:`coreactant_network`,
                 :func:`coadsorbed_network` from a slab and molecules,
                 :func:`gas_phase_network` from molecules, and
                 :func:`decomposition_network` of a precursor that is on the slab
                 (:mod:`.decomposition`)
                 (:mod:`.from_structures`); from bond graphs alone
                 :func:`enumerate_network`, :func:`enumerate_gas_network`
                 (:mod:`.enumeration`)
    2. compute   :func:`explore_network` on a slab, :func:`explore_gas_network` in
                 the gas: every state built and relaxed, steps pruned by reaction
                 energy, bands on the others, ARTn around chosen states for what
                 the families did not generate.  One stage at a time:
                 :func:`realize_network`, :func:`prune`, :func:`network_bands`,
                 :func:`artn_exploration`, and their ``gas`` counterparts
                 (:mod:`.compute_surface`, :mod:`.compute_gas`; what they share is in
                 :mod:`.compute_shared`)

                 The settings of these functions, as keywords or as one record
                 given as ``options``: :mod:`.network_settings`.  What they
                 return, key by key: :mod:`.artifact_types`
    3. keep      single transitions, each held to the same checks, in a folder that only
                 grows (:mod:`.measured_transition`, :mod:`.transition_store`), and rounds of
                 them chosen by what was learned before (:mod:`.transition_learning`)
    4. draw      :mod:`.drawings`: structural formulas of states and of routes
                 (RDKit, imported when a drawing is made; the ``draw`` extra)

The first step gives a :class:`ReactionNetwork`, which the others take.  The
rules by which a state reacts are :mod:`srxnkit.reactions`; the structure of a
single state is :func:`srxnkit.geometry.build_structure`.

A half-reaction of atomic layer deposition is not one step but a network:
the precursor adsorbs on one of several groups, loses a ligand to one of the
groups within reach, then a second, while protons move between groups.  Typing
that network in by hand misses channels and duplicates others, so it is
generated: every family is applied to every state, breadth first, to a
maximum depth.

**Reach in space.**  Families look for partners within ``reach`` bonds.  On a
surface, two neighboring groups can be many bonds apart through the slab and
yet a few angstrom apart; ``enumerate_network(proximity=...)`` takes pairs of
root atoms (from the slab's geometry, e.g. hydroxyl oxygens within 4 A) that
count as one step for reach without being bonds.

**Deduplication.**  Two states are the same when their graphs are isomorphic
with the surface framework held in place, up to an operation of the slab.
Each state gets a canonical key: Weisfeiler-Lehman color refinement with the
framework atoms labeled by their site (so a methyl on one hydroxyl differs
from one on another) and everything else by element only (so which of two
equal hydrogens moved does not matter), minimized over the slab's operations,
passed as atom permutations (``srxnkit.graphs.bonds.layer_permutations``).
Symmetry-equivalent states collapse to one representative; the number of
moves from a state that land on the same key is the step's ``paths`` -- its
degeneracy, which a microkinetic rate needs anyway.  Weisfeiler-Lehman is not
a complete isomorphism test (some regular graphs share colors); with the
framework labeled by site, the adsorbate graphs it has to tell apart are
small trees and rings, where it is exact in practice.

**Law.**  Bonds may be rewritten, atoms may only come from or go to the gas:
``law.atom_balance`` checks that every state's atoms plus its gas ledger have
the root's elemental composition.  A template that creates or loses atoms is a
bug in the template, and every state below it is suspect.

**Pruning** (:func:`prune`) takes energies of the states -- from cheap
relaxations with any calculator, the caller's -- and drops a step whose
reaction energy exceeds a threshold: a barrier is never lower than the
reaction energy, so such a step cannot be fast, and no band is spent on it.
The kept edges are what a band and harmonic transition-state theory are run
on, and the steps of a microkinetic model are made from them, with the root
as the empty site ``"*"``.

A step's rate is not computed here: ``rate`` is passed in as a function of the
relaxed endpoints and the saddle.  Enumeration needs no structure and no
calculator; the other parts need ASE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..loading import on_demand

if TYPE_CHECKING:
    from . import (
        artifact_types,
        checkpoints,
        compute_gas,
        compute_shared,
        compute_surface,
        contacts,
        decomposition,
        drawings,
        enumeration,
        families,
        from_structures,
        gas_artn,
        keys,
        measured_transition,
        network_settings,
        refined_bands,
        transition_learning,
        transition_store,
    )
    from .artifact_types import (
        BandRecord,
        BandsArtifact,
        NetworkArtifact,
        RealizedNetworkArtifact,
    )
    from .checkpoints import RealizedState, read_bands
    from .compute_gas import (
        band_complexes,
        explore_gas_network,
        gas_network_bands,
        realize_gas_network,
    )
    from .compute_surface import (
        artn_exploration,
        explore_network,
        network_bands,
        realize_network,
        released_molecules,
    )
    from .decomposition import (
        StepCoverage,
        compare_with_bond_changes,
        decomposition_network,
        step_ends,
    )
    from .enumeration import (
        NetworkEdge,
        ReactionNetwork,
        atom_balance,
        enumerate_gas_network,
        enumerate_network,
        prune,
    )
    from .from_structures import (
        coadsorbed_network,
        coreactant_network,
        gas_phase_network,
        half_reaction_network,
    )
    from .gas_artn import gas_artn_exploration
    from .keys import canonical_key
    from .measured_transition import (
        measure_approach,
        measure_network,
        measure_transition,
    )
    from .network_settings import (
        CoadsorptionSettings,
        CoreactantSettings,
        EnumerationSettings,
        GasBandSettings,
        GasExplorationSettings,
        HalfReactionSettings,
        SurfaceBandSettings,
        SurfaceExplorationSettings,
    )
    from .refined_bands import refine_network_bands
    from .transition_learning import TransitionModel, choose_steps, learn_transitions
    from .transition_store import TransitionStore

__getattr__, __dir__ = on_demand(__name__, {
    "artifact_types": ("BandRecord", "BandsArtifact", "NetworkArtifact",
                       "RealizedNetworkArtifact"),
    "checkpoints": ("RealizedState", "read_bands"),
    "compute_gas": ("band_complexes", "explore_gas_network",
                    "gas_network_bands", "realize_gas_network"),
    "compute_shared": (),
    "compute_surface": ("artn_exploration", "explore_network", "network_bands",
                        "realize_network", "released_molecules"),
    "contacts": (),
    "decomposition": ("StepCoverage", "compare_with_bond_changes",
                      "decomposition_network", "step_ends"),
    "drawings": (),
    "enumeration": ("NetworkEdge", "ReactionNetwork", "atom_balance",
                    "enumerate_gas_network", "enumerate_network", "prune"),
    "families": (),
    "from_structures": ("coadsorbed_network", "coreactant_network", "gas_phase_network",
                        "half_reaction_network"),
    "gas_artn": ("gas_artn_exploration",),
    "keys": ("canonical_key",),
    "measured_transition": ("measure_approach", "measure_network", "measure_transition"),
    "network_settings": ("CoadsorptionSettings", "CoreactantSettings",
                         "EnumerationSettings", "GasBandSettings",
                         "GasExplorationSettings", "HalfReactionSettings",
                         "SurfaceBandSettings", "SurfaceExplorationSettings"),
    "refined_bands": ("refine_network_bands",),
    "transition_learning": ("TransitionModel", "choose_steps", "learn_transitions"),
    "transition_store": ("TransitionStore",),
})

__all__ = [
    "BandRecord",
    "BandsArtifact",
    "CoadsorptionSettings",
    "CoreactantSettings",
    "EnumerationSettings",
    "GasBandSettings",
    "GasExplorationSettings",
    "HalfReactionSettings",
    "NetworkArtifact",
    "NetworkEdge",
    "ReactionNetwork",
    "RealizedNetworkArtifact",
    "RealizedState",
    "StepCoverage",
    "SurfaceBandSettings",
    "SurfaceExplorationSettings",
    "TransitionModel",
    "TransitionStore",
    "artifact_types",
    "artn_exploration",
    "atom_balance",
    "band_complexes",
    "canonical_key",
    "checkpoints",
    "choose_steps",
    "coadsorbed_network",
    "compare_with_bond_changes",
    "compute_gas",
    "compute_shared",
    "compute_surface",
    "contacts",
    "coreactant_network",
    "decomposition",
    "decomposition_network",
    "drawings",
    "enumerate_gas_network",
    "enumerate_network",
    "enumeration",
    "explore_gas_network",
    "explore_network",
    "families",
    "from_structures",
    "gas_artn",
    "gas_artn_exploration",
    "gas_network_bands",
    "gas_phase_network",
    "half_reaction_network",
    "keys",
    "learn_transitions",
    "measure_approach",
    "measure_network",
    "measure_transition",
    "measured_transition",
    "network_bands",
    "network_settings",
    "prune",
    "read_bands",
    "realize_gas_network",
    "realize_network",
    "refine_network_bands",
    "refined_bands",
    "released_molecules",
    "step_ends",
    "transition_learning",
    "transition_store",
]
