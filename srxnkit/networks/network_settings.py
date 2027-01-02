"""The settings of the network functions, as records.

Each function takes its settings as keywords or as one record, ``options``,
with the same names and the same defaults:

    :class:`EnumerationSettings`         :func:`~.enumeration.enumerate_network`
    :class:`HalfReactionSettings`        :func:`~.from_structures.half_reaction_network`
    :class:`CoreactantSettings`          :func:`~.from_structures.coreactant_network`
    :class:`CoadsorptionSettings`        :func:`~.from_structures.coadsorbed_network`
    :class:`SurfaceBandSettings`         :func:`~.compute_surface.network_bands`
    :class:`GasBandSettings`             :func:`~.compute_gas.gas_network_bands`
    :class:`SurfaceExplorationSettings`  :func:`~.compute_surface.explore_network`
    :class:`GasExplorationSettings`      :func:`~.compute_gas.explore_gas_network`

What belongs to the structures or the network at hand -- the calculator, atom
indices, permutations, state keys, edges -- is no setting and stays a keyword.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any

from ..atoms.path_settings import REFINEMENTS
from ..geometry.exchange import LIFT_A
from ..graphs.bonds import BOND_SCALE
from ..graphs.roles import REACTIVE_ROLES
from ..saddles import FollowingSettings
from .families import BOND_CHANGE

__all__ = [
    "DEFAULT_ACTIVATED_FAMILIES",
    "ByproductLift",
    "CoadsorptionSettings",
    "CoreactantSettings",
    "EnumerationSettings",
    "GasBandSettings",
    "GasExplorationSettings",
    "HalfReactionSettings",
    "NetworkBandSettings",
    "NetworkExplorationSettings",
    "SlabNetworkSettings",
    "SurfaceBandSettings",
    "SurfaceExplorationSettings",
]

#: the reaction families whose steps :func:`~.compute_surface.network_bands` computes by
#: default: those with an activation barrier (adsorption into a precursor
#: state, a hydrogen bond and a dative bond have none to compute)
DEFAULT_ACTIVATED_FAMILIES = (
    "dissociative_adsorption",
    "ligand_exchange",
    "hydrogen_transfer",
    "ligand_protonation",
    "contact_exchange",
    "bond_metathesis",
    "addition_12",
    "elimination_12",
    "reductive_elimination",
    "oxidative_addition",
    "alpha_transfer",
    "beta_h_elimination",
    "beta_alkyl_elimination",
    "alpha_abstraction",
    "metallaziridine",
    "six_center_elimination",
    "intraligand_cleavage",
    "hapticity_change",
    "bond_change",
)


@dataclass(frozen=True)
class EnumerationSettings:
    """Settings of :func:`~.enumeration.enumerate_network`.

    ``max_depth`` steps from the root are followed.  ``beam`` keeps at most
    that many new states per depth, the lowest ``score(state)`` first (in
    discovery order when ``score`` is ``None``); this is where a cheap energy
    enters during the search.  ``max_states`` stops the search with a WARN.
    ``max_degree`` -- bond limits by element
    (:data:`~srxnkit.reactions.states.DEFAULT_MAX_DEGREE`).

    ``verify_keys`` checks every state that lands on a known key against that
    key's representative with an exact labeled isomorphism test (networkx,
    under every permutation): a Weisfeiler-Lehman collision would merge two
    different states, and is reported as ``network.key_collision`` and kept
    apart.

    ``release=False`` keeps every piece (the gas phase); with ``release=True``
    and ``closed_shell_release=True`` (the default), moves that would detach a
    non-closed-shell fragment to the gas are dropped before release.
    ``allow_metal_surface_bonds`` -- a bare metal substrate: an adsorbate metal
    touching a slab metal is bonded to it.  ``valid(state)`` drops a generated
    state that fails it.  ``reactive_roles`` -- when the root has roles, those
    whose atoms may react; name :attr:`~srxnkit.graphs.roles.AtomRole.INHIBITOR`
    or ``SUBSTRATE`` as well to open them.
    """

    max_depth: int = 2
    beam: int | None = None
    score: Callable | None = None
    max_states: int = 5000
    max_degree: dict | None = None
    verify_keys: bool = False
    release: bool = True
    closed_shell_release: bool = True
    allow_metal_surface_bonds: bool = False
    valid: Callable | None = None
    reactive_roles: tuple = REACTIVE_ROLES

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError(f"max_depth must not be negative, not {self.max_depth}")


@dataclass(frozen=True)
class SlabNetworkSettings:
    """What the networks generated from a slab and molecules share.

    ``side`` of the slab reacts, ``"top"`` or ``"bottom"``.  ``families``
    replaces the default ones of the function
    (:data:`~.families.BOND_CHANGE`: no templates, and with
    ``bimolecular`` also between atoms that no path joins).  ``max_depth`` steps
    are followed, partners looked for within ``reach`` bonds, and at most
    ``max_doses`` molecules taken from the gas.  ``reach_A`` -- groups within that
    distance, angstrom, are one step apart for ``reach``
    (:func:`~.contacts.proximity_pairs`); ``None`` counts bonds only.
    ``touching`` -- with steps that have no template, atoms of two ligands or groups that
    reach each other in space may bond, however far apart they are through bonds
    (:func:`~.contacts.touching_atoms`; where the slab has them, until their own
    bonds change).  ``touching_slack_A`` -- as far, angstrom, may they stay apart beyond
    their van der Waals radii, which allows for the atoms that hold them giving way; 0 keeps
    to the radii, and more brings steps between ligands that do not meet.
    ``max_bonds`` -- by element, ``{"Ti": 6}``, with ``families="bond_change"``: the most
    bonds of a metal, which takes any number otherwise, and what a non-metal may have above
    its valence.
    ``symmetry=False`` skips the layer operations (every placement its own
    state).  ``fit_sites`` leaves out the states with an atom bonded to several atoms of
    the lattice that no one place reaches (``network.placeable``); ``False`` keeps to the
    graph.  ``scale`` is the bond rule's; ``beam``, ``score`` and
    ``max_states`` as in :class:`EnumerationSettings`, and ``reactive_roles``,
    which says nothing of a slab without roles.
    """

    side: str = "top"
    families: Any = None
    max_depth: int = 2
    reach: int = 3
    max_doses: int | dict = 1
    symmetry: bool = True
    beam: int | None = None
    score: Callable | None = None
    max_states: int = 5000
    scale: float = BOND_SCALE
    fit_sites: bool = True
    reach_A: float | None = None
    touching: bool = False
    touching_slack_A: float = 0.0
    max_bonds: dict | None = None
    bimolecular: bool = False
    reactive_roles: tuple = REACTIVE_ROLES

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError(f"max_depth must not be negative, not {self.max_depth}")
        if not (isfinite(self.touching_slack_A) and self.touching_slack_A >= 0.0):
            raise ValueError("touching_slack_A must be finite and not negative, not "
                             f"{self.touching_slack_A}")
        if self.touching_slack_A and not self.touching:
            raise ValueError("touching_slack_A widens what touching=True finds, and that is off")
        if self.max_bonds and not (isinstance(self.families, str)
                                   and self.families == BOND_CHANGE):
            raise ValueError(f"max_bonds needs families={BOND_CHANGE!r}: templates do not look "
                             "at it, and a BondChange of your own has its own")
        if any(int(n) != n or n < 1 for n in (self.max_bonds or {}).values()):
            raise ValueError(f"max_bonds are whole numbers from 1 on, not {self.max_bonds}")


@dataclass(frozen=True)
class HalfReactionSettings(SlabNetworkSettings):
    """Settings of :func:`~.from_structures.half_reaction_network`: the
    ``group`` that reacts, ``"parent-terminal"``; ``displace_groups``, with which, in
    steps that have no template, a group held by one atom of the slab may leave as that atom
    bonds to something else, the substrate too, which keeps its other bonds; and those
    of :class:`SlabNetworkSettings`."""

    group: str = "O-H"
    displace_groups: bool = False


@dataclass(frozen=True)
class CoreactantSettings(SlabNetworkSettings):
    """Settings of :func:`~.from_structures.coreactant_network`: the element
    of the ``center`` atoms that carry the ligands, and those of
    :class:`SlabNetworkSettings`."""

    reach: int = 2
    center: str = "Al"


@dataclass(frozen=True)
class CoadsorptionSettings(SlabNetworkSettings):
    """Settings of :func:`~.from_structures.coadsorbed_network`: the ``group``
    the molecules adsorb on, ``"parent-terminal"``; ``displace_groups`` as in
    :class:`HalfReactionSettings`; whether they decompose
    (``include_decomposition``) and react with each other
    (``include_coadsorbate_reactions``); ``allow_radicals`` lets pieces go to
    the gas that are not closed shell; ``verify_keys`` and
    ``allow_metal_surface_bonds`` as in :class:`EnumerationSettings`; and those
    of :class:`SlabNetworkSettings`."""

    max_depth: int = 3
    reach: int = 4
    reach_A: float | None = 4.0
    group: str = "O-H"
    displace_groups: bool = False
    include_decomposition: bool = True
    include_coadsorbate_reactions: bool = True
    allow_radicals: bool = False
    allow_metal_surface_bonds: bool = False
    verify_keys: bool = False


@dataclass(frozen=True)
class NetworkBandSettings:
    """What the bands of a network share.

    ``neb_settings`` are the band's, ``refine`` tightens its top
    (one of :data:`~srxnkit.atoms.path_settings.REFINEMENTS` or ``None``), and ``settings`` are those of
    the relaxations; ``descent_settings`` those of the two descents from each saddle, as in
    :class:`~srxnkit.atoms.ConnectedPathSettings`.  ``connect_intermediates`` joins an edge whose band is not one
    elementary step through its intermediates
    (:func:`~srxnkit.atoms.barrier_between`); its barrier is then the chain's
    highest saddle and its record has the ``steps``.  ``identity`` is how the minima on
    both sides of a saddle are compared with the ends
    (:func:`~srxnkit.atoms.barrier_between`): with ``"positions"`` a by-product that
    drifted or a ligand that turned makes another minimum, and the band is not one
    elementary step; with ``"bond_graph"`` the bonds decide.  ``rate`` is how a step's
    rate is computed from its relaxed endpoints and saddle: a function
    ``rate(initial, saddle, final, calculator, tag=...)`` returning an artifact
    with a ``model`` and verdicts (a harmonic transition-state rate, its
    temperatures set by ``functools.partial``); ``None`` computes none.
    ``n_workers`` processes share out the bands, and the states of a surface
    network when it is explored; the calculator and ``rate`` must then pickle
    (:mod:`srxnkit.numerics.parallel`).
    """

    neb_settings: Any = None
    refine: str | None = "dimer"
    connect_intermediates: bool = False
    identity: str = "positions"
    settings: FollowingSettings = FollowingSettings()
    descent_settings: FollowingSettings | None = None
    rate: Callable | None = None
    n_workers: int = 1

    def __post_init__(self) -> None:
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be above 0, not {self.n_workers}")
        if self.refine not in (None, *REFINEMENTS):
            raise ValueError(f"refine must be None or one of {REFINEMENTS}")
        if self.identity not in ("positions", "bond_graph"):
            raise ValueError(f"identity must be positions or bond_graph, not {self.identity!r}")


@dataclass(frozen=True)
class ByproductLift:
    """How far off the surface a molecule stands at the end of a band that takes or
    releases it: ``lift_A``, and ``lift_step_A`` more on each of ``lift_tries`` when it
    comes back (``None``: ``lift_A`` more, or 1 angstrom where that is 0).  A molecule
    lifted far leaves before the atom that makes it whole has come, and the band climbs over
    a broken bond; with 0 it begins beside the group it reacts with."""

    lift_A: float = LIFT_A
    lift_step_A: float | None = None
    lift_tries: int = 3

    def __post_init__(self) -> None:
        beside = getattr(super(), "__post_init__", None)     # of the record it is part of
        if beside is not None:
            beside()
        if self.lift_A < 0 or (self.lift_step_A is not None and self.lift_step_A <= 0):
            raise ValueError("lift_A must not be negative, nor lift_step_A 0 or less")
        if self.lift_tries < 1:
            raise ValueError(f"lift_tries must be above 0, not {self.lift_tries}")

    def lifts(self) -> list:
        """The heights to try, in order."""
        step = self.lift_step_A if self.lift_step_A is not None else self.lift_A or 1.0
        return [self.lift_A + step * n for n in range(self.lift_tries)]


@dataclass(frozen=True)
class SurfaceBandSettings(ByproductLift, NetworkBandSettings):
    """Settings of :func:`~.compute_surface.network_bands`: bands are run for
    steps of the activated ``families``; and those of :class:`ByproductLift` and
    :class:`NetworkBandSettings`."""

    families: Any = DEFAULT_ACTIVATED_FAMILIES


@dataclass(frozen=True)
class GasBandSettings(NetworkBandSettings):
    """Settings of :func:`~.compute_gas.gas_network_bands`: bands are run for
    steps of ``families`` (``None``: all); the molecules of a product complex are
    pushed ``separation_A`` apart, further on each of ``separation_tries`` when
    they react again on relaxation; and those of :class:`NetworkBandSettings`."""

    families: Any = None
    separation_A: float = 1.5
    separation_tries: int = 3


@dataclass(frozen=True)
class NetworkExplorationSettings(NetworkBandSettings):
    """What exploring a network on a slab and in the gas share, beside
    :class:`NetworkBandSettings`.

    A step uphill by more than ``max_step_eV``, or a state more than
    ``max_level_eV`` above the root, gets no band (:func:`~.enumeration.prune`);
    ``bands=False`` runs none at all.  ``artn_searches`` are run from each state
    looked around.
    """

    max_step_eV: float = 0.5
    max_level_eV: float | None = None
    bands: bool = True
    artn_searches: int = 4


@dataclass(frozen=True)
class SurfaceExplorationSettings(SurfaceBandSettings, NetworkExplorationSettings):
    """Settings of :func:`~.compute_surface.explore_network`: those of its bands,
    :class:`SurfaceBandSettings`, and :class:`NetworkExplorationSettings`."""


@dataclass(frozen=True)
class GasExplorationSettings(GasBandSettings, NetworkExplorationSettings):
    """Settings of :func:`~.compute_gas.explore_gas_network`; ``artn_approach_A``
    as ``approach_A`` in :func:`~.gas_artn.gas_artn_exploration`, and
    those of its bands, :class:`GasBandSettings`, and of
    :class:`NetworkExplorationSettings`."""

    artn_approach_A: float | None = None
