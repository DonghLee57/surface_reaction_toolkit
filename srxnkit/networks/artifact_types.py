"""What computing a network returns, key by key: types for a reader and a type
checker, of plain dictionaries that nothing checks while they are made."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from ase import Atoms

    from ..validation.verdicts import GuardReport
    from .enumeration import ReactionNetwork

__all__ = ["BandRecord", "BandsArtifact", "NetworkArtifact", "RealizedNetworkArtifact"]


class _Edge(TypedDict):
    edge: str
    family: str
    computed: bool
    #: whether no check of this step failed, and if one did which, as in every record of a
    #: barrier (:mod:`srxnkit.atoms.path_record`)
    trusted: bool
    failure: str | None
    failed_checks: list[str]


class BandRecord(_Edge, total=False):
    """The band of one edge.  Where ``computed`` is false the ends could not be
    made, or an ``error`` stopped it, and there is no more, but perhaps what the ends
    ``relaxed_into``."""

    #: what was raised, where nothing could be computed
    error: str
    #: of the search and its verification; by part also of the relaxation of both ends.
    #: Not known where an ``error`` stopped the step
    force_calls: int
    force_calls_by_part: dict[str, int]
    label: str
    barrier_eV: float
    reaction_energy_eV: float
    elementary: bool
    converged: bool
    paths: int
    #: from molecules apart, where the band begins at a complex of them
    barrier_from_separated_eV: float
    complex_binding_eV: float
    #: on a surface: what the step takes from the gas and gives to it
    gas_exchanged: dict[str, int]
    #: in the gas: how many molecules the step joins, and leaves
    molecules_in: int
    molecules_out: int
    relaxed_into: dict[str, str]
    rate: Any
    connected: bool
    steps: list[dict[str, Any]]
    intermediates_below_endpoints: list
    #: the relaxed ends, and the structure the barrier is that of: a saddle where
    #: ``elementary`` or ``connected``, otherwise the band's highest image
    initial: Atoms
    saddle: Atoms
    final: Atoms
    #: the band's images; where ``connected``, the chain's minima and saddles in turn
    images: list[Atoms]
    #: where the saddle the search found leads, trusted or not
    #: (:func:`srxnkit.atoms.path_record.sides_of`); absent without descents
    saddle_sides: dict[str, Any]
    #: on a surface: the atoms of these structures that are not of the slab's framework
    adsorbate_atoms: list[int]
    #: on a surface: how far off a by-product was lifted at the band's end
    lifted_A: float
    #: of :func:`~srxnkit.networks.refine_network_bands`: the barrier it began with, how far
    #: the saddle moved, and whether both ends kept the adsorbate's bonds
    fast_barrier_eV: float
    saddle_moved_A: float
    ends_kept: bool


class _Realized(TypedDict):
    states: dict[str, Any]
    levels_eV: dict[str, float]
    guards: GuardReport


class RealizedNetworkArtifact(_Realized, total=False):
    """The relaxed states by key (:class:`~srxnkit.networks.RealizedState`) and
    their levels; infinite: not a minimum of this calculator, or left out."""

    #: on a surface: the energy of each molecule of the gas
    gas_energies_eV: dict[str, float]
    #: in the gas: each molecule relaxed by itself, by key
    molecules: dict[str, dict[str, Any]]


class BandsArtifact(TypedDict):
    """The bands by ``(source, target)``."""

    bands: dict[tuple[str, str], BandRecord]
    guards: GuardReport


class NetworkArtifact(TypedDict):
    """Returned by :func:`~srxnkit.networks.explore_network` and
    :func:`~srxnkit.networks.explore_gas_network`: every stage, ``bands``
    ``None`` when none were asked for, and the verdicts of all of them."""

    network: ReactionNetwork
    realized: RealizedNetworkArtifact
    pruned: ReactionNetwork
    bands: dict[tuple[str, str], BandRecord] | None
    artn: list[dict[str, Any]]
    guards: GuardReport
