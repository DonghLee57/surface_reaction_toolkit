"""The settings of a search, as records: :class:`SaddleSearchSettings` of
:func:`~.saddle_search.find_saddle`, :class:`MinimumPathSettings` of
:func:`~.search.minimum_energy_path`, :class:`ConnectedPathSettings` of
:func:`~.connect.connected_path`.

Each function takes its settings as keywords or as one record, ``options``,
with the same names and the same defaults.  What belongs to the structures at
hand -- the calculator, the active atoms, images or minima given, where files
go -- is no setting and stays a keyword.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..numerics import settings_from
from ..paths.neb import NEBSettings
from ..paths.strings import StringSettings
from ..saddles import ARTnSettings, FollowingSettings
from ..validation.transition_checks import IMAGINARY_FLOOR_MEV
from .verify import IDENTITIES, MATCH_TOLERANCE_A

__all__ = [
    "INTERPOLATIONS",
    "MAX_BANDS",
    "QUICK_DESCENT",
    "REFINEMENTS",
    "REFINE_STARTS",
    "SADDLE_METHODS",
    "ConnectedPathSettings",
    "MinimumPathSettings",
    "SaddleSearchSettings",
    "settings_from",
]

SADDLE_METHODS = ("dimer", "artn", "eigenvector", "surrogate")
#: those that take the top of a band to its saddle
REFINEMENTS = ("dimer", "eigenvector", "surrogate")
#: how a band's first images are made (see :class:`MinimumPathSettings`)
INTERPOLATIONS = ("idpp", "linear", "fsm", "gsm", "fragments")
#: where the refinement of a band maximum starts: the image, or the maximum
#: of the band's energy spline beside it
REFINE_STARTS = ("spline", "image")
#: bands run for one step at most, the first included, when a bond jumps
#: between two images beside the top
MAX_BANDS = 5
#: ``descent_settings`` for a costly potential: L-BFGS, and the lowest curvature alone
QUICK_DESCENT = FollowingSettings(optimizer="lbfgs", curvature_method="krylov")


@dataclass(frozen=True)
class MinimumPathSettings:
    """Settings of :func:`~.search.minimum_energy_path`.

    ``settings`` are the band's.  ``interpolation`` is ``"idpp"`` (ASE's
    image-dependent pair potential, which keeps interatomic distances
    sensible), ``"linear"``, or a string grown from both endpoints on the potential itself -- ``"fsm"`` (freezing)
    or ``"gsm"`` (growing, :mod:`srxnkit.paths.strings`), whose force
    calls are recorded beside the band's (``string_settings``).
    ``"fragments"`` turns each ligand or molecule about the metal holding it
    and past the others (:mod:`.band_start`); an IDPP start that has NaN
    coordinates, overlapping atoms or a torn bond is replaced by it, and the
    band record says so under ``start``.

    ``relabel`` renumbers ``final``'s equivalent atoms onto ``initial``'s
    before anything is interpolated, keeping every bond, to the shortest path
    its ligands need (:func:`~.endpoints.match_endpoint`) -- what endpoints
    built separately, or with their ligands listed in another order, need.
    ``"auto"`` (the default) leaves the numbering where it carries a choice:
    every atom whose bonds a reaction changes keeps its number, and nothing
    is relabeled when relabeling would make the endpoints the same state (a
    methyl turned by 120 degrees with its numbers is a rotation asked for;
    of two ligands exchanged, only the atoms inside each are matched).
    Bare atoms have no bonds to match and keep theirs.  ``True`` (or the atom
    indices allowed to move; ``True`` means every movable atom that is not
    substrate) matches the reacting atoms by least motion too and undoes
    symmetric rotations; ``False`` keeps the numbering as given.  Given
    images carry their own numbering, so with them ``"auto"`` does nothing.

    ``refine`` tightens the climbing image with ``"dimer"`` or
    ``"eigenvector"`` following (``refine_settings``), starting along the band
    tangent, or leaves it (``None``) -- then the climbing image itself is
    verified.  ``"surrogate"`` follows the mode on a Gaussian process taught by the
    images of the band and every force after
    (:func:`~srxnkit.surrogate.surrogate_following`): no Hessian before the
    order check, and the fewest force calls where one costs more than a tenth
    of a second.  With it a loose band is enough:
    ``NEBSettings(fmax=0.3, climb=False, optimizer="lbfgs")``.  ``refine_start`` is where that refinement starts
    (:func:`~.band_search.refine_band_maximum`): the band's spline maximum
    (default) or the highest image.  When a bond the step changes jumps between
    two images beside the top, up to ``max_bands`` bands run (the first
    included), each between those images of the one before, and the last one's
    top is refined (:func:`~.band_search.resolved_top`; ``1`` keeps the first
    band's).

    ``verify``, ``descend``, ``identity``, ``true_saddle``, ``delta_A`` and
    ``floor_meV`` are applied to the saddle as in
    :func:`~.saddle_search.find_saddle`.
    ``descent_settings`` (:class:`~srxnkit.saddles.FollowingSettings`) say how both sides go
    down and how the curvature where they stop is tested; ``None`` is FIRE and, for up to
    30 atoms that move, a Hessian at each end.  :data:`QUICK_DESCENT` takes about half
    the force calls of that or less, with the same tests of the result; where the surface is
    very flat, as between loosely held molecules, it can end in a neighboring minimum.
    """

    settings: NEBSettings = NEBSettings()
    interpolation: str = "idpp"
    relabel: str | bool | Sequence = "auto"
    string_settings: StringSettings | None = None
    refine: str | None = "dimer"
    refine_settings: Any = None
    refine_start: str = "spline"
    max_bands: int = MAX_BANDS
    verify: bool = True
    descend: bool = True
    identity: str = "positions"
    true_saddle: bool = True
    delta_A: float = 0.01
    floor_meV: float = IMAGINARY_FLOOR_MEV
    descent_settings: FollowingSettings | None = None

    def __post_init__(self) -> None:
        if self.max_bands < 1:
            raise ValueError("max_bands must be at least 1")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
        if self.refine_start not in REFINE_STARTS:
            raise ValueError(f"refine_start must be one of {REFINE_STARTS}")
        if self.refine not in (None, *REFINEMENTS):
            raise ValueError(f"refine must be None or one of {REFINEMENTS}")


@dataclass(frozen=True)
class ConnectedPathSettings:
    """Settings of :func:`~.connect.connected_path`.

    ``settings`` and ``interpolation`` are each band's, ``relabel`` and
    ``max_bands`` as in :class:`MinimumPathSettings`, ``max_bands`` for the
    highest maximum of a band.
    ``refine`` (one of ``REFINEMENTS``, with ``refine_settings``)
    refines up to ``max_candidates`` maxima per band. ``tolerance_A`` is the
    largest atom displacement under which two structures are the same.
    ``max_cycles`` bounds the bands run in one call, ``max_attempts`` those of
    one pair.

    ``permutation_invariant`` counts two structures as one when they differ
    only by like atoms trading places, as an adatom that exchanges with a
    surface atom leaves the same state with two labels swapped. Bands are
    then run between minima relabeled onto each other, unless the
    relabeling would change which unlike atoms are bonded
    (:func:`~.objective.permuted_onto`): hydrogens handed from one carbon to
    another are a reaction the endpoints did not ask for.

    ``explore`` runs that many ARTn searches (``explore_settings``) from each
    endpoint, pushing ``explore_atoms`` (all active atoms by default) in seeded
    random directions (``explore_design="random"``), or in directions chosen one
    after another from what the earlier searches found
    (``"adaptive"``, :class:`~srxnkit.saddles.push_design.PushDesign`).
    Every saddle found is descended, and both the saddle and the
    minima it reaches go in. These are the minima no band between the
    endpoints would come near.

    ``lower_routes`` keeps going once the endpoints are joined. It asks which
    pair to join to get around the chain's highest saddle, counting only
    saddles and minima more than ``lower_tolerance_eV`` below it. It tries
    that pair, takes the new lowest chain, and repeats until no such pair is
    left or ``max_cycles`` is reached. Only pairs with no saddle yet are
    tried, since a band between two minima already joined relaxes onto the
    path it found.

    ``identity`` is how minima are told apart (:func:`~.verify.same_minimum`).
    With ``"positions"`` a conformer, or a product complex whose fragments
    turned, is a minimum of its own, and the chain has to join it to the
    endpoint by a band that has no barrier to find. With ``"bond_graph"``
    minima with the same bonds are one state, also when the bonds are on
    exchanged active atoms of one element (the product an equivalent hydrogen
    makes), and a chain is a sequence of bond changes; a saddle of a
    degenerate rearrangement joins a state to itself and is kept as a record.

    ``verify``, ``true_saddle``, ``delta_A`` and ``floor_meV`` are applied to
    the saddles of the chain, as in :func:`~.saddle_search.find_saddle`.
    ``descent_settings`` are those of :class:`MinimumPathSettings`, for every saddle.
    """

    settings: NEBSettings = NEBSettings()
    interpolation: str = "idpp"
    relabel: str | bool | Sequence = "auto"
    refine: str = "dimer"
    refine_settings: Any = None
    max_cycles: int = 10
    max_attempts: int = 2
    max_candidates: int = 4
    max_bands: int = MAX_BANDS
    tolerance_A: float = MATCH_TOLERANCE_A
    explore: int = 0
    explore_atoms: Sequence | None = None
    explore_settings: ARTnSettings | None = None
    explore_design: str = "random"
    lower_routes: bool = False
    lower_tolerance_eV: float = 1.0e-3
    permutation_invariant: bool = False
    identity: str = "positions"
    seed: int = 0
    verify: bool = True
    true_saddle: bool = True
    delta_A: float = 0.01
    floor_meV: float = IMAGINARY_FLOOR_MEV
    descent_settings: FollowingSettings | None = None

    def __post_init__(self) -> None:
        if self.refine not in REFINEMENTS:
            raise ValueError(f"refine must be one of {REFINEMENTS}")
        if self.explore_design not in ("random", "adaptive"):
            raise ValueError("explore_design must be random or adaptive")
        if self.max_cycles < 0 or self.max_candidates < 1 or self.max_bands < 1:
            raise ValueError("max_cycles must be >= 0, max_candidates and max_bands >= 1")
        if self.identity not in IDENTITIES:
            raise ValueError(f"identity must be one of {IDENTITIES}")


@dataclass(frozen=True)
class SaddleSearchSettings:
    """Settings of :func:`~.saddle_search.find_saddle`.

    ``method``: ``"dimer"`` (any start), ``"artn"`` (the start should be a
    minimum), ``"eigenvector"`` (P-RFO with a finite-difference Hessian), or
    ``"surrogate"`` (the same steps on a surface learned on the way);
    ``settings`` are that method's own.  ``seed`` is that of a random start.

    ``verify`` counts the saddle's imaginary modes (displacements of
    ``delta_A``, modes under ``floor_meV`` not counted).  ``true_saddle``: a
    saddle with more than one is pushed off the extra ones
    (:func:`~.saddle_search.first_order_saddle`) -- a methyl torsion at the top
    of its rotation, beside the reaction.  ``descend`` goes down both sides;
    each descent ends on a true minimum: a stationary point with a negative
    curvature is left along it.  ``identity`` (``"positions"`` or
    ``"bond_graph"``) is how the minima reached are compared with the ends given
    (:func:`~.verify.same_minimum`).  ``descent_settings`` are those of
    :class:`MinimumPathSettings`.  ``stop_below_ends``: what was found below one of the ends given is
    no saddle between them, and neither its modes nor its descents are computed.
    """

    method: str = "dimer"
    settings: Any = None
    verify: bool = True
    descend: bool = True
    identity: str = "positions"
    true_saddle: bool = True
    delta_A: float = 0.01
    floor_meV: float = IMAGINARY_FLOOR_MEV
    descent_settings: FollowingSettings | None = None
    seed: int = 0
    stop_below_ends: bool = False

    def __post_init__(self) -> None:
        if self.method not in SADDLE_METHODS:
            raise ValueError(f"method must be one of {list(SADDLE_METHODS)}")
        if self.identity not in IDENTITIES:
            raise ValueError(f"identity must be one of {IDENTITIES}")
