"""How fast molecules cover a surface: kinetic Monte Carlo on its reactive sites.

A pulse of a precursor lasts a given time.  Each place where a molecule fits is an event
with a rate, which the caller gives: ``rate_fn(site, species, clear_fraction, state)``,
per second.  Nothing here knows a pressure, a barrier or a prefactor.  With the rates
``k`` of all events, the next comes after ``-ln(u) / sum(k)`` and is event ``j`` with the
probability ``k_j / sum(k)`` (D. T. Gillespie, J. Phys. Chem. 81, 2340, 1977).

Where a molecule fits is what :mod:`~srxnkit.surfaces.gcmc_moves` says, as for
:func:`~srxnkit.surfaces.gcmc.run_off_lattice_gcmc`: the whole molecule and what it
leaves both need room, in some of ``orientation_tries`` orientations off any lattice.
``clear_fraction`` is the part of them that have it.  Where none has, there is no event;
the place is tried again, in new orientations, once something near it has changed.

Molecules leave again only with a ``removal_rate_fn``.  For a run without end to reach
the coverage of the Monte Carlo at a chemical potential, the two rates of a place have
to be in the ratio ``clear_fraction * exp(-(dE - delta_mu) / kT)``, the ``clear_fraction``
that of the place without the molecule.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.contacts import CONTACT_SCALE
from ..numerics import check_settings, minimum_image
from ..validation.verdicts import GuardReport, Severity, Verdict
from .functional_groups import group_density_per_nm2
from .gcmc_moves import GCMCSpecies, SurfaceLayer, contacts_verdict, final_surface

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = ["KMCResult", "KMCSettings", "KMCState", "run_off_lattice_kmc"]


@dataclass(frozen=True)
class KMCSettings:
    """How a run is made: it ends after ``pulse_time_s``, or ``max_events`` events, or when
    nothing more can happen.  The others are as in
    :class:`~srxnkit.surfaces.gcmc.GCMCSettings`."""

    pulse_time_s: float
    max_events: int
    orientation_tries: int = 12
    contact_scale: float = CONTACT_SCALE
    intact_contact_scale: float | None = None
    max_tilt_deg: float = 15.0
    seed: int = 0

    def __post_init__(self) -> None:
        check_settings(
            positive={n: getattr(self, n) for n in (
                "pulse_time_s", "max_events", "orientation_tries")},
            not_negative=dict(contact_scale=self.contact_scale, max_tilt_deg=self.max_tilt_deg,
                              intact_contact_scale=self.intact_contact_scale or 0.0))
        for name in ("max_events", "orientation_tries", "seed"):
            if isinstance(getattr(self, name), bool) or int(getattr(self, name)) != getattr(
                    self, name):
                raise ValueError(f"{name} must be a whole number")
        if self.max_tilt_deg > 180.0:
            raise ValueError("max_tilt_deg is at most 180")


@dataclass(frozen=True, eq=False)
class KMCState:
    """The surface at a moment, for a rate that depends on it: ``counts`` -- molecules by
    species; ``fractional_coverage`` -- of the sites."""

    time_s: float
    n_events: int
    counts: dict[str, int]
    coverage_nm2: float
    fractional_coverage: float
    _structure: Callable = field(repr=False)

    @property
    def atoms(self) -> Atoms:
        """The structure, made when it is asked for."""
        return self._structure()


@dataclass
class KMCResult:
    """The surface at the end of a pulse, and when what happened.

    ``time_s`` -- the end: the pulse time, or the last event when ``stopped`` says
    ``"max_events"``.  ``stopped`` is ``"pulse_time"``, ``"max_events"`` or ``"no_event"``,
    when every rate was 0.  ``history`` -- one dict for each event, the first for the
    start: ``time_s``, ``n_adsorbed``, ``coverage_nm2``, ``event`` (``"adsorb"`` or
    ``"desorb"``), ``event_species``, ``site_index``, ``counts``, ``sites_occupied``.
    ``blocked_places`` -- by species, the free places without room in the end.  The
    others are as in :class:`~srxnkit.surfaces.gcmc.GCMCResult`.
    """

    atoms: Atoms
    time_s: float
    stopped: str
    coverage_nm2: float
    fractional_coverage: float
    occupied_sites: tuple[int, ...]
    free_sites: tuple[int, ...]
    open_sites: tuple
    history: list[dict]
    counts: dict[str, int]
    blocked_places: dict[str, int]
    verdicts: GuardReport = field(repr=False)

    def coverage_at(self, time_s: ArrayLike) -> np.ndarray:
        """Molecules per nm^2 at each of ``time_s``, from 0 to the end of the run."""
        t = np.atleast_1d(np.asarray(time_s, float))
        if t.size and not (t.min() >= 0.0 and t.max() <= self.time_s * (1.0 + 1e-12)):
            raise ValueError(f"the run is from 0 to {self.time_s} s")
        when = np.array([h["time_s"] for h in self.history])
        return np.array([h["coverage_nm2"] for h in self.history])[
            np.searchsorted(when, t, side="right") - 1]


class _Pulse:
    """The events of one run.  What fits at a place is kept until something near it
    changes."""

    def __init__(self, layer: SurfaceLayer, rate_fn: Callable,
                 removal_rate_fn: Callable | None, settings: KMCSettings):
        self.layer, self.settings = layer, settings
        self.rate_fn, self.removal_rate_fn = rate_fn, removal_rate_fn
        self.rng = np.random.default_rng(settings.seed)
        self.time = 0.0
        self.room: dict = {}                      # (kind, place): the turns that fit
        self.can_leave: dict = {}                 # first site: whether it can
        self.centers = [np.array([layer.frame(k, p)[0] for p in range(len(kind.places))]
                                 ).reshape(-1, 3) for k, kind in enumerate(layer.kinds)]
        reach = max(b.reach for kind in layer.kinds for b in (kind.fragment, kind.intact) if b)
        lift = max((float(np.linalg.norm(
            layer.frame(k, 0, intact=True)[0] - layer.frame(k, 0)[0]))
            for k, kind in enumerate(layer.kinds) if kind.intact and len(kind.places)),
            default=0.0)
        self.near_A = 2.0 * (reach + lift + float(layer.around.radii.max())) + 3.0
        self.history = [self._entry(None, None, None)]

    def _entry(self, event, species, site) -> dict:
        layer, counts = self.layer, self.layer.counts()
        n = sum(counts.values())
        return dict(time_s=self.time, n_adsorbed=n,
                    coverage_nm2=group_density_per_nm2(n, layer.full), event=event,
                    event_species=species, site_index=site, counts=counts,
                    sites_occupied=int(layer.taken.sum()))

    def state(self) -> KMCState:
        layer, last = self.layer, self.history[-1]
        x, there = layer.x, layer.there
        return KMCState(self.time, len(self.history) - 1, dict(last["counts"]),
                        last["coverage_nm2"], float(layer.taken.mean()),
                        lambda: layer.structure(x, there))

    def turns_that_fit(self, kind: int, place: int) -> np.ndarray:
        """Those of new orientations with room at a place, or of the last ones tried
        when nothing near has changed since."""
        if (kind, place) not in self.room:
            turns = self.layer.turns(self.rng, kind, self.settings.orientation_tries,
                                     self.settings.max_tilt_deg)
            self.room[kind, place] = turns[self.layer.both_fit(kind, place, turns)[1]]
        return self.room[kind, place]

    def may_leave(self, site: int) -> bool:
        """Whether the whole molecule and what its sites gave up have room."""
        if site not in self.can_leave:
            m = self.layer.molecules[site]
            self.can_leave[site] = self.layer.group_fits(site) and bool(
                self.layer.both_fit(m.kind, m.place, m.turn[None])[0][0])
        return self.can_leave[site]

    def events(self) -> tuple:
        """``(events, rates)``: ``("adsorb", kind, place)`` or ``("desorb", kind, site)``."""
        layer, state, found, rates = self.layer, self.state(), [], []

        def add(event, function, sites, fraction):
            records = tuple(layer.anchors[s].site for s in sites)
            rate = float(function(records[0] if len(records) == 1 else records,
                                  layer.species[event[1]], fraction, state))
            if not (math.isfinite(rate) and rate >= 0.0):
                raise ValueError(f"a rate must be finite and not negative, not {rate!r}")
            if rate > 0.0:
                found.append(event)
                rates.append(rate)
        for kind in range(len(layer.kinds)):
            for place in layer.free_places(kind).tolist():
                fits = self.turns_that_fit(kind, place)
                if len(fits):
                    add(("adsorb", kind, place), self.rate_fn, layer.sites_of(kind, place),
                        len(fits) / self.settings.orientation_tries)
        if self.removal_rate_fn is not None:
            for site in layer.held():
                m = layer.molecules[site]
                if self.may_leave(site):
                    add(("desorb", m.kind, site), self.removal_rate_fn,
                        layer.sites_of(m.kind, m.place), 1.0)
        return found, np.array(rates)

    def happen(self, event: tuple) -> None:
        """Do it, and forget what was known of everything near."""
        what, kind, where = event
        layer = self.layer
        if what == "adsorb":
            fits, place = self.room[kind, where], where
            trial = layer.with_molecule(kind, place, fits[self.rng.integers(len(fits))])
        else:
            place, trial = layer.molecules[where].place, layer.without_molecule(where)
        layer.take(trial)
        at = self.centers[kind][place]
        for k, centers in enumerate(self.centers):
            for p in np.flatnonzero(self._near(centers, at)).tolist():
                self.room.pop((k, p), None)
        self.can_leave = {
            s: yes for s, yes in self.can_leave.items() if s in layer.molecules
            and not self._near(self.centers[layer.molecules[s].kind][
                [layer.molecules[s].place]], at)[0]}
        self.history.append(self._entry(what, layer.species[kind].name, trial.site))

    def _near(self, centers: np.ndarray, at: np.ndarray) -> np.ndarray:
        return np.linalg.norm(minimum_image(centers - at, self.layer.cell, self.layer.pbc),
                              axis=1) < self.near_A

    def run(self) -> str:
        """Until the time is over; how it ended."""
        for _ in range(self.settings.max_events):
            events, rates = self.events()
            total = float(rates.sum())
            if total <= 0.0:
                self.time = self.settings.pulse_time_s
                return "no_event"
            wait = -math.log(1.0 - self.rng.random()) / total
            if self.time + wait >= self.settings.pulse_time_s:
                self.time = self.settings.pulse_time_s
                return "pulse_time"
            self.time += wait
            chosen = np.searchsorted(np.cumsum(rates), self.rng.random() * total, side="right")
            self.happen(events[min(int(chosen), len(events) - 1)])
        return "max_events"


def _verdicts(pulse: _Pulse, stopped: str) -> GuardReport:
    report, short = GuardReport("kmc"), stopped == "max_events"
    report.add(Verdict(
        "kmc.whole_pulse", Severity.WARN if short else Severity.PASS,
        "the events ran out before the pulse was over" if short
        else "the pulse ran to its end", pulse.time, f"{pulse.settings.pulse_time_s} s",
        blind_to="whether the rates given are right, and any event that has none: diffusion, "
                 "reactions between what is on the surface"))
    report.add(contacts_verdict(pulse.layer, "kmc.contacts"))
    return report


def run_off_lattice_kmc(slab: Atoms, species: GCMCSpecies | Sequence[GCMCSpecies], *,
                        sites: Sequence, rate_fn: Callable, settings: KMCSettings,
                        removal_rate_fn: Callable | None = None) -> KMCResult:
    """Dose ``slab`` with ``species`` for a time; see the module docstring.

    ``sites`` -- as for :func:`~srxnkit.surfaces.gcmc.run_off_lattice_gcmc`.
    ``rate_fn(site, species, clear_fraction, state)`` -- the rate in 1/s at which a molecule
    of a species binds at a place that has room for it: ``site`` is a
    :class:`~srxnkit.surfaces.sites.Site`, a pair of them for a species with
    ``denticity=2``; ``clear_fraction`` is above 0; ``state`` a :class:`KMCState`.  The rates
    of all events are asked for again after each.  ``removal_rate_fn`` -- the same for a
    molecule that leaves, with 1.0 for ``clear_fraction``; without it none does.  A rate must
    not change with time while nothing happens.

    The same ``settings`` give the same run.
    """
    sites = list(sites)
    if not sites:
        raise ValueError("no sites")
    layer = SurfaceLayer(slab, sites, species, settings.contact_scale,
                         settings.intact_contact_scale)
    pulse = _Pulse(layer, rate_fn, removal_rate_fn, settings)
    stopped = pulse.run()
    atoms, open_sites = final_surface(layer, slab, sites)
    blocked = Counter({s.name: 0 for s in layer.species})
    for k, one in enumerate(layer.species):
        blocked[one.name] = sum(not len(pulse.turns_that_fit(k, p))
                                for p in layer.free_places(k).tolist())
    last = pulse.history[-1]
    return KMCResult(
        atoms=atoms, time_s=pulse.time, stopped=stopped, coverage_nm2=last["coverage_nm2"],
        fractional_coverage=float(layer.taken.mean()),
        occupied_sites=tuple(np.flatnonzero(layer.taken).tolist()),
        free_sites=tuple(np.flatnonzero(~layer.taken).tolist()), open_sites=open_sites,
        history=pulse.history, counts=layer.counts(), blocked_places=dict(blocked),
        verdicts=_verdicts(pulse, stopped))
