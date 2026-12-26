"""How much of a surface an inhibitor covers: grand canonical Monte Carlo on its
reactive sites, the molecules themselves off any lattice.

An inhibitor binds by an exchange: it brings a fragment, the site gives up its
terminal atom (the H of a silanol), and a byproduct leaves.  Two things limit how
many find room.  The fragments must fit beside each other; and each had to come as
the whole molecule, leaving group and all.  So two inhibitors that leave the same
fragment can cover a surface differently, as G. Kim, S. Han and Y. Kang found for
aminosilanes on silica (arXiv:2610.22911, 2026), whose method this follows.

A step inserts, removes or turns one molecule.  Its orientation is one of
``orientation_tries`` drawn from a continuous distribution, picked among those that
fit; ``W`` is the fraction that did.  With ``M`` free sites and ``N`` molecules::

    insert    min(1, M / (N + 1) * W * exp(-(dE - delta_mu) / kT))
    remove    min(1, N / (M + 1) / W * exp(-(dE + delta_mu) / kT))
    turn      min(1, W_new / W_old * exp(-dE / kT))

Several species share the sites, each with its own ``delta_mu``: a step takes any of them
as often as another, and ``M`` and ``N`` are the free places and the molecules of that one.
A place is a site, or two neighboring ones for a species that holds on to both
(:mod:`~srxnkit.surfaces.gcmc_moves`).

``W`` is what choosing among several tries costs: without it crowded states come out
too often (configurational bias, J. I. Siepmann and D. Frenkel, Mol. Phys. 75, 59,
1992).  Where nothing is in the way it is 1.  The whole molecule has to fit for a
removal too, which runs the insertion backwards.  When it does not, neither happens;
if only the insertion were refused, the steps would not balance.

``delta_mu_eV`` is the chemical potential of the inhibitor less that of the
byproduct.  Pressures, temperatures of the gas and entropies go into it before it
comes here.  A step's ``dE`` is that of the surface alone plus
``GCMCSpecies.reaction_energy_eV``, what the gas side adds.

With ``relax_steps`` each trial structure is relaxed, and its energy is that of the
relaxed one.  The steps then sample the minima, not the vibrations about them.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.contacts import CONTACT_SCALE
from ..numerics import check_settings
from ..numerics.units import kT
from ..validation.verdicts import GuardReport, Severity, Verdict
from .functional_groups import find_groups, group_density_per_nm2
from .gcmc_moves import (
    GCMCSpecies,
    Molecule,
    SurfaceLayer,
    bonds_verdict,
    bound_verdict,
    contacts_verdict,
    final_surface,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["GCMCResult", "GCMCSettings", "GCMCSpecies", "SpeciesCoverage",
           "run_off_lattice_gcmc"]

MOVES = ("insert", "delete", "reorient")
#: groups looked for when no sites are given, in this order
DEFAULT_GROUPS = ("O-H", "N-H")
#: a coverage has settled when the last two quarters of a run differ by no more than
#: this fraction of the sites, or half a molecule
SETTLED_WITHIN = 0.02


@dataclass(frozen=True)
class GCMCSettings:
    """How a run is made.

    ``move_weights`` -- how often to insert, remove and turn, in any proportion.
    ``orientation_tries`` -- orientations drawn for each step, tilted from the bond's
    direction by at most ``max_tilt_deg``.  ``contact_scale`` -- times the sum of van der
    Waals radii, the least distance of two atoms not bonded (0: nothing is in the way);
    ``intact_contact_scale`` -- the same for the whole molecule.  ``relax_steps`` -- at
    most so many steps of relaxation of each trial, to ``relax_fmax`` eV/A.
    ``record_every`` -- steps between two entries of the history.
    """

    temperature_K: float
    delta_mu_eV: float
    n_steps: int
    move_weights: tuple[float, float, float] = (0.4, 0.4, 0.2)
    orientation_tries: int = 12
    contact_scale: float = CONTACT_SCALE
    intact_contact_scale: float | None = None
    relax_steps: int = 0
    seed: int = 0
    max_tilt_deg: float = 15.0
    relax_fmax: float = 0.05
    record_every: int = 1

    def __post_init__(self) -> None:
        check_settings(
            positive={n: getattr(self, n) for n in (
                "temperature_K", "n_steps", "orientation_tries", "relax_fmax",
                "record_every")},
            not_negative=dict(contact_scale=self.contact_scale, relax_steps=self.relax_steps,
                              intact_contact_scale=self.intact_contact_scale or 0.0,
                              max_tilt_deg=self.max_tilt_deg))
        for name in ("n_steps", "orientation_tries", "relax_steps", "record_every", "seed"):
            if isinstance(getattr(self, name), bool) or int(getattr(self, name)) != getattr(
                    self, name):
                raise ValueError(f"{name} must be a whole number")
        if not (math.isfinite(self.temperature_K) and math.isfinite(self.delta_mu_eV)):
            raise ValueError("temperature_K and delta_mu_eV must be finite")
        if self.max_tilt_deg > 180.0:
            raise ValueError("max_tilt_deg is at most 180")
        weights = np.asarray(self.move_weights, float)
        if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() \
                or weights.sum() <= 0:
            raise ValueError("move_weights are three numbers, none negative, not all 0")
        object.__setattr__(self, "move_weights", tuple((weights / weights.sum()).tolist()))


@dataclass(frozen=True)
class SpeciesCoverage:
    """One species at the end of a run: its molecules, how many on a nm^2, and its share
    of the ``acceptance_rates`` of the result."""

    n_adsorbed: int
    coverage_nm2: float
    acceptance_rates: dict[str, float]


@dataclass
class GCMCResult:
    """The surface at the end of a run, and how it got there.

    ``atoms`` -- the surface with its inhibitors last, their roles attached
    (:func:`~srxnkit.graphs.roles.read_roles`).  ``occupied_sites``, ``free_sites`` --
    by their place in the sites given; ``open_sites`` -- the records of the free ones,
    numbered as in ``atoms``.  ``history`` -- one dict every ``record_every`` steps:
    ``step``, ``n_adsorbed``, ``coverage_nm2``, ``energy_eV``, ``move``, ``accepted``,
    ``reject_reason``, ``species`` (of the move), ``counts`` (molecules by species) and
    ``sites_occupied``.  ``coverage_nm2`` counts molecules, ``fractional_coverage`` the
    sites they hold; ``by_species`` -- a :class:`SpeciesCoverage` for each name.
    ``acceptance_rates`` -- accepted over tried by move, and how many
    insertions had no room for the whole molecule (``intact_blocked``) or the fragment
    (``fragment_blocked``), and how many removals had none (``delete_blocked``).
    """

    atoms: Atoms
    coverage_nm2: float
    fractional_coverage: float
    occupied_sites: tuple[int, ...]
    free_sites: tuple[int, ...]
    open_sites: tuple
    history: list[dict]
    acceptance_rates: dict[str, float]
    verdicts: GuardReport = field(repr=False)
    by_species: dict[str, SpeciesCoverage] = field(default_factory=dict)

    def mean_fraction(self, skip: float = 0.5) -> float:
        """The mean fraction of occupied sites after the first ``skip`` of the run."""
        total = len(self.occupied_sites) + len(self.free_sites)
        return float(np.mean([h["sites_occupied"] for h in self._after(skip)])) / total

    def mean_counts(self, skip: float = 0.5) -> dict[str, float]:
        """The mean number of molecules of each species after the first ``skip`` of the
        run."""
        kept = self._after(skip)
        return {name: float(np.mean([h["counts"][name] for h in kept]))
                for name in self.by_species}

    def _after(self, skip: float) -> list:
        if not 0.0 <= skip < 1.0:
            raise ValueError("skip is a fraction of the run, below 1")
        return self.history[int(skip * len(self.history)):]


def _default_sites(slab) -> list:
    for pattern in DEFAULT_GROUPS:
        found = find_groups(slab, pattern, operations=())
        if found:
            return found
    raise ValueError(f"no {' or '.join(DEFAULT_GROUPS)} on the upper side of the slab: give "
                     "the sites, from find_groups, find_dangling_bonds or slab_sites")


class _Energy:
    """``(energy, positions)`` of a structure, relaxed where asked."""

    def __init__(self, source, settings: GCMCSettings):
        self.source, self.settings = source, settings
        self.calculates = hasattr(source, "get_potential_energy")
        if source is not None and not self.calculates and not callable(source):
            raise TypeError("energy is an ASE calculator or a function of the structure")
        if settings.relax_steps and not self.calculates:
            raise ValueError("relax_steps needs an ASE calculator; a function may relax the "
                             "structure itself and return (energy, positions)")

    def __call__(self, atoms: Atoms) -> tuple:
        if self.calculates:
            atoms.calc = self.source
            if self.settings.relax_steps:
                from ase.optimize import BFGS
                BFGS(atoms, logfile=None).run(fmax=self.settings.relax_fmax,
                                              steps=self.settings.relax_steps)
            energy, x = atoms.get_potential_energy(), atoms.get_positions()
        else:
            energy, x = self.source(atoms), None
            if isinstance(energy, tuple):
                energy, x = energy
            x = atoms.get_positions() if x is None else np.array(x, float)
        if not math.isfinite(energy) or x.shape != (len(atoms), 3) or not np.isfinite(x).all():
            raise ValueError("the potential gave an energy or positions that are not finite")
        return float(energy), x


class _Run:
    """The steps of one run."""

    def __init__(self, layer: SurfaceLayer, energy: _Energy, settings: GCMCSettings):
        self.layer, self.energy, self.settings = layer, energy, settings
        self.rng = np.random.default_rng(settings.seed)
        self.beta = 1.0 / kT(settings.temperature_K)
        self.delta_mu = [settings.delta_mu_eV if s.delta_mu_eV is None else s.delta_mu_eV
                         for s in layer.species]
        self.level, layer.x = self.evaluate(layer.x, layer.there)
        self.tried: Counter = Counter()
        self.refused: Counter = Counter()
        self.history: list[dict] = []

    def evaluate(self, x: np.ndarray, there: np.ndarray) -> tuple:
        if self.energy.source is None:
            return 0.0, x
        energy, relaxed = self.energy(self.layer.structure(x, there))
        x = x.copy()
        x[np.flatnonzero(there)] = relaxed
        return energy, x

    def turns(self, kind: int, count: int) -> np.ndarray:
        return self.layer.turns(self.rng, kind, count, self.settings.max_tilt_deg)

    def _with_present(self, molecule) -> np.ndarray:
        """The orientation a molecule has, and as many others as make up the tries."""
        return np.concatenate([molecule.turn[None], self.turns(
            molecule.kind, self.settings.orientation_tries - 1)])

    def _some_kind(self) -> int:
        """Any species, each as often: the reverse step asks the same way."""
        n = len(self.layer.species)
        return int(self.rng.integers(n)) if n > 1 else 0

    def insert(self) -> tuple:
        kind, layer = self._some_kind(), self.layer
        free = layer.free_places(kind)
        if not len(free):
            return kind, "no_free_site"
        place = int(free[self.rng.integers(len(free))])
        turns = self.turns(kind, self.settings.orientation_tries)
        whole, both = layer.both_fit(kind, place, turns)
        if not whole.any():
            return kind, "steric_intact"
        if not both.any():
            return kind, "steric_fragment"
        turn = turns[self.rng.choice(np.flatnonzero(both))]
        weight = math.log(len(free) / (len(layer.held(kind)) + 1)) + math.log(both.mean())
        return kind, layer.with_molecule(
            kind, place, turn, weight + self._asked(1, 0) + self.beta * self.delta_mu[kind])

    def delete(self) -> tuple:
        kind, layer = self._some_kind(), self.layer
        held = layer.held(kind)
        if not held:
            return kind, "no_occupied_site"
        site = held[self.rng.integers(len(held))]
        molecule = layer.molecules[site]
        if not layer.group_fits(site):
            return kind, "steric_group"
        whole, both = layer.both_fit(kind, molecule.place, self._with_present(molecule))
        if not whole[0]:
            return kind, "steric_intact"
        both[0] = True                                # it is there
        after = _free_without(layer, molecule)
        weight = math.log(len(held) / after) - math.log(both.mean())
        return kind, layer.without_molecule(
            site, weight + self._asked(0, 1) - self.beta * self.delta_mu[kind])

    def reorient(self) -> tuple:
        layer = self.layer
        held = layer.held()
        if not held:
            return 0, "no_occupied_site"
        molecule = layer.molecules[held[self.rng.integers(len(held))]]
        kind, place = molecule.kind, molecule.place
        turns = self.turns(kind, self.settings.orientation_tries)
        fits = layer.fits(kind, place, turns)
        if not fits.any():
            return kind, "steric_fragment"
        before = layer.fits(kind, place, self._with_present(molecule))
        before[0] = True
        turn = turns[self.rng.choice(np.flatnonzero(fits))]
        return kind, layer.with_molecule(kind, place, turn,
                                         math.log(fits.mean() / before.mean()))

    def _asked(self, move: int, back: int) -> float:
        """What is owed when a move and its reverse are not tried equally often."""
        weights = self.settings.move_weights
        return math.log(weights[move] / weights[back]) if weights[0] and weights[1] else 0.0

    def step(self, number: int) -> None:
        layer = self.layer
        move = MOVES[min(2, int(np.searchsorted(np.cumsum(self.settings.move_weights),
                                                self.rng.random(), side="right")))]
        kind, trial = getattr(self, move)()
        self.tried[move, kind] += 1
        reason = trial if isinstance(trial, str) else None
        if reason is None:
            level, x = self.evaluate(trial.x, trial.there)
            gained = {"insert": 1, "delete": -1, "reorient": 0}[move]
            rise = level - self.level + gained * layer.species[kind].reaction_energy_eV
            if math.log(1.0 - self.rng.random()) <= trial.log_weight - self.beta * rise:
                self.level = level
                layer.take(trial, x)
            else:
                reason = "metropolis"
        self.refused[move, kind, reason] += 1
        if number % self.settings.record_every == 0 or number == self.settings.n_steps:
            counts = layer.counts()
            n = sum(counts.values())
            gas = sum(counts[s.name] * s.reaction_energy_eV for s in layer.species)
            self.history.append(dict(
                step=number, n_adsorbed=n, coverage_nm2=group_density_per_nm2(n, layer.full),
                energy_eV=self.level + gas, move=move, accepted=reason is None,
                reject_reason=reason, species=layer.species[kind].name, counts=counts,
                sites_occupied=int(layer.taken.sum())))

    def times(self, move: str, reason: str | None, kind: int | None = None) -> int:
        """How often a move ended so, for one species or for all."""
        return sum(self.refused[move, k, reason] for k in range(len(self.layer.species))
                   if kind is None or k == kind)

    def rates(self, kind: int | None = None) -> dict:
        kinds = range(len(self.layer.species)) if kind is None else (kind,)
        tried = {m: sum(self.tried[m, k] for k in kinds) for m in MOVES}
        out = {m: self.times(m, None, kind) / tried[m] if tried[m] else 0.0 for m in MOVES}
        return {**out, "intact_blocked": float(self.times("insert", "steric_intact", kind)),
                "fragment_blocked": float(self.times("insert", "steric_fragment", kind)),
                "delete_blocked": float(self.times("delete", "steric_intact", kind)
                                        + self.times("delete", "steric_group", kind))}


def _free_without(layer: SurfaceLayer, molecule: Molecule) -> int:
    """The free places of a molecule's kind once it has left."""
    sites = layer.sites_of(molecule.kind, molecule.place)
    layer.taken[sites] = False
    count = len(layer.free_places(molecule.kind))
    layer.taken[sites] = True
    return count


def _verdicts(run: _Run, slab) -> GuardReport:
    layer, settings, report = run.layer, run.settings, GuardReport("gcmc")
    n = np.array([h["n_adsorbed"] for h in run.history], float)
    quarter = len(n) // 4
    allowed = max(0.5, SETTLED_WITHIN * len(layer.anchors))
    drift = abs(n[-quarter:].mean() - n[-2 * quarter:-quarter].mean()) if quarter else math.inf
    report.add(Verdict(
        "gcmc.plateau", Severity.PASS if drift <= allowed else Severity.WARN,
        "the coverage has settled" if drift <= allowed else "the coverage still changes",
        float(drift) if quarter else None,
        f"mean molecules in the last two quarters apart by at most {allowed:.2f}",
        blind_to="a state that the steps tried do not lead out of"))
    report.add(contacts_verdict(layer, "gcmc.contacts"))
    if run.energy.source is not None:
        report.add(bound_verdict(layer, "gcmc.fragments_bound"))
        report.add(bonds_verdict(layer, slab, "gcmc.bonds_kept"))
    both = min(run.times("insert", None), run.times("delete", None))
    report.add(Verdict(
        "gcmc.reversible", Severity.PASS if both else Severity.INFO,
        "molecules came and left" if both else
        "molecules only came: the surface filled up as far as it went, which is not an "
        "average over arrangements" if run.times("insert", None) else "nothing adsorbed",
        float(both), "both insertions and removals accepted",
        blind_to=("motion of the atoms: the molecules are rigid" if not settings.relax_steps
                  else "vibrations: each structure counts with the energy of its minimum")
        + "; how fast anything happens; everything at another temperature"))
    return report


def run_off_lattice_gcmc(slab: Atoms, species: GCMCSpecies | Sequence[GCMCSpecies],
                         settings: GCMCSettings, *, sites: Sequence | None = None,
                         energy: Calculator | Callable | None = None) -> GCMCResult:
    """Cover ``slab`` with ``species`` at a given chemical potential; see the module
    docstring for the steps.

    Several ``species`` compete for the sites, each at its own ``delta_mu_eV`` or that of
    the settings, some on one site and some on two (``denticity``).

    ``sites`` -- where it can bind, as
    :func:`~srxnkit.surfaces.functional_groups.find_groups`,
    :func:`~srxnkit.surfaces.dangling_bonds.find_dangling_bonds` or
    :func:`~srxnkit.surfaces.placement.slab_sites` give them; by default every O-H of the
    upper side, or N-H when there is none.  They need no symmetry.  A binding group gives
    up its terminal atom.

    ``energy`` -- an ASE calculator, or a function of the structure that returns its
    energy in eV, or ``(energy, positions)`` when it relaxes it.  Without one the
    structures have no energy, and ``reaction_energy_eV`` alone decides.

    The same ``settings`` give the same run.  Molecules already on ``slab`` with the
    role of an inhibitor stay and are in the way, so a second kind can follow a first:
    pass on ``result.atoms`` and ``result.open_sites``.
    """
    sites = list(_default_sites(slab) if sites is None else sites)
    if not sites:
        raise ValueError("no sites")
    layer = SurfaceLayer(slab, sites, species, settings.contact_scale,
                         settings.intact_contact_scale)
    run = _Run(layer, _Energy(energy, settings), settings)
    for number in range(1, settings.n_steps + 1):
        run.step(number)
    atoms, open_sites = final_surface(layer, slab, sites)
    counts = layer.counts()
    by_species = {s.name: SpeciesCoverage(
        counts[s.name], group_density_per_nm2(counts[s.name], slab), run.rates(k))
        for k, s in enumerate(layer.species)}
    return GCMCResult(
        atoms=atoms, coverage_nm2=group_density_per_nm2(sum(counts.values()), slab),
        fractional_coverage=float(layer.taken.mean()),
        occupied_sites=tuple(np.flatnonzero(layer.taken).tolist()),
        free_sites=tuple(np.flatnonzero(~layer.taken).tolist()), open_sites=open_sites,
        history=run.history, acceptance_rates=run.rates(), verdicts=_verdicts(run, slab),
        by_species=by_species)
