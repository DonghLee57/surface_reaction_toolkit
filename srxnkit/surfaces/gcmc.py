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
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ..graphs.bonds import BOND_SCALE, covalent_distance
from ..graphs.contacts import CONTACT_SCALE
from ..graphs.roles import AtomRole, StructureRoles, attach_roles, read_roles
from ..numerics import check_settings, minimum_image
from ..numerics.units import kT
from ..validation.verdicts import GuardReport, Severity, Verdict
from .functional_groups import ReactiveGroup, find_groups, group_density_per_nm2
from .sites import Site
from .steric_fit import Body, Surroundings, anchors_of, random_turns

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from numpy.typing import ArrayLike

__all__ = ["GCMCResult", "GCMCSettings", "GCMCSpecies", "run_off_lattice_gcmc"]

MOVES = ("insert", "delete", "reorient")
#: groups looked for when no sites are given, in this order
DEFAULT_GROUPS = ("O-H", "N-H")
#: a coverage has settled when the last two quarters of a run differ by no more than
#: this fraction of the sites, or half a molecule
SETTLED_WITHIN = 0.02


@dataclass(frozen=True, eq=False)
class GCMCSpecies:
    """An inhibitor: what it leaves on the surface, and what it comes as.

    ``fragment`` -- what stays, bound by atom ``binding``; ``axis`` -- the direction in
    it that points away from the surface (default: where the rest of it lies).
    ``intact`` -- the whole molecule before its leaving group is gone, with
    ``intact_binding`` and ``intact_axis``; without it only the fragment has to fit.
    ``reaction_energy_eV`` -- added to the energy of each insertion: the byproduct less
    the molecule from the gas, or the whole reaction energy when there is no potential.
    ``bond_length_A`` -- from the surface atom to the fragment (default: covalent radii);
    ``intact_distance_A`` -- to the whole molecule, not bonded yet (default: as near as
    two atoms that are not come, :func:`~srxnkit.graphs.contacts.contact_distance`).
    """

    name: str
    fragment: Atoms
    intact: Atoms | None = None
    reaction_energy_eV: float = 0.0
    binding: int = 0
    axis: ArrayLike | None = None
    intact_binding: int = 0
    intact_axis: ArrayLike | None = None
    bond_length_A: float | None = None
    intact_distance_A: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.reaction_energy_eV):
            raise ValueError("reaction_energy_eV must be finite")
        check_settings(positive={n: v for n in ("bond_length_A", "intact_distance_A")
                                 if (v := getattr(self, n)) is not None})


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


@dataclass
class GCMCResult:
    """The surface at the end of a run, and how it got there.

    ``atoms`` -- the surface with its inhibitors last, their roles attached
    (:func:`~srxnkit.graphs.roles.read_roles`).  ``occupied_sites``, ``free_sites`` --
    by their place in the sites given; ``open_sites`` -- the records of the free ones,
    numbered as in ``atoms``.  ``history`` -- one dict every ``record_every`` steps:
    ``step``, ``n_adsorbed``, ``coverage_nm2``, ``energy_eV``, ``move``, ``accepted``,
    ``reject_reason``.  ``acceptance_rates`` -- accepted over tried by move, and how many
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

    def mean_fraction(self, skip: float = 0.5) -> float:
        """The mean fraction of occupied sites after the first ``skip`` of the run."""
        if not 0.0 <= skip < 1.0:
            raise ValueError("skip is a fraction of the run, below 1")
        kept = self.history[int(skip * len(self.history)):]
        total = len(self.occupied_sites) + len(self.free_sites)
        return float(np.mean([h["n_adsorbed"] for h in kept])) / total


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


@dataclass
class _Trial:
    """A state that a step may lead to, and the logarithm of what its orientations
    weigh in the acceptance."""

    x: np.ndarray
    there: np.ndarray
    turn: np.ndarray | None
    site: int
    log_weight: float


class _Layer:
    """The surface and what is on it.  Every site has a slot of atoms at the end for its
    fragment, and ``there`` says which atoms of the whole list exist."""

    def __init__(self, slab, sites, species: GCMCSpecies, settings: GCMCSettings):
        self.settings, self.species = settings, species
        self.anchors = anchors_of(slab, sites)
        self.fragment = Body.of(species.fragment, species.binding, species.axis)
        self.intact = None if species.intact is None else Body.of(
            species.intact, species.intact_binding, species.intact_axis)
        self.n_slab, n, m = len(slab), len(self.fragment.symbols), len(self.anchors)
        self.full = _with_slots(slab, species.fragment, m)
        self.x = self.full.get_positions()
        self.there = np.arange(len(self.full)) < self.n_slab
        self.turn: list = [None] * m
        self.around = Surroundings(self.full.get_chemical_symbols(), slab.cell[:], slab.pbc)
        self.offsets = [a.offset(slab, self.fragment.symbols[self.fragment.binding],
                                 species.bond_length_A) for a in self.anchors]
        self.intact_offsets = None if self.intact is None else [
            a.offset(slab, self.intact.symbols[self.intact.binding],
                     species.intact_distance_A, bonded=False) for a in self.anchors]
        near = Surroundings.bonds_from(slab, self.anchors)
        parents = [a.held_by[0] for a in self.anchors]
        slots = (near[:, parents, None] + 1 + self.fragment.bonds_away).reshape(m, m * n)
        self.bonds_away = np.hstack([near, slots])
        self.terminals = {k: (a.terminal, minimum_image(
            self.x[a.terminal] - self.x[a.parent], slab.cell[:], slab.pbc),
            Body.of(slab[[a.terminal]])) for k, a in enumerate(self.anchors)
            if a.terminal is not None}

    def slot(self, site: int) -> slice:
        n = len(self.fragment.symbols)
        return slice(self.n_slab + site * n, self.n_slab + (site + 1) * n)

    def occupied(self, yes: bool = True) -> list:
        return [k for k, turn in enumerate(self.turn) if (turn is not None) == yes]

    def center(self, site: int, *, intact: bool = False) -> np.ndarray:
        offset = (self.intact_offsets if intact else self.offsets)[site]
        parent = self.anchors[site].parent
        return offset if parent is None else self.x[parent] + offset

    def poses(self, body: Body, site: int, turns: np.ndarray) -> np.ndarray:
        return body.x @ (self.anchors[site].axis @ turns).transpose(0, 2, 1)

    def fits(self, site: int, turns: np.ndarray, *, intact: bool) -> np.ndarray:
        """Which of ``turns`` leave room on ``site``, whatever is on it now."""
        settings = self.settings
        scale = settings.contact_scale
        if intact and settings.intact_contact_scale is not None:
            scale = settings.intact_contact_scale
        there = self.there.copy()
        there[self.slot(site)] = False
        if site in self.terminals:
            there[self.terminals[site][0]] = False
        body = self.intact if intact else self.fragment
        return self.around.fits(body, self.poses(body, site, turns),
                                self.center(site, intact=intact), self.x, there,
                                self.bonds_away[site], scale)

    def both_fit(self, site: int, turns: np.ndarray) -> tuple:
        """``(the whole molecule fits, it and the fragment do)`` for each of ``turns``."""
        whole = (np.ones(len(turns), bool) if self.intact is None
                 else self.fits(site, turns, intact=True))
        both = whole.copy()
        if whole.any():
            both[whole] = self.fits(site, turns[whole], intact=False)
        return whole, both

    def terminal_fits(self, site: int) -> bool:
        """Whether what the site gave up has room among the other fragments."""
        if site not in self.terminals:
            return True
        _, offset, body = self.terminals[site]
        there = self.there.copy()
        there[:self.n_slab] = False
        there[self.slot(site)] = False
        return bool(self.around.fits(
            body, np.zeros((1, 1, 3)), self.x[self.anchors[site].parent] + offset, self.x,
            there, self.bonds_away[site], self.settings.contact_scale)[0])

    def with_fragment(self, site: int, turn: np.ndarray, log_weight: float) -> _Trial:
        x, there = self.x.copy(), self.there.copy()
        x[self.slot(site)] = (self.center(site)
                              + self.poses(self.fragment, site, turn[None])[0])
        there[self.slot(site)] = True
        if site in self.terminals:
            there[self.terminals[site][0]] = False
        return _Trial(x, there, turn, site, log_weight)

    def without_fragment(self, site: int, log_weight: float) -> _Trial:
        x, there = self.x.copy(), self.there.copy()
        there[self.slot(site)] = False
        if site in self.terminals:
            terminal, offset, _ = self.terminals[site]
            there[terminal] = True
            x[terminal] = self.x[self.anchors[site].parent] + offset
        return _Trial(x, there, None, site, log_weight)

    def structure(self, x: np.ndarray, there: np.ndarray) -> Atoms:
        """The atoms that exist, the constraints of the slab kept."""
        index = np.flatnonzero(there)
        out = self.full[index]
        out.set_positions(x[index], apply_constraint=False)
        return out


def _with_slots(slab, fragment, count: int):
    """A copy of ``slab`` with ``count`` copies of ``fragment`` behind it."""
    from ase import Atoms
    full = slab.copy()
    full.calc = None
    attach_roles(full, None)
    constraints = full.constraints
    full.set_constraint()
    full += Atoms(fragment.get_chemical_symbols() * count,
                  np.zeros((count * len(fragment), 3)))
    full.set_constraint(constraints)
    return full


class _Run:
    """The steps of one run."""

    def __init__(self, layer: _Layer, energy: _Energy, settings: GCMCSettings):
        self.layer, self.energy, self.settings = layer, energy, settings
        self.rng = np.random.default_rng(settings.seed)
        self.beta = 1.0 / kT(settings.temperature_K)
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

    def turns(self, count: int) -> np.ndarray:
        return random_turns(self.rng, count, self.settings.max_tilt_deg)

    def _with_present(self, site: int) -> np.ndarray:
        """The orientation a molecule has, and as many others as make up the tries."""
        return np.concatenate([self.layer.turn[site][None],
                               self.turns(self.settings.orientation_tries - 1)])

    def insert(self, free: list, taken: list) -> _Trial | str:
        if not free:
            return "no_free_site"
        site = free[self.rng.integers(len(free))]
        turns = self.turns(self.settings.orientation_tries)
        whole, both = self.layer.both_fit(site, turns)
        if not whole.any():
            return "steric_intact"
        if not both.any():
            return "steric_fragment"
        turn = turns[self.rng.choice(np.flatnonzero(both))]
        weight = math.log(len(free) / (len(taken) + 1)) + math.log(both.mean())
        return self.layer.with_fragment(
            site, turn, weight + self._asked(1, 0) + self.beta * self.settings.delta_mu_eV)

    def delete(self, free: list, taken: list) -> _Trial | str:
        if not taken:
            return "no_occupied_site"
        site = taken[self.rng.integers(len(taken))]
        if not self.layer.terminal_fits(site):
            return "steric_group"
        whole, both = self.layer.both_fit(site, self._with_present(site))
        if not whole[0]:
            return "steric_intact"
        both[0] = True                                # it is there
        weight = math.log(len(taken) / (len(free) + 1)) - math.log(both.mean())
        return self.layer.without_fragment(
            site, weight + self._asked(0, 1) - self.beta * self.settings.delta_mu_eV)

    def reorient(self, free: list, taken: list) -> _Trial | str:
        if not taken:
            return "no_occupied_site"
        site = taken[self.rng.integers(len(taken))]
        turns = self.turns(self.settings.orientation_tries)
        fits = self.layer.fits(site, turns, intact=False)
        if not fits.any():
            return "steric_fragment"
        before = self.layer.fits(site, self._with_present(site), intact=False)
        before[0] = True
        turn = turns[self.rng.choice(np.flatnonzero(fits))]
        return self.layer.with_fragment(site, turn, math.log(fits.mean() / before.mean()))

    def _asked(self, move: int, back: int) -> float:
        """What is owed when a move and its reverse are not tried equally often."""
        weights = self.settings.move_weights
        return math.log(weights[move] / weights[back]) if weights[0] and weights[1] else 0.0

    def step(self, number: int) -> None:
        layer = self.layer
        free, taken = layer.occupied(False), layer.occupied()
        move = MOVES[min(2, int(np.searchsorted(np.cumsum(self.settings.move_weights),
                                                self.rng.random(), side="right")))]
        self.tried[move] += 1
        trial = getattr(self, move)(free, taken)
        reason = trial if isinstance(trial, str) else None
        if reason is None:
            level, x = self.evaluate(trial.x, trial.there)
            gained = {"insert": 1, "delete": -1, "reorient": 0}[move]
            rise = level - self.level + gained * layer.species.reaction_energy_eV
            if math.log(1.0 - self.rng.random()) <= trial.log_weight - self.beta * rise:
                layer.x, layer.there, self.level = x, trial.there, level
                layer.turn[trial.site] = trial.turn
            else:
                reason = "metropolis"
        self.refused[move, reason] += 1
        if number % self.settings.record_every == 0 or number == self.settings.n_steps:
            n = len(layer.occupied())
            self.history.append(dict(
                step=number, n_adsorbed=n, coverage_nm2=group_density_per_nm2(n, layer.full),
                energy_eV=self.level + n * layer.species.reaction_energy_eV, move=move,
                accepted=reason is None, reject_reason=reason))

    def rates(self) -> dict:
        out = {m: self.refused[m, None] / self.tried[m] if self.tried[m] else 0.0
               for m in MOVES}
        return {**out, "intact_blocked": float(self.refused["insert", "steric_intact"]),
                "fragment_blocked": float(self.refused["insert", "steric_fragment"]),
                "delete_blocked": float(self.refused["delete", "steric_intact"]
                                        + self.refused["delete", "steric_group"])}


def _roles(layer: _Layer, slab, index: np.ndarray) -> StructureRoles:
    """The roles of the final structure: those the slab had, the fragments as
    inhibitors, the groups still free as reactive, and the rest of it the solid."""
    from ase.constraints import FixAtoms
    before = read_roles(slab)
    table = dict.fromkeys(range(layer.n_slab), AtomRole.SUBSTRATE)
    groups: dict = {}
    if before is not None:
        table |= before.by_atom
        groups = {n: set(some) for n, some in before.groups
                  if before.by_atom[some[0]] is not AtomRole.REACTIVE_GROUP}
    ours: dict = {}
    for site, anchor in enumerate(layer.anchors):
        if anchor.parent is None:
            continue
        table[anchor.parent] = AtomRole.SUBSTRATE
        if layer.turn[site] is None:
            ours.setdefault(anchor.parent, {anchor.parent}).update(
                () if anchor.terminal is None else (anchor.terminal,))
    held = {i for some in groups.values() for i in some}
    for parent, some in ours.items():
        table |= dict.fromkeys(some, AtomRole.REACTIVE_GROUP)
        if not some & held:
            groups[f"site-{parent}"] = some
    names = (f"{layer.species.name}-{k}" for k in range(1, 10**9))
    for site in layer.occupied():
        some = range(*layer.slot(site).indices(len(layer.full)))
        table |= dict.fromkeys(some, AtomRole.INHIBITOR)
        groups[next(n for n in names if n not in groups)] = set(some)
    new = {int(old): k for k, old in enumerate(index)}
    by_role: dict = {}
    for i, role in table.items():
        if i in new:
            by_role.setdefault(role, []).append(new[i])
    frozen = {int(i) for c in slab.constraints if isinstance(c, FixAtoms) for i in c.index}
    frozen |= set() if before is None else before.frozen
    return StructureRoles.from_atoms(
        by_role, groups={n: [new[i] for i in some if i in new] for n, some in groups.items()
                         if any(i in new for i in some)},
        frozen=[new[i] for i in frozen if i in new])


def _renumbered(given, anchor, x: np.ndarray, new: dict) -> Any:
    """A site's record for the final structure."""
    if isinstance(given, ReactiveGroup):
        return replace(given, parent=new[given.parent], terminal=new[given.terminal])
    site: Site = anchor.site
    if anchor.parent is None:
        return site
    position = x[anchor.terminal] if anchor.terminal is not None else site.position
    return replace(site, atom=new[anchor.parent], position=np.array(position))


def _verdicts(run: _Run, final) -> GuardReport:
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
    taken = layer.occupied()
    clear = [bool(layer.around.fits(
        layer.fragment, (layer.x[layer.slot(s)] - layer.x[layer.slot(s)][
            layer.fragment.binding])[None], layer.x[layer.slot(s)][layer.fragment.binding],
        layer.x, _others(layer, s), layer.bonds_away[s],
        settings.contact_scale * (1.0 - 1e-9))[0]) for s in taken]
    crowded = clear.count(False)
    report.add(Verdict(
        "gcmc.contacts", Severity.WARN if crowded else Severity.PASS,
        "fragments nearer to something than the contact scale" if crowded
        else "every fragment is clear of the rest", float(crowded), "none",
        blind_to="strain and attraction: only distances are looked at"))
    if run.energy.source is not None:
        loose = [s for s in taken if (a := layer.anchors[s]).parent is not None
                 and np.linalg.norm(minimum_image(
                     layer.x[layer.slot(s)][layer.fragment.binding] - layer.x[a.parent],
                     final.cell[:], final.pbc)) > BOND_SCALE * max(
                         covalent_distance(layer.full[a.parent].symbol,
                                           layer.fragment.symbols[layer.fragment.binding]),
                         layer.species.bond_length_A or 0.0)]
        report.add(Verdict(
            "gcmc.fragments_bound", Severity.FAIL if loose else Severity.PASS,
            "fragments came off their sites" if loose else "every fragment is on its site",
            float(len(loose)), "none loose", blind_to="bonds broken inside a fragment"))
    both = min(run.refused["insert", None], run.refused["delete", None])
    report.add(Verdict(
        "gcmc.reversible", Severity.PASS if both else Severity.INFO,
        "molecules came and left" if both else
        "molecules only came: the surface filled up as far as it went, which is not an "
        "average over arrangements" if run.refused["insert", None] else "nothing adsorbed",
        float(both), "both insertions and removals accepted",
        blind_to=("motion of the atoms: the molecules are rigid" if not settings.relax_steps
                  else "vibrations: each structure counts with the energy of its minimum")
        + "; how fast anything happens; everything at another temperature"))
    return report


def _others(layer: _Layer, site: int) -> np.ndarray:
    there = layer.there.copy()
    there[layer.slot(site)] = False
    return there


def run_off_lattice_gcmc(slab: Atoms, species: GCMCSpecies, settings: GCMCSettings, *,
                         sites: Sequence | None = None,
                         energy: Calculator | Callable | None = None) -> GCMCResult:
    """Cover ``slab`` with ``species`` at a given chemical potential; see the module
    docstring for the steps.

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
    layer = _Layer(slab, sites, species, settings)
    run = _Run(layer, _Energy(energy, settings), settings)
    for number in range(1, settings.n_steps + 1):
        run.step(number)
    index = np.flatnonzero(layer.there)
    new = {int(old): k for k, old in enumerate(index)}
    atoms = layer.structure(layer.x, layer.there)
    attach_roles(atoms, _roles(layer, slab, index))
    taken, free = layer.occupied(), layer.occupied(False)
    return GCMCResult(
        atoms=atoms, coverage_nm2=group_density_per_nm2(len(taken), slab),
        fractional_coverage=len(taken) / len(sites), occupied_sites=tuple(taken),
        free_sites=tuple(free),
        open_sites=tuple(_renumbered(sites[s], layer.anchors[s], layer.x, new) for s in free),
        history=run.history, acceptance_rates=run.rates(), verdicts=_verdicts(run, atoms))
