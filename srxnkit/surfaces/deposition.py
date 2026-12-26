"""Layer by layer: pulses of precursors and co-reactants, cycle after cycle.

A cycle is a sequence of pulses (:class:`PulseSpec`).  Each finds its sites on the
surface as it is by then, fills them by Monte Carlo at a chemical potential
(:func:`~srxnkit.surfaces.gcmc.run_off_lattice_gcmc`) or for a time
(:func:`~srxnkit.surfaces.kmc.run_off_lattice_kmc`), and leaves new ones: the hydroxyls
that take a precursor, then the ligands of that precursor that water replaces by
hydroxyls.  :func:`run_deposition_cycles` runs them, and after each cycle says how much
was deposited, of what, and how rough the surface is (:class:`CycleMetrics`).

A molecule that binds is put at its bond length and nothing else moves, unless the
Monte Carlo relaxes it or ``post_pulse_hook`` does what a purge does: a relaxation, a
short anneal.  Without that a film is a stack of fragments, and its thickness is not
one of a dense solid.

:func:`selectivity` compares the growth on two surfaces, such as one bare and one that an
inhibitor covers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..graphs.contacts import contact_radius
from ..graphs.roles import AtomRole, attach_roles, read_roles
from ..numerics import check_settings, minimum_image
from ..validation.verdicts import GuardReport, Severity, Verdict
from .dangling_bonds import find_dangling_bonds
from .functional_groups import find_ligands, group_density_per_nm2, middle_height_A
from .gcmc import GCMCSettings, run_off_lattice_gcmc
from .gcmc_moves import GCMCSpecies, as_species
from .kmc import KMCSettings, run_off_lattice_kmc
from .sites import as_site
from .slab_size import vacuum_gap

if TYPE_CHECKING:
    from ase import Atoms
    from ase.calculators.calculator import Calculator

__all__ = ["CycleMetrics", "DepositionResult", "DepositionSettings", "PulseSpec",
           "run_deposition_cycles", "selectivity"]

#: ``atoms.arrays`` of a grown surface: the cycle an atom came in, 0 for the first slab
CYCLE_KEY = "deposition_cycle"
#: that much higher, A, an atom hides what is within its van der Waals radius below it
ABOVE_A = 0.5


@dataclass(frozen=True, eq=False)
class PulseSpec:
    """One pulse, the same in every cycle.

    ``site_finder`` -- where its molecules can bind: ``"O-H"`` or ``"Al-C"`` for groups by
    the atom that stays and the one that leaves with all it holds
    (:func:`~srxnkit.surfaces.functional_groups.find_ligands`), ``"dangling"`` for dangling
    bonds, or a function of the structure that returns site records.  The first two look
    above the middle of the first slab.
    ``mode`` -- ``"gcmc"`` with ``gcmc_settings``, or ``"kmc"`` with ``kmc_settings`` and
    ``rate_fn`` (and ``removal_rate_fn``), as in
    :func:`~srxnkit.surfaces.kmc.run_off_lattice_kmc`.  ``role`` -- of what the pulse
    leaves, instead of that of its species.  ``post_pulse_hook(atoms, calculator)`` --
    returns the structure after the purge: the same atoms, moved, or others with roles
    of their own.
    """

    name: str
    species: GCMCSpecies | Sequence[GCMCSpecies]
    mode: Literal["gcmc", "kmc"] = "gcmc"
    site_finder: Callable[[Atoms], Sequence] | str = "O-H"
    gcmc_settings: GCMCSettings | None = None
    kmc_settings: KMCSettings | None = None
    role: AtomRole = AtomRole.PRECURSOR
    post_pulse_hook: Callable[[Atoms, Calculator | None], Atoms] | None = None
    rate_fn: Callable | None = None
    removal_rate_fn: Callable | None = None

    def __post_init__(self) -> None:
        role = AtomRole(self.role)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "species", tuple(
            replace(s, role=role) for s in as_species(self.species)))
        if self.mode not in ("gcmc", "kmc"):
            raise ValueError("mode is 'gcmc' or 'kmc'")
        if (self.gcmc_settings if self.mode == "gcmc" else self.kmc_settings) is None:
            raise ValueError(f"the pulse {self.name!r} needs {self.mode}_settings")
        if self.mode == "kmc" and self.rate_fn is None:
            raise ValueError(f"the pulse {self.name!r} needs a rate_fn")
        if not callable(self.site_finder) and self.site_finder != "dangling" \
                and self.site_finder.count("-") != 1:
            raise ValueError("site_finder is 'dangling', a pair of elements such as 'O-H', "
                             "or a function")


@dataclass(frozen=True)
class DepositionSettings:
    """How many cycles, and what is measured.

    ``min_vacuum_A`` -- the cell grows along z when less is left above the surface.
    ``impurity_elements`` -- those a finished film should not have; ``growth_elements`` --
    those it is of, the first the one others are compared to (default: every other
    element of the pulses, as they come).  ``substrate_element_filter`` -- the elements of
    the first slab that count as its solid for the height and roughness (default: all but
    the impurities).  ``seed`` -- goes into that of every pulse.
    """

    n_cycles: int
    min_vacuum_A: float = 12.0
    growth_elements: tuple[str, ...] = ()
    impurity_elements: tuple[str, ...] = ("C", "N", "H")
    substrate_element_filter: tuple[str, ...] = ()
    seed: int = 0

    def __post_init__(self) -> None:
        check_settings(positive=dict(n_cycles=self.n_cycles),
                       not_negative=dict(min_vacuum_A=self.min_vacuum_A, seed=self.seed))
        if isinstance(self.n_cycles, bool) or int(self.n_cycles) != self.n_cycles:
            raise ValueError("n_cycles must be a whole number")
        for name in ("growth_elements", "impurity_elements", "substrate_element_filter"):
            if isinstance(getattr(self, name), str):
                raise TypeError(f"{name} is a tuple of elements")
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if set(self.growth_elements) & set(self.impurity_elements):
            raise ValueError("an element is of the film or an impurity, not both")


@dataclass(frozen=True)
class CycleMetrics:
    """The surface after a cycle.

    ``pulse_counts`` -- molecules each pulse added, net.  ``gpc_A`` -- growth of this
    cycle: the rise of the mean height of the topmost atoms.  ``areal_loading_nm2`` --
    atoms of each growth element deposited so far, per nm^2.  ``stoichiometry`` -- those
    over the first growth element.  ``impurity_fraction`` -- of each impurity in all that
    was deposited.  ``roughness_rq_A`` -- the root mean square deviation of the heights of
    the topmost atoms.  ``site_counts`` -- after each pulse, the sites there are for the
    next one.  Impurities and inhibitors count for neither height nor loading.
    """

    cycle: int
    pulse_counts: dict[str, int]
    gpc_A: float
    areal_loading_nm2: dict[str, float]
    stoichiometry: dict[str, float]
    impurity_fraction: dict[str, float]
    roughness_rq_A: float
    site_counts: dict[str, int]


@dataclass
class DepositionResult:
    """A grown surface: ``atoms`` with roles, and ``atoms.arrays["deposition_cycle"]`` the
    cycle each came in; ``trajectory`` -- the first surface and one after every pulse;
    ``cycles`` -- a :class:`CycleMetrics` each; ``mean_gpc_A`` -- their mean growth."""

    atoms: Atoms
    trajectory: tuple[Atoms, ...]
    cycles: tuple[CycleMetrics, ...]
    mean_gpc_A: float
    verdicts: GuardReport = field(repr=False)


def _topmost(atoms, counts: np.ndarray, floor_A: float) -> np.ndarray:
    """The heights of those atoms of ``counts`` above ``floor_A`` that no other hides."""
    x, symbols = atoms.get_positions(), atoms.get_chemical_symbols()
    index = np.flatnonzero(counts & (x[:, 2] >= floor_A))
    index = index[np.argsort(-x[index, 2])]
    y, radii = x[index], np.array([contact_radius(symbols[i]) for i in index])
    flat = np.array(atoms.cell[:])
    flat[:, 2] = (0.0, 0.0, 1.0)
    pbc, out = (*atoms.pbc[:2], False), []
    for k in range(len(index)):
        higher = y[:k, 2] > y[k, 2] + ABOVE_A
        apart = minimum_image((y[:k] - y[k])[higher] * [1.0, 1.0, 0.0], flat, pbc)
        if not (np.linalg.norm(apart, axis=1) < radii[:k][higher]).any():
            out.append(y[k, 2])
    return np.array(out)


class _Growth:
    """The surface as it grows."""

    def __init__(self, slab, pulses: tuple, settings: DepositionSettings, calculator,
                 energy):
        self.pulses, self.settings = pulses, settings
        self.calculator, self.energy = calculator, energy
        self.atoms = slab.copy()
        self.atoms.calc = None
        self.atoms.set_array(CYCLE_KEY, np.full(len(slab), -1), int)    # new atoms get 0
        self.middle_A = middle_height_A(slab)
        self.elements = settings.growth_elements or tuple(dict.fromkeys(
            s for p in pulses for one in p.species for s in one.fragment.get_chemical_symbols()
            if s not in settings.impurity_elements))
        self.widened, self.empty, self.failed = 0.0, [], []
        self.widen()
        self.height = self.heights().mean()
        self.trajectory = [self.snapshot()]
        self.sites = self.find(0)

    def snapshot(self):
        out = self.atoms.copy()
        out.arrays[CYCLE_KEY] = np.maximum(out.arrays[CYCLE_KEY], 0)
        return out

    def widen(self) -> None:
        """More vacuum when there is less than asked for."""
        short = self.settings.min_vacuum_A - vacuum_gap(self.atoms)
        if short > 1e-9:
            cell = self.atoms.cell[:].copy()
            cell[2, 2] += short
            self.atoms.set_cell(cell, scale_atoms=False)
            self.widened += short

    def find(self, number: int) -> list:
        """The sites a pulse finds now."""
        finder = self.pulses[number % len(self.pulses)].site_finder
        if callable(finder):
            return list(finder(self.atoms))
        if finder == "dangling":
            found = find_dangling_bonds(self.atoms, operations=())
        else:
            found = find_ligands(self.atoms, finder, side="both")
        return [s for s in found
                if as_site(s, self.atoms).position[2] > self.middle_A]

    def _inhibitors(self) -> np.ndarray:
        roles, out = read_roles(self.atoms), np.zeros(len(self.atoms), bool)
        if roles is not None:
            out[sorted(roles.of(AtomRole.INHIBITOR))] = True
        return out

    def heights(self) -> np.ndarray:
        """Of the topmost atoms of the solid and the film."""
        symbols, settings = np.array(self.atoms.get_chemical_symbols()), self.settings
        first = self.atoms.arrays[CYCLE_KEY] <= 0
        wanted = ~np.isin(symbols, settings.impurity_elements) & ~self._inhibitors()
        if settings.substrate_element_filter:
            wanted &= ~first | np.isin(symbols, settings.substrate_element_filter)
        found = _topmost(self.atoms, wanted, self.middle_A)
        if not len(found):
            raise ValueError("no atom of the solid is at the surface: look at "
                             "impurity_elements and substrate_element_filter")
        return found

    def pulse(self, cycle: int, number: int) -> int:
        """One pulse on the sites found before it; the molecules it added."""
        spec, sites = self.pulses[number], self.sites
        added = 0
        if sites:
            given = spec.gcmc_settings if spec.mode == "gcmc" else spec.kmc_settings
            seed = int(np.random.SeedSequence(
                [self.settings.seed, given.seed, cycle, number]).generate_state(1)[0])
            given = replace(given, seed=seed)
            if spec.mode == "gcmc":
                run = run_off_lattice_gcmc(self.atoms, spec.species, given, sites=sites,
                                           energy=self.energy)
                added = sum(c.n_adsorbed for c in run.by_species.values())
            else:
                run = run_off_lattice_kmc(
                    self.atoms, spec.species, sites=sites, rate_fn=spec.rate_fn,
                    settings=given, removal_rate_fn=spec.removal_rate_fn)
                added = sum(run.counts.values())
            self.atoms = run.atoms
            self.failed += [f"{spec.name} in cycle {cycle}: {v.id}" for v in run.verdicts.verdicts
                            if v.severity is Severity.FAIL]
        else:
            self.empty.append(f"{spec.name} in cycle {cycle}")
        self._stamp(cycle)
        if spec.post_pulse_hook is not None:
            self._purge(spec, cycle)
        self.widen()
        self.trajectory.append(self.snapshot())
        self.sites = self.find(number + 1)
        return added

    def _stamp(self, cycle: int) -> None:
        came = self.atoms.arrays[CYCLE_KEY]
        came[came == 0] = cycle

    def _purge(self, spec: PulseSpec, cycle: int) -> None:
        """What the caller does between two pulses."""
        before = self.atoms
        after = spec.post_pulse_hook(before.copy(), self.calculator)
        if not hasattr(after, "get_positions"):
            raise TypeError(f"the post_pulse_hook of {spec.name!r} must return the structure")
        after = after.copy()
        after.calc = None
        if after.get_chemical_symbols() == before.get_chemical_symbols():
            after.arrays[CYCLE_KEY] = before.arrays[CYCLE_KEY].copy()
            attach_roles(after, read_roles(before))
        else:
            if CYCLE_KEY not in after.arrays:
                raise ValueError(f"the post_pulse_hook of {spec.name!r} changed the atoms and "
                                 f"dropped the array {CYCLE_KEY!r}")
            read_roles(after)                           # refuses those of other atoms
        self.atoms = after
        self._stamp(cycle)

    def metrics(self, cycle: int, counts: dict, sites: dict) -> CycleMetrics:
        """What there is after a cycle."""
        symbols = np.array(self.atoms.get_chemical_symbols())
        grown = symbols[(self.atoms.arrays[CYCLE_KEY] > 0) & ~self._inhibitors()]
        number = {e: int((grown == e).sum()) for e in self.elements}
        first = number[self.elements[0]] if self.elements else 0
        heights = self.heights()
        rise, self.height = heights.mean() - self.height, heights.mean()
        return CycleMetrics(
            cycle, counts, float(rise),
            {e: group_density_per_nm2(n, self.atoms) for e, n in number.items()},
            {e: n / first for e, n in number.items()} if first else {},
            {e: float((grown == e).mean()) if len(grown) else 0.0
             for e in self.settings.impurity_elements}, float(heights.std()), sites)


def _inhibitors_kept(first, last) -> int:
    """How many groups of inhibitor ``first`` had and ``last`` has no more."""
    before, after = read_roles(first), read_roles(last)
    if before is None:
        return 0
    old = before.groups_of(AtomRole.INHIBITOR)
    new = {} if after is None else after.groups_of(AtomRole.INHIBITOR)
    return sum(len(new.get(name, ())) != len(some) for name, some in old.items())


def _verdicts(growth: _Growth, settings: DepositionSettings) -> GuardReport:
    report = GuardReport("deposition")
    report.add(Verdict(
        "deposition.pulses", Severity.FAIL if growth.failed else Severity.PASS,
        "a pulse failed a check of its own" if growth.failed else "every pulse passed its checks",
        float(len(growth.failed)), "none failed", "; ".join(growth.failed[:4]),
        blind_to="whether the energies and rates of the pulses are right"))
    report.add(Verdict(
        "deposition.sites", Severity.WARN if growth.empty else Severity.PASS,
        "a pulse found no site" if growth.empty else "every pulse found sites",
        float(len(growth.empty)), "none without", "; ".join(growth.empty[:4]),
        blind_to="sites that the site_finder does not know"))
    lost = _inhibitors_kept(growth.trajectory[0], growth.atoms)
    report.add(Verdict(
        "deposition.inhibitors_kept", Severity.WARN if lost else Severity.PASS,
        "inhibitors changed or left" if lost else "every inhibitor of the first slab is there",
        float(lost), "none lost", blind_to="reactions that no pulse was given"))
    report.add(Verdict(
        "deposition.vacuum", Severity.INFO if growth.widened else Severity.PASS,
        "the cell was made higher as the film grew" if growth.widened
        else "the vacuum was wide enough", growth.widened,
        f"at least {settings.min_vacuum_A} A", blind_to="what a calculator needs beyond it"))
    return report


def run_deposition_cycles(slab: Atoms, pulses: Sequence[PulseSpec], *,
                          settings: DepositionSettings,
                          calculator: Calculator | None = None,
                          energy_fn: Callable | None = None) -> DepositionResult:
    """Grow on ``slab`` by ``pulses``, in their order, ``settings.n_cycles`` times.

    ``calculator`` -- an ASE calculator for the Monte Carlo pulses and every
    ``post_pulse_hook``; ``energy_fn`` -- a function of the structure for the Monte
    Carlo instead (see :func:`~srxnkit.surfaces.gcmc.run_off_lattice_gcmc`).  Without
    either the reaction energies of the species alone decide.  Pulses with rates use none.

    Inhibitors already on ``slab``, by its roles, stay and are in the way.  The c vector of
    the cell must be the one out of the surface.  The same ``settings`` give the same run.
    """
    pulses = tuple(pulses)
    if not pulses or not all(isinstance(p, PulseSpec) for p in pulses):
        raise TypeError("pulses is a list of PulseSpec")
    if len({p.name for p in pulses}) < len(pulses):
        raise ValueError("two pulses have one name")
    growth = _Growth(slab, pulses, settings, calculator,
                     calculator if energy_fn is None else energy_fn)
    cycles = []
    for cycle in range(1, settings.n_cycles + 1):
        counts, sites = {}, {}
        for number, spec in enumerate(pulses):
            counts[spec.name] = growth.pulse(cycle, number)
            sites[spec.name] = len(growth.sites)
        cycles.append(growth.metrics(cycle, counts, sites))
    return DepositionResult(
        growth.trajectory[-1], tuple(growth.trajectory), tuple(cycles),
        float(np.mean([c.gpc_A for c in cycles])), _verdicts(growth, settings))


def selectivity(growth_result: DepositionResult, nongrowth_result: DepositionResult, *,
                element: str | None = None) -> list[dict]:
    """How much more grew on one surface than on the other, cycle by cycle.

    With ``G`` and ``NG`` the atoms of ``element`` (default: the first growth element)
    deposited so far per nm^2 on each, a row has ``cycle``, ``growth_nm2``,
    ``nongrowth_nm2``, ``selectivity``, ``(G - NG) / (G + NG)`` and 0 when nothing grew on
    either, and ``delay_cycles``: how many cycles earlier the growth surface had as much
    as the other has now, between cycles in proportion.
    """
    pairs = list(zip(growth_result.cycles, nongrowth_result.cycles))
    if element is None:
        element = next(iter(pairs[0][0].areal_loading_nm2), None)
    if any(element not in c.areal_loading_nm2 for pair in pairs for c in pair):
        raise ValueError(f"{element!r} is no growth element of both runs")
    there = np.maximum.accumulate([0.0] + [g.areal_loading_nm2[element] for g, _ in pairs])
    rows = []
    for k, (g, ng) in enumerate(pairs, start=1):
        a, b = g.areal_loading_nm2[element], ng.areal_loading_nm2[element]
        reached = int(np.searchsorted(there, b, side="left"))
        if reached == 0:
            when = 0.0
        elif reached >= len(there):
            when = float(k)
        else:
            low, high = there[reached - 1], there[reached]
            when = reached - 1 + (b - low) / (high - low)
        rows.append(dict(cycle=g.cycle, element=element, growth_nm2=a, nongrowth_nm2=b,
                         selectivity=(a - b) / (a + b) if a + b > 0 else 0.0,
                         delay_cycles=max(0.0, k - when)))
    return rows
