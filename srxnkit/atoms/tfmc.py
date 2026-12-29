"""Rearrangements of a structure that nobody thought of, found by walking over its surface.

    force_bias_displacements   one random displacement, drawn towards the forces
    force_bias_walk            a walk of them (tfMC): one evaluation a step
    collect_rearrangements     the minima under any walk, and each change of bonds between
                               two of them as the two ends of a step to be computed

A step moves every coordinate at once, by at most ``d_i``, and none is refused: hydrogen
goes as far as heavy atoms are slow, which is what crosses low barriers in few evaluations.
The walk is a **search**.  Its steps are no time, its mean energies are those of no
ensemble unless ``d`` is small, and that a step was found says nothing of its rate.  What
it finds is a pair of minima; :func:`~srxnkit.atoms.minimum_energy_path` says whether one
elementary step joins them, and its barrier.

Two distributions of ``xi = displacement / d_i`` in [-1, 1], with
``gamma = force_weight F d_i / kT``:

* ``"exponential"``: ``p ~ exp(gamma xi)``, uniform without a force;
* ``"tent"``: ``p = (exp(2 gamma xi) - exp(-2 gamma)) / (1 - exp(-2 gamma))`` for
  ``xi < 0`` and ``(1 - exp(2 gamma (xi - 1))) / (1 - exp(-2 gamma))`` for ``xi > 0``,
  ``1 - |xi|`` without a force.  With ``force_weight`` 1/2 and ``mass_exponent`` 1/4 this is
  what ``fix tfmc`` of LAMMPS draws.

M. J. Mees et al., Phys. Rev. B 85, 134301 (2012), doi:10.1103/PhysRevB.85.134301;
K. M. Bal, E. C. Neyts, J. Chem. Phys. 141, 204104 (2014), doi:10.1063/1.4902136.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..graphs.bonds import bond_graph_mapping, molecule_bonds
from ..numerics import check_settings
from ..numerics.units import kT
from ..saddles import FollowingSettings
from ..validation.verdicts import GuardReport, Severity, Verdict
from .objective import resolve_active
from .relaxation import relax_to_minimum

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["DISTRIBUTIONS", "ForceBiasSettings", "collect_rearrangements", "evaluated",
           "force_bias_displacements", "force_bias_walk"]

DISTRIBUTIONS = ("exponential", "tent")


@dataclass(frozen=True)
class ForceBiasSettings:
    """``max_displacement_A`` -- of the lightest atom that moves; atom ``i`` moves at most
    ``(m_min / m_i) ** mass_exponent`` of it.  5 to 10 % of the shortest bond is usual.
    ``distribution`` -- one of :data:`DISTRIBUTIONS`."""

    temperature_K: float = 600.0
    max_displacement_A: float = 0.1
    force_weight: float = 0.5
    mass_exponent: float = 0.5
    distribution: str = "exponential"

    def __post_init__(self) -> None:
        check_settings(positive=dict(temperature_K=self.temperature_K,
                                     max_displacement_A=self.max_displacement_A),
                       not_negative=dict(force_weight=self.force_weight,
                                         mass_exponent=self.mass_exponent))
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(f"distribution is one of {DISTRIBUTIONS}")


def _exponential(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``p ~ exp(g xi)`` on [-1, 1] for ``g >= 0``, by its inverse."""
    u = rng.random(g.shape)
    flat = g < 1e-6
    safe = np.where(flat, 1.0, g)
    steep = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * safe)) / safe
    return np.where(flat, 2.0 * u - 1.0, steep)


def _tent(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The two-branched distribution for ``g >= 0``, by rejection: half of the draws and
    more are kept."""
    out, left = np.zeros(g.size), np.arange(g.size)
    flat_g = g.ravel()
    while left.size:
        xi, a = rng.uniform(-1.0, 1.0, left.size), flat_g[left]
        flat = a < 1e-6
        s = np.where(flat, 1.0, a)
        kept = np.where(xi < 0, np.exp(2 * s * xi) - np.exp(-2 * s),
                        1.0 - np.exp(2 * s * (xi - 1.0))) / -np.expm1(-2 * s)
        take = rng.random(left.size) < np.where(flat, 1.0 - abs(xi), kept)
        out[left[take]] = xi[take]
        left = left[~take]
    return out.reshape(g.shape)


def force_bias_displacements(forces_eV_A: np.ndarray, masses_amu: np.ndarray,
                             settings: ForceBiasSettings,
                             rng: np.random.Generator) -> np.ndarray:
    """One displacement of each coordinate, A, ``(n, 3)`` as the forces; the lightest of
    ``masses_amu`` goes farthest."""
    forces = np.asarray(forces_eV_A, float)
    masses = np.asarray(masses_amu, float)
    if forces.shape != (len(masses), 3) or not np.isfinite(forces).all():
        raise ValueError("forces are three finite numbers for each mass")
    if not (masses > 0).all():
        raise ValueError("a mass is not positive")
    reach = settings.max_displacement_A * (masses.min() / masses) ** settings.mass_exponent
    gamma = settings.force_weight * forces * reach[:, None] / kT(settings.temperature_K)
    draw = _exponential if settings.distribution == "exponential" else _tent
    # against the force is the mirror image of along it
    return np.where(gamma < 0, -1.0, 1.0) * draw(abs(gamma), rng) * reach[:, None]


def force_bias_walk(atoms: Atoms, calculator: Any, n_steps: int,
                    settings: ForceBiasSettings | None = None, *,
                    active: Iterable[int] | None = None, seed: int = 0) -> Iterator[Atoms]:
    """``n_steps`` structures of a walk from ``atoms``, each computed once, with its energy
    and forces.  Atoms held by ``FixAtoms``, or not in ``active``, stay where they are."""
    settings = settings or ForceBiasSettings()
    index = resolve_active(atoms, active)
    rng = np.random.default_rng(seed)
    x, masses = atoms.get_positions(), atoms.get_masses()[index]
    for _ in range(n_steps):
        frame = evaluated(atoms, x, calculator)
        yield frame
        forces = frame.calc.results["forces"][index]
        x = x.copy()
        x[index] += force_bias_displacements(forces, masses, settings, rng)


def evaluated(atoms: Atoms, positions: np.ndarray, calculator: Any) -> Atoms:
    """A copy of ``atoms`` at ``positions`` that keeps its energy and forces."""
    from ase.calculators.singlepoint import SinglePointCalculator
    frame = atoms.copy()
    frame.set_positions(positions, apply_constraint=False)
    frame.calc = calculator
    results = dict(energy=float(frame.get_potential_energy()),
                   forces=np.array(frame.get_forces(apply_constraint=False)))
    frame.calc = SinglePointCalculator(frame, **results)
    return frame


def collect_rearrangements(walk: Iterable[Atoms], calculator: Any, *, check_every: int = 50,
                           settings: FollowingSettings | None = None) -> dict:
    """What a walk went through: ``walk`` gives structures with energies, of
    :func:`force_bias_walk` or of molecular dynamics alike.

    Its first structure, every ``check_every``-th and the last are relaxed.  Where the bonds
    of a minimum are not those of the one before, the two are a **candidate**: ``initial``
    and ``final``, both relaxed, the bonds ``broken`` and ``formed``, ``energy_change_eV``,
    ``same_graph`` when only like atoms changed places, ``repeat_of`` the number of an
    earlier candidate with the same bonds before and after.  A change that came and went
    between two checks is not seen, nor in a small cell a hop to a site whose neighbors are
    images of the same atoms.

    Returns ``candidates``, ``minima`` (step, energy, converged), the energies along the
    walk, the displacement of an atom in a step averaged over the atoms that moved, the
    evaluations of the walk and of the relaxations, and ``guards``.
    """
    if check_every < 1:
        raise ValueError("check_every is at least 1")
    settings = settings or FollowingSettings(fmax=0.02, curvature_method="lanczos")
    report = GuardReport("rearrangements")
    energies: list = []
    moved: list = []
    minima: list = []
    candidates: list = []
    calls, last, before = 0, None, None

    def check(step: int, frame: Atoms) -> None:
        nonlocal calls, last
        run = relax_to_minimum(frame, calculator, settings=settings, verify=False)
        calls += int(run["force_calls"])
        now = dict(step=step, atoms=run["atoms"], energy_eV=float(run["energy_eV"]),
                   converged=bool(run["converged"]), bonds=molecule_bonds(run["atoms"]))
        minima.append({k: now[k] for k in ("step", "energy_eV", "converged")})
        # an unconverged structure is no minimum: the next check is compared with the last
        if last is not None and now["converged"] and now["bonds"] != last["bonds"]:
            candidates.append(_candidate(last, now, candidates))
        if last is None or now["converged"]:
            last = now

    step, frame = -1, None
    for step, frame in enumerate(walk):
        energies.append(float(frame.get_potential_energy()))
        x = frame.get_positions()
        if before is not None:
            away = np.linalg.norm(x - before, axis=1)
            moved.append(float(away[away > 0].mean()) if (away > 0).any() else 0.0)
        before = x
        if step % check_every == 0:
            check(step, frame)
    if frame is None:
        raise ValueError("the walk has no structure")
    if step % check_every:
        check(step, frame)
    missed = sum(not m["converged"] for m in minima)
    report.add(Verdict("rearrangements.relaxed", Severity.WARN if missed else Severity.PASS,
                       "every structure that was checked reached a minimum", float(missed),
                       "0 that did not", blind_to="changes undone between two checks"))
    return dict(candidates=candidates, minima=minima, energies_eV=energies,
                mean_step_A=float(np.mean(moved)) if moved else 0.0,
                walk_calls=len(energies), relaxation_calls=calls, guards=report.to_dict())


def _candidate(last: dict, now: dict, earlier: list) -> dict:
    """The change of bonds between two minima."""
    symbols = now["atoms"].get_chemical_symbols()
    ends = (sorted(last["bonds"]), sorted(now["bonds"]))
    return dict(
        step=now["step"], initial=last["atoms"], final=now["atoms"],
        broken=sorted(last["bonds"] - now["bonds"]), formed=sorted(now["bonds"] - last["bonds"]),
        energy_change_eV=now["energy_eV"] - last["energy_eV"],
        same_graph=bond_graph_mapping(symbols, last["bonds"], symbols, now["bonds"]) is not None,
        repeat_of=next((k for k, c in enumerate(earlier) if c["bonds"] == ends), None),
        converged=last["converged"] and now["converged"], bonds=ends)
