"""How many evaluations a saddle takes: bands and saddle searches on the true surface
against the same on a Gaussian process.

    python benchmarks/bench_surrogate_ts.py [--group GROUP ...] [--seeds N] [--jobs N]
                                            [--json FILE] [--tables FILE ...]

Groups: ``development`` (Muller-Brown, on which the settings were chosen), ``analytic``
(LEPS and Wolfe-Quapp), ``priors`` (how good the cheap surface has to be), ``ablation``,
``emt`` (metal adatoms, ASE EMT), ``robust`` (starts through colliding atoms) and
``cost`` (seconds of each step of the regression by its size; run it alone).

Every method gets the same first images, the same force to reach and the same check
afterwards: a central-difference Hessian and the two descents, their calls counted apart.
Reference saddles are roots of the analytic gradient sorted by their Hessian; for the
adatoms the minimized symmetric structure.  A run succeeds when it says so itself, its
point has one negative curvature, and it is the saddle the start leads to.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import model_surfaces as surfaces
from muller_brown import INTERMEDIATE, MINIMUM_A, SADDLE, muller_brown

from srxnkit.numerics import neighbors_within
from srxnkit.paths import NEBSettings, nudged_elastic_band, spline_maximum
from srxnkit.paths.neb import interpolate
from srxnkit.saddles import dimer_search, eigenvector_following
from srxnkit.saddles.curvature import finite_difference_hessian
from srxnkit.saddles.dimer import DimerSettings
from srxnkit.saddles.following import descend_from_saddle
from srxnkit.saddles.objective import (
    CountedObjective,
    RigidProjector,
    max_atom_norm,
)
from srxnkit.surrogate import (
    InverseDistances,
    RegressionSettings,
    SurrogateSearchSettings,
    SurrogateSurface,
    surrogate_saddle_search,
)
from srxnkit.surrogate.coordinates import smooth_cutoff

FMAX = 0.01                     # eV/A, every method
MOST = 80                       # evaluations of a search on a surrogate
MINIMUM_B = np.array([0.62350, 0.02804, 0.0])

# ---- the surfaces


def shifted(surface, strength, x):
    """``surface`` displaced by 0.1 A and with a ripple of 0.2 eV, times ``strength``."""
    x = np.asarray(x, float)
    k = np.array([2.0, 1.5, 0.0])
    e, f = surface(x + 0.1 * strength * np.array([1.0, -0.5, 0.0]))
    return (e + 0.2 * strength * np.sin(k @ x),
            f - 0.2 * strength * np.cos(k @ x) * k)


def turned_over(surface, x):
    """Hills for valleys, half as high: a prior that misleads."""
    e, f = surface(x)
    return -0.5 * e, -0.5 * f


def wolfe_quapp_saddle(near):
    found = surfaces.stationary_points(surfaces.wolfe_quapp, [np.array([*near, 0.0])])
    assert found[0][2] == 1
    return found[0][0]


def in_space(line, bend=0.0):
    """Three atoms with the distances of ``line``, B off the axis by ``bend``."""
    return np.array([-line[0], 0, 0, 0, bend, 0, line[1], 0, 0], float)


def bumped(images, seed, size=0.2):
    """Seed 0: the images as they are; else a smooth random bow, ``size`` A."""
    if not seed:
        return images
    bow = np.random.default_rng(seed).normal(size=images[0].size) * size
    n = len(images) - 1
    return [x + np.sin(np.pi * k / n) * bow for k, x in enumerate(images)]


def analytic_case(name, seed):
    """``(surface, images, saddles, rigid, coordinates, prior family)``; ``saddles``
    are the ones a run may reach: the highest on the valley the start lies in."""
    plane = dict(rigid="none", coordinates=None)
    if name.startswith("MB"):
        end = INTERMEDIATE if name == "MB one step" else MINIMUM_B
        return dict(surface=muller_brown, images=bumped(interpolate(MINIMUM_A, end, 7), seed),
                    saddles=[SADDLE], prior=partial(shifted, muller_brown), **plane)
    if name.startswith("WQ"):
        a, b, c = (np.array([*p, 0.0]) for p in (
            (-1.17406, 1.47709), (1.12410, -1.48527), (-0.82191, -1.36673)))
        left, right = wolfe_quapp_saddle((-1.0, -0.1)), wolfe_quapp_saddle((0.94, 0.13))
        images = interpolate(a, c if name == "WQ one step" else b, 7)
        if name == "WQ bowed right":
            images = [x + np.sin(np.pi * k / 8) * np.array([0.9, 0.3, 0.0])
                      for k, x in enumerate(images)]
        # a straight line from a to b runs over the top between both valleys
        target = {"WQ one step": [left], "WQ two steps": [left, right],
                  "WQ bowed right": [right]}[name]
        return dict(surface=surfaces.wolfe_quapp, images=bumped(images, seed),
                    saddles=target, prior=partial(shifted, surfaces.wolfe_quapp), **plane)
    # no minimum in either valley, which falls to infinity: ends where it is flat, under
    # FMAX, or the images of a band would slide past them
    ends = np.array([0.742, 3.7, 0.0]), np.array([3.7, 0.742, 0.0])
    top = next(x for x, _, n in surfaces.stationary_points(
        surfaces.leps_line, [np.array([1.15, 0.86, 0.0])]) if n == 1)
    if name == "LEPS line":
        return dict(surface=surfaces.leps_line, images=bumped(interpolate(*ends, 7), seed, 0.1),
                    saddles=[top], prior=changed_leps_line, **plane)
    images = bumped(interpolate(in_space(ends[0]), in_space(ends[1]), 7), seed, 0.1)
    return dict(surface=surfaces.leps_space, images=images, saddles=[in_space(top)],
                prior=changed_leps_space, rigid="all",
                coordinates=InverseDistances(np.array(images).reshape(-1, 3, 3)))


def changed_leps_line(strength, x):
    return surfaces.leps_line(x, strength)


def changed_leps_space(strength, x):
    return surfaces.leps_space(x, strength)


# ---- metal adatoms

#: depth (eV) and exponent (1/A) of a Morse pair as a cheap prior, guessed, not fitted;
#: its length is the nearest-neighbor distance of the crystal
PAIR = {"Cu": (0.35, 1.4), "Pt": (0.70, 1.6)}


class MorsePairs:
    """A Morse potential between pairs listed once, those near in any of ``frames``;
    faded out from 1.6 to 1.9 of its length, so a pair not listed is one without energy."""

    def __init__(self, objective, frames, depth, exponent, length):
        atoms, self.active = objective.atoms, objective.active
        self.depth, self.exponent, self.length = depth, exponent, length
        self.held = np.array(frames[0], float)
        pairs = {(i, j, *np.round(s, 6)) for x in frames for i, j, s in zip(*neighbors_within(
            x, 1.9 * length + 1.5, cell=atoms.cell.array, pbc=atoms.pbc, of=self.active))}
        # the same pair from its other end
        pairs = {min(p, (p[1], p[0], *(-s for s in p[2:]))) for p in pairs}
        table = np.array(sorted(pairs))
        self.i, self.j, self.shift = table[:, 0].astype(int), table[:, 1].astype(int), table[:, 2:]

    def __call__(self, x):
        full = self.held.copy()
        full[self.active] = np.reshape(x, (-1, 3))
        v = full[self.j] - full[self.i] + self.shift
        r = np.sqrt((v * v).sum(axis=1))
        grown = np.exp(self.exponent * (self.length - r))
        fade, slope, _ = smooth_cutoff(r, 1.6 * self.length, 1.9 * self.length)
        pair = self.depth * grown * (grown - 2.0)
        along = -2.0 * self.depth * self.exponent * grown * (grown - 1.0) * fade + pair * slope
        pull = (along / r)[:, None] * v
        forces = np.zeros_like(full)
        np.add.at(forces, self.i, pull)
        np.add.at(forces, self.j, -pull)
        return float(pair @ fade), forces[self.active].ravel()


@cache
def adatom_structures(metal, process):
    """The two ends and the symmetric structure between them, each minimized with EMT:
    an adatom on a 3 x 3 (100) surface of three layers, the top one free."""
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS
    slab = fcc100(metal, (3, 3, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    half = slab.cell[0, 0] / 6
    site = [a.index for a in slab if a.tag == 1][4]
    x, y, _ = slab.positions[site]

    def adatom(dx, dy, height=1.8):
        out = slab.copy()
        add_adsorbate(out, metal, height, position=(x + dx, y + dy))
        return out

    initial = adatom(half, half)
    if process == "hop":
        others = [adatom(-half, half), adatom(0, half, 2.0)]
    else:
        final = adatom(-half, -half)
        final.positions[[site, -1]] = final.positions[[-1, site]]
        middle = adatom(0.8 * half, 0.8 * half, 1.2)
        middle.positions[site] = [x - 0.8 * half, y - 0.8 * half, middle.positions[-1, 2]]
        others = [final, middle]
    made = [initial, *others]
    for atoms in made:
        atoms.calc = EMT()
        BFGS(atoms, logfile=None).run(fmax=1e-3, steps=300)
    return made, 2 * half


def adatom_case(name, seed):
    """An adatom on a (100) surface: ``"Cu hop"``, ``"Pt exchange"`` and so on."""
    from ase.calculators.emt import EMT

    from srxnkit.atoms.objective import AtomsObjective
    metal, process = name.split()
    made, length = adatom_structures(metal, process)
    objective = AtomsObjective(made[0], EMT())
    ends = [objective.x_of(a) for a in made[:2]]
    depth, exponent = PAIR[metal]
    images = interpolate(*ends, 5)
    if process == "exchange":
        # the straight line sends one atom through the other: both go round
        way = objective.x_of(made[2])
        images = [ends[0] + (way - ends[0]) * k / 3 for k in range(3)] + [way] + [
            way + (ends[1] - way) * k / 3 for k in range(1, 4)]
        images = bumped(images, seed or 99, 0.05)
    else:
        images = bumped(images, seed, 0.05)
    pair = MorsePairs(objective, [objective.positions(x) for x in images], depth, exponent,
                      length)
    return dict(surface=objective, images=images, saddles=[objective.x_of(made[2])],
                prior=lambda strength, x: pair(x), rigid="none", coordinates=None,
                inverse=InverseDistances(
                    np.array([objective.positions(p) for p in images]), objective.active,
                    cell=objective.atoms.cell.array, pbc=objective.atoms.pbc, cutoff_A=5.0))


def colliding_case(name, seed):
    """Starts whose middle images are where atoms overlap."""
    if name == "LEPS collision":
        case = analytic_case("LEPS line", 0)
        for k, r in ((3, 0.25), (4, 0.12), (5, 0.3)):
            case["images"][k] = np.array([r, r, 0.0])
        return case
    if name == "MB wall":
        case = analytic_case("MB one step", 0)
        for k, x in enumerate(case["images"]):
            x += np.sin(np.pi * k / 8) * np.array([1.6, 2.4, 0.0])
        return case
    case = adatom_case("Cu hop", 0)
    for k, x in enumerate(case["images"][1:-1], 1):
        x[-1] -= 2.0 * np.sin(np.pi * k / 6)          # the adatom into the layer
    return case


def built(name, seed):
    if name in ("LEPS collision", "MB wall", "Cu into layer"):
        return colliding_case(name, seed)
    return (analytic_case if name.split()[0] in ("MB", "WQ", "LEPS") else adatom_case)(
        name, seed)


# ---- the methods


class Traced:
    """The surface, counting, with the seconds spent in it and every result kept."""

    def __init__(self, surface):
        self.surface, self.seconds, self.trace = surface, 0.0, []

    def __call__(self, x):
        begun = time.perf_counter()
        e, f = self.surface(x)
        self.seconds += time.perf_counter() - begun
        self.trace.append((e, max_atom_norm(f)))
        return e, f


def climbing_only(trace, n_images):
    """Calls until the highest image alone had ``FMAX``: what the band would have cost
    if, like the surrogate's, only its top had to converge."""
    steps = [trace[2:][k:k + n_images] for k in range(0, len(trace) - 2, n_images)]
    for k, step in enumerate(steps):
        if len(step) == n_images and max(step)[1] <= FMAX:
            return 2 + (k + 1) * n_images
    return None


def on_the_surface(method, obj, case):
    """The band to the end, or loosely and then a search from its top."""
    images, n = case["images"], len(case["images"]) - 2
    whole = method == "CI-NEB"
    band = nudged_elastic_band(obj, images[0], images[-1], NEBSettings(
        n_images=n, fmax=FMAX if whole else 0.3, climb=whole, max_steps=2000),
        images=images)
    if whole:
        k = band.climbing_index or band.peak_index
        return dict(x=band.images[k], mode=band.tangents[k], converged=band.converged,
                    band_fmax=band.history[-1]["fmax"])
    top = spline_maximum(band, 1 + int(np.argmax(band.energies_eV[1:-1])))
    if method == "band+dimer":
        found = dimer_search(obj, top["x"], top["tangent"], DimerSettings(fmax=FMAX))
    else:
        found = eigenvector_following(obj, top["x"], mode_hint=top["tangent"], fmax=FMAX)
    return dict(x=found.x, mode=found.mode, converged=found.converged)


#: name: (second stage, strength of the prior or None, further settings)
SURROGATE = {
    "GP-NEB": ("none", None, {}),
    "Delta-GP-NEB": ("none", 1.0, {}),
    "GP two-stage": ("rfo", None, {}),
    "Delta-GP two-stage": ("rfo", 1.0, {}),
}
VARIANTS = {
    **SURROGATE,
    "GP two-stage dimer": ("dimer", None, {}),
    "GP two-stage matern52": ("rfo", None, dict(kernel="matern52")),
    "GP two-stage zero mean": ("rfo", None, dict(constant_mean=False)),
    "GP two-stage zero mean, energies + 100 eV": (
        "rfo", None, dict(constant_mean=False, offset=100.0)),
    "GP two-stage, energies + 100 eV": ("rfo", None, dict(offset=100.0)),
    "GP two-stage Cartesian": ("rfo", None, dict(coordinates="cartesian")),
    "GP two-stage inverse": ("rfo", None, dict(coordinates="inverse")),
    "Delta-GP two-stage inverse": ("rfo", 1.0, dict(coordinates="inverse")),
    "Delta 0.5": ("rfo", 0.5, {}), "Delta 1": ("rfo", 1.0, {}),
    "Delta 2": ("rfo", 2.0, {}), "Delta 4": ("rfo", 4.0, {}),
    "Delta turned over": ("rfo", "over", {}),
}


def on_the_surrogate(method, obj, case):
    refine, strength, more = VARIANTS[method]
    more = dict(more)
    offset, kind = more.pop("offset", 0.0), more.pop("coordinates", None)
    coordinates = {"cartesian": None, "inverse": case.get("inverse", case["coordinates"]),
                   None: case["coordinates"]}[kind]
    prior = None
    if strength == "over":
        prior = partial(turned_over, case["surface"])
    elif strength is not None:
        prior = partial(case["prior"], strength)

    def moved(x):
        e, f = obj(x)
        return e + offset, f

    oracle = CountedObjective(moved, obj.projector)
    images = case["images"]
    found = surrogate_saddle_search(
        oracle, images[0], images[-1],
        SurrogateSearchSettings(fmax=FMAX, refine=refine, max_evaluations=MOST),
        band=NEBSettings(n_images=len(images) - 2), images=images, prior=prior,
        coordinates=coordinates, regression=RegressionSettings(**more))
    seconds = {k: float(np.sum([r[k] for r in found.rounds])) for k in ("fit_s", "search_s")}
    return dict(x=found.saddle.x, mode=found.saddle.mode, converged=found.converged,
                search_calls=found.search_calls, check_calls=found.verification_calls,
                prior_calls=found.prior_calls, rounds=len(found.rounds),
                reason=found.saddle.reason, capped=found.capped, **seconds)


def error_from(x, saddles, rigid):
    """The largest move of an atom from the nearest saddle; with free rigid motion the
    largest difference of an interatomic distance."""
    if rigid == "all":
        def distances(y):
            p = np.reshape(y, (-1, 3))
            return np.linalg.norm(p[:, None] - p[None], axis=2)
        return min(float(np.abs(distances(x) - distances(s)).max()) for s in saddles)
    return min(max_atom_norm(x - s) for s in saddles)


def run(task, build=built, search=None):
    """One method on one case: a flat record.  ``build`` makes the case of a name and a
    start, ``search`` calls the method by its name."""
    name, seed, method = task
    case = build(name, seed)
    traced = Traced(case["surface"])
    obj = CountedObjective(traced, RigidProjector(case["rigid"]))
    begun = time.perf_counter()
    search = search or (on_the_surrogate if method in VARIANTS else on_the_surface)
    with np.errstate(all="ignore"):
        try:
            got = search(method, obj, case)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            return dict(case=name, seed=seed, method=method, success=False,
                        failure=f"{type(error).__name__}: {error}", calls=obj.calls)
    seconds = time.perf_counter() - begun
    calls = got.pop("search_calls", None)
    calls = obj.calls if calls is None else calls
    trace, oracle_s = list(traced.trace), traced.seconds
    # the same check for every method, and the reference values, not counted in `calls`
    x, plain = got.pop("x"), CountedObjective(case["surface"], RigidProjector(case["rigid"]))
    h, _ = finite_difference_hessian(plain, x)
    q = plain.projector.complement(x)
    values, vectors = np.linalg.eigh(q.T @ h @ q)
    order, check = int((values < -1e-3).sum()), 2 * q.shape[1]
    before = plain.calls
    ends = None
    if order == 1:
        sides = descend_from_saddle(plain, x, q @ vectors[:, 0], fmax=0.02, max_steps=600)
        ends = [float(s.energy_eV) for s in sides.values()]
    descent = plain.calls - before
    energy, forces = plain(x)
    top = min(case["saddles"], key=lambda s: max_atom_norm(np.asarray(s) - x))
    error = error_from(x, case["saddles"], case["rigid"])
    got.pop("mode")
    return dict(case=name, seed=seed, method=method, calls=calls,
                check_calls=got.pop("check_calls", check), descent_calls=descent,
                climbing_only=climbing_only(trace, len(case["images"]) - 2)
                if method == "CI-NEB" else None,
                success=bool(got["converged"] and order == 1 and error < 0.05),
                order=order, error_A=error, distance_A=error if case["rigid"] == "all"
                else float(np.linalg.norm(x - top)),
                energy_error_eV=abs(energy - plain(top)[0]),
                fmax=max_atom_norm(forces), ends_eV=ends, seconds=seconds,
                oracle_s=oracle_s, coordinates=int(x.size), **got)


# ---- groups and tables

BASELINES = ["CI-NEB", "band+dimer", "band+eigenvector"]
GROUPS = {
    "development": (["MB one step", "MB two steps"], [*BASELINES, *SURROGATE]),
    "analytic": (["LEPS line", "LEPS space", "WQ one step", "WQ two steps",
                  "WQ bowed right"], [*BASELINES, *SURROGATE]),
    "priors": (["LEPS line", "WQ one step", "WQ bowed right"],
               ["GP two-stage", "Delta 0.5", "Delta 1", "Delta 2", "Delta 4",
                "Delta turned over"]),
    "ablation": (["LEPS space", "WQ one step", "WQ bowed right"],
                 ["GP two-stage", "GP two-stage dimer", "GP two-stage matern52",
                  "GP two-stage zero mean", "GP two-stage, energies + 100 eV",
                  "GP two-stage zero mean, energies + 100 eV",
                  "GP two-stage Cartesian"]),
    "emt": (["Cu hop", "Pt hop", "Cu exchange", "Pt exchange"],
            [*BASELINES, *SURROGATE, "GP two-stage inverse", "Delta-GP two-stage inverse"]),
    "robust": (["LEPS collision", "MB wall", "Cu into layer"],
               ["CI-NEB", "GP two-stage", "Delta-GP two-stage"]),
}


def table(rows):
    """One line for each case and method, medians over the seeds that succeeded; in
    brackets the ratio when the order check is counted for both methods."""
    columns = ("Case", "Method", "Success", "Calls, median (range)", "+ order check",
               "CI-NEB / this", "band+eigenvector / this", "Error, A", "Error, eV",
               "Overhead per round, ms")
    lines = [f"| {' | '.join(columns)} |", "|---" * len(columns) + "|"]
    keys = list(dict.fromkeys((r["case"], r["method"]) for r in rows))
    for case, method in keys:
        some = [r for r in rows if (r["case"], r["method"]) == (case, method)]
        good = [r for r in some if r["success"]]
        head = f"| {case} | {method} | {len(good)}/{len(some)} |"
        if not good:
            lines.append(head + " - |" * (len(columns) - 3))
            continue
        calls = [r["calls"] for r in good]
        against = []
        for name in ("CI-NEB", "band+eigenvector"):
            pairs = [(b, r) for r in good for b in rows if b["method"] == name
                     and b["success"] and (b["case"], b["seed"]) == (case, r["seed"])]
            bare = [b["calls"] / r["calls"] for b, r in pairs]
            whole = [(b["calls"] + b["check_calls"]) / (r["calls"] + r["check_calls"])
                     for b, r in pairs]
            against.append(f"{np.median(bare):.1f} ({np.median(whole):.1f})" if pairs else "-")
        each = [1e3 * (r["fit_s"] + r["search_s"]) / r["rounds"] for r in good if "fit_s" in r]
        lines.append(
            f"{head} {np.median(calls):.0f} ({min(calls)}-{max(calls)}) |"
            f" {np.median([r['calls'] + r['check_calls'] for r in good]):.0f} |"
            f" {' | '.join(against)} |"
            f" {max(r['error_A'] for r in good):.4f} |"
            f" {max(r['energy_error_eV'] for r in good):.1e} |"
            f" {f'{np.median(each):.0f}' if each else '-'} |")
    return "\n".join(lines)


def step_cost(m, d, repeats=3):
    """Milliseconds of each step of the regression, the least of ``repeats``, for ``m``
    structures of ``d`` Cartesian coordinates on a smooth made-up surface."""
    def surface(x):
        return float(np.sin(x).sum()), -np.cos(x)

    def least(action):
        taken = []
        for _ in range(repeats):
            begun = time.perf_counter()
            action()
            taken.append(1e3 * (time.perf_counter() - begun))
        return min(taken)

    points = np.random.default_rng(1).normal(size=(m + repeats, d)) * 0.3
    known, rest = SurrogateSurface(), iter(points[m:])
    for x in points[:m]:
        known.add(x, *surface(x))

    def extend():
        x = next(rest)
        known.add(x, *surface(x))
        known.fit(optimize=False)

    return [least(known.fit), least(extend), least(lambda: known.evaluate(points[:7])),
            least(lambda: known.uncertainty(points[0])),
            least(lambda: known.hessian(points[0]))]


def step_costs(structures=(10, 20, 40), coordinates=(9, 30, 45)):
    """The table of :func:`step_cost`."""
    columns = ("M", "D", "M (1 + D)", "Hyperparameters and fit", "Fit, one structure more",
               "Energy and forces of 7 images", "Uncertainty of one", "Hessian")
    lines = [f"| {' | '.join(columns)} |", "|---" * len(columns) + "|"]
    lines += [f"| {m} | {d} | {m * (1 + d)} | " + " | ".join(
        f"{t:.2g}" if t < 10 else f"{t:.0f}" for t in step_cost(m, d)) + " |"
        for d in coordinates for m in structures]
    return "\n".join(lines)


def costs(rows):
    """What the regression takes, and from which cost of one evaluation on it pays:
    seconds beside the evaluations over evaluations saved, medians over the seeds."""
    columns = ("Case", "Method", "Coordinates", "Structures", "Fit, s", "Search, s",
               "Calls of the prior", "Break-even against CI-NEB, ms",
               "against band+eigenvector, ms")
    lines = [f"| {' | '.join(columns)} |", "|---" * len(columns) + "|"]
    for case, method in dict.fromkeys((r["case"], r["method"]) for r in rows):
        some = [r for r in rows if (r["case"], r["method"]) == (case, method)
                and r["success"] and "fit_s" in r]
        if not some:
            continue
        pays = []
        for name in ("CI-NEB", "band+eigenvector"):
            v = [1e3 * (r["seconds"] - r["oracle_s"]) / (b["calls"] - r["calls"])
                 for r in some for b in rows if b["success"] and b["method"] == name
                 and (b["case"], b["seed"]) == (case, r["seed"]) and b["calls"] > r["calls"]]
            pays.append(f"{np.median(v):.1f}" if v else "-")
        middle = {k: np.median([r[k] for r in some]) for k in (
            "coordinates", "calls", "fit_s", "search_s", "prior_calls")}
        lines.append(f"| {case} | {method} | {middle['coordinates']:.0f} |"
                     f" {middle['calls']:.0f} | {middle['fit_s']:.2f} |"
                     f" {middle['search_s']:.2f} | {middle['prior_calls']:.0f} |"
                     f" {' | '.join(pays)} |")
    return "\n".join(lines)


def report(group, rows):
    """The tables of a group and a line for each run that failed."""
    failed = [f"- failed: {r['case']}, start {r['seed']}, {r['method']}: " + r.get(
        "failure", f"order {r.get('order')}, {r.get('error_A', np.nan):.3f} A off, "
        f"converged {r.get('converged')} {r.get('reason', '')}")
        for r in rows if not r["success"]]
    top = []
    for case in dict.fromkeys(r["case"] for r in rows):
        some = [r["climbing_only"] for r in rows if r["case"] == case and r["success"]
                and r.get("climbing_only")]
        if some:
            top.append(f"- {case}: CI-NEB had {FMAX} eV/A on its climbing image alone after "
                       f"{np.median(some):.0f} calls ({min(some)}-{max(some)})")
    parts = [f"## {group}: {len(rows)} runs", table(rows), costs(rows), "\n".join(top),
             "\n".join(failed)]
    return "\n\n".join(p for p in parts if p)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--group", nargs="+", choices=[*GROUPS, "cost"],
                        default=[*GROUPS, "cost"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--json", type=Path, help="write every run here")
    parser.add_argument("--tables", type=Path, nargs="+",
                        help="print the tables of such files, run nothing")
    asked = parser.parse_args()
    if asked.tables:
        for file in asked.tables:
            for group, rows in json.loads(file.read_text(encoding="utf-8")).items():
                print(report(group, rows), "\n")
        return
    everything = {}
    with ProcessPoolExecutor(asked.jobs) as pool:
        for group in asked.group:
            if group == "cost":
                print(f"## cost\n\n{step_costs()}\n", flush=True)
                continue
            cases, methods = GROUPS[group]
            seeds = 1 if group == "robust" else asked.seeds
            tasks = [(c, s, m) for c in cases for m in methods for s in range(seeds)]
            begun = time.perf_counter()
            rows = everything[group] = []
            for r in pool.map(run, tasks):
                rows.append(r)
                print(f"{r['case']}, start {r['seed']}, {r['method']}: {r['calls']} calls, "
                      f"{'found' if r['success'] else 'not found'}, "
                      f"{r.get('seconds', np.nan):.1f} s", file=sys.stderr, flush=True)
            print(report(group, rows), f"\n\n{time.perf_counter() - begun:.0f} s\n",
                  flush=True)
            if asked.json:
                asked.json.write_text(json.dumps(everything, indent=1, default=float),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
