"""Searches for a saddle on the surface itself against searches on four kinds of
surrogates of it: evaluations, errors, the surrogate's own time, and when each pays.

    python benchmarks/compare_ts_methods.py [--group GROUP ...] [--starts N] [--jobs N]
                                            [--cases CASE ...] [--json FILE] [--tables FILE ...]

Groups: ``development`` (Muller-Brown, the only surface settings were chosen on),
``analytic`` (Wolfe-Quapp, LEPS), ``coupled`` (a curved valley through 10, 30 and 60
coordinates), ``emt`` (metal adatoms), ``size`` (the number of functions of the linear
models), ``scaling`` (milliseconds of each step by structures and coordinates) and
``learning`` (force error by structures known).  Run ``scaling`` alone.

First images, force to reach, check and success are those of ``bench_surrogate_ts``.  The
direct single-ended searches start from the highest of the first images, evaluated once,
along the band's direction there; ``band+eigenvector`` relaxes a band loosely first, as
the surrogate searches do.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import pairwise
from pathlib import Path

import bench_surrogate_ts as bench
import numpy as np

from srxnkit.paths import NEBSettings
from srxnkit.paths.neb import interpolate
from srxnkit.saddles import dimer_search, eigenvector_following
from srxnkit.saddles.dimer import DimerSettings
from srxnkit.surrogate import (
    ActivationFeatures,
    CartesianCoordinates,
    FourierSettings,
    LastLayerCorrection,
    RandomFourierRegression,
    SplineBasis,
    SplineRegression,
    SurrogateSearchSettings,
    SurrogateSurface,
    surrogate_saddle_search,
)

FUNCTIONS = 600                 # random Fourier features
NEURONS = 200                   # of the frozen layer
ORACLES_S = (1.0e-3, 1.0, 300.0)

# ---- a curved valley through many coordinates


class CurvedValley:
    """A double well along ``s`` with ``dims - 1`` springs whose rest points bend with
    ``s^2``, all turned by one rotation so that no coordinate is special.

    ``E = barrier ((s/s0)^2 - 1)^2 + sum_i k_i (y_i - c_i s^2)^2 / 2``: minima at ``s = -s0``
    and ``s0``, the one saddle at the origin, ``barrier`` above them.  An objective has
    three coordinates an atom, so spectators with a spring of 1 eV/A^2 fill up the last
    atom.  ``low`` is a cheap version, softer, less bent and out of place."""

    def __init__(self, dims, seed=11, low=False):
        rng = np.random.default_rng(seed)
        self.dims, self.size = dims, 3 * int(np.ceil(dims / 3))
        self.turn = np.linalg.qr(rng.normal(size=(dims, dims)))[0]
        self.k = np.exp(rng.uniform(0.0, np.log(10.0), dims - 1))
        bend = rng.normal(size=dims - 1)
        self.c = 0.6 * bend / np.linalg.norm(bend)
        self.barrier, self.s0, self.shift = 0.5, 1.0, np.zeros(self.size)
        if low:
            self.k, self.c, self.barrier = 0.9 * self.k, 0.85 * self.c, 0.4
            away = rng.normal(size=self.size)
            self.shift = 0.1 * away / np.linalg.norm(away)

    def __call__(self, x):
        x = np.asarray(x, float) - self.shift
        z, spare = self.turn.T @ x[:self.dims], x[self.dims:]
        s, off = z[0], z[1:] - self.c * z[0] ** 2
        well = (s / self.s0) ** 2 - 1.0
        g = np.empty(self.dims)
        g[1:] = self.k * off
        g[0] = 4.0 * self.barrier * well * s / self.s0**2 - 2.0 * s * (g[1:] @ self.c)
        energy = self.barrier * well**2 + 0.5 * (g[1:] @ off) + 0.5 * spare @ spare
        return float(energy), -np.concatenate([self.turn @ g, spare])

    def minimum(self, side):
        z = np.concatenate([[side * self.s0], self.c * self.s0**2])
        return np.concatenate([self.turn @ z, np.zeros(self.size - self.dims)])


def built(name, start):
    if not name.startswith("coupled"):
        return bench.built(name, start)
    surface = CurvedValley(int(name.split()[1]))
    low = CurvedValley(surface.dims, low=True)
    images = interpolate(surface.minimum(-1.0), surface.minimum(1.0), 7)
    return dict(surface=surface, images=bench.bumped(images, start, 0.05),
                saddles=[np.zeros(surface.size)], rigid="none", coordinates=None,
                prior=lambda strength, x: low(x))


# ---- the methods


def single_ended(method, obj, case):
    """From the highest of the first images, each evaluated once."""
    images = case["images"]
    top = max(range(1, len(images) - 1), key=lambda k: obj(images[k])[0])
    along = images[top + 1] - images[top - 1]
    if method == "dimer":
        found = dimer_search(obj, images[top], along, DimerSettings(fmax=bench.FMAX))
    else:
        found = eigenvector_following(obj, images[top], mode_hint=along, fmax=bench.FMAX)
    return dict(x=found.x, mode=found.mode, converged=found.converged)


def trained_layer(low, inner, images, neurons, samples=400, steps=200):
    """The hidden layer of a network with one, fitted to energies of the cheap potential
    about the first images: what a pretrained potential would bring along."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    path = np.array(images)
    x = path[rng.integers(len(path), size=samples)]
    x = x + rng.normal(size=x.shape) * 0.2
    q = inner.features(x)
    energy = np.array([low(p)[0] for p in x])
    energy = np.minimum(energy, energy.min() + 10.0)
    middle, spread = energy.mean(), energy.std()
    target = (energy - middle) / spread
    unit, center = inner.features_per_angstrom(path[0]), q.mean(axis=0)
    w = rng.normal(size=(neurons, q.shape[1])) / unit
    b = rng.normal(size=neurons) - w @ center
    c = rng.normal(size=neurons) / np.sqrt(neurons)
    shapes = np.cumsum([w.size, b.size])

    def loss(p):
        w, b, c = np.split(p, shapes)
        w = w.reshape(neurons, -1)
        h = np.tanh(q @ w.T + b)
        off = (h @ c - target) / samples
        back = off[:, None] * (1.0 - h * h) * c
        return (0.5 * samples * off @ off + 5e-6 * p @ p,
                np.concatenate([(back.T @ q).ravel(), back.sum(axis=0), h.T @ off]) + 1e-5 * p)

    found = minimize(loss, np.concatenate([w.ravel(), b, c]), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=steps)).x
    w, b, _ = np.split(found, shapes)
    return ActivationFeatures(inner, w.reshape(neurons, -1), b, "tanh",
                              np.sqrt(1.0 / neurons) * 3.0)


def surrogate(kind, case, size):
    """An empty model for a case."""
    inner = case["coordinates"] or CartesianCoordinates()
    low, images = partial(case["prior"], 1.0), case["images"]
    if kind == "GP":
        return SurrogateSurface(inner)
    if kind == "Delta-GP":
        return SurrogateSurface(inner, low)
    if kind == "Fourier":
        return RandomFourierRegression(inner, None, FourierSettings(count=size or FUNCTIONS))
    if kind == "spline":
        return SplineRegression(SplineBasis(inner, images))
    if kind == "last layer":
        return LastLayerCorrection(low, trained_layer(low, inner, images, size or NEURONS))
    raise ValueError(kind)


def on_a_surrogate(method, obj, case):
    kind, _, rest = method.partition(" / ")
    stage, _, size = rest.partition(", ")
    begun = time.perf_counter()
    model = surrogate(kind, case, int(size or 0))
    made_s = time.perf_counter() - begun
    images = case["images"]
    found = surrogate_saddle_search(
        obj, images[0], images[-1],
        SurrogateSearchSettings(fmax=bench.FMAX, max_evaluations=bench.MOST,
                                refine="none" if stage == "band" else "rfo"),
        band=NEBSettings(n_images=len(images) - 2), images=images, model=model)
    seconds = {k: float(np.sum([r[k] for r in found.rounds])) for k in ("fit_s", "search_s")}
    return dict(x=found.saddle.x, mode=found.saddle.mode, converged=found.converged,
                search_calls=found.search_calls, check_calls=found.verification_calls,
                prior_calls=found.prior_calls, rounds=len(found.rounds), made_s=made_s,
                reason=found.saddle.reason, misfit=getattr(model, "misfit", None), **seconds)


def search(method, obj, case):
    if " / " in method:
        return on_a_surrogate(method, obj, case)
    return (single_ended if method in ("dimer", "eigenvector") else bench.on_the_surface)(
        method, obj, case)


def run(task):
    return bench.run(task, built, search)


DIRECT = ["CI-NEB", "dimer", "eigenvector", "band+eigenvector"]
LEARNED = ["GP / band", "GP / hybrid", "Fourier / hybrid", "spline / hybrid",
           "Delta-GP / hybrid", "last layer / hybrid"]
GROUPS = {
    "development": ["MB one step", "MB two steps"],
    "analytic": ["WQ one step", "WQ two steps", "WQ bowed right", "LEPS line", "LEPS space"],
    "coupled": ["coupled 10", "coupled 30", "coupled 60"],
    "emt": ["Cu hop", "Pt hop", "Cu exchange", "Pt exchange"],
    "size": ["WQ one step", "coupled 10", "coupled 30", "Cu hop"],
}
SIZES = [f"Fourier / hybrid, {n}" for n in (150, 300, 1200, 2400)] + [
    f"last layer / hybrid, {n}" for n in (50, 800)]


# ---- tables


def lines(columns, rows):
    return "\n".join([f"| {' | '.join(columns)} |", "|---" * len(columns) + "|",
                      *(f"| {' | '.join(str(v) for v in r)} |" for r in rows)])


def own_seconds(r):
    """Time beside the surface's: for a surrogate that of model and search."""
    return (r["made_s"] + r["fit_s"] + r["search_s"] if "fit_s" in r
            else max(r["seconds"] - r["oracle_s"], 0.0))


def summary(rows):
    """``{case: {method: medians over the starts that succeeded}}``."""
    out = {}
    for case, method in dict.fromkeys((r["case"], r["method"]) for r in rows):
        some = [r for r in rows if (r["case"], r["method"]) == (case, method)]
        good = [r for r in some if r["success"]]
        entry = dict(good=len(good), of=len(some),
                     false=sum(bool(r.get("converged")) and not r["success"] for r in some))
        if good:
            entry.update(
                calls=float(np.median([r["calls"] for r in good])),
                least=min(r["calls"] for r in good), most=max(r["calls"] for r in good),
                check=float(np.median([r["check_calls"] for r in good])),
                distance=max(r["distance_A"] for r in good),
                barrier=max(r["energy_error_eV"] for r in good),
                own=float(np.median([own_seconds(r) for r in good])))
        out.setdefault(case, {})[method] = entry
    return out


def comparison(found):
    rows = []
    for case, methods in found.items():
        base = methods.get("CI-NEB", {}).get("calls")
        for method, e in methods.items():
            head = [case, method, f"{e['good']}/{e['of']}", e["false"]]
            rows.append(head + ["-"] * 6 if not e["good"] else head + [
                f"{e['calls']:.0f} ({e['least']}-{e['most']})", f"{e['calls'] + e['check']:.0f}",
                f"{base / e['calls']:.1f}" if base else "-", f"{e['distance']:.4f}",
                f"{e['barrier']:.1e}", f"{e['own']:.3f}"])
    return lines(("Case", "Method", "Found", "Wrong claims", "Calls (range)", "+ order check",
                  "CI-NEB / this", "Position error, A", "Barrier error, eV", "Own time, s"),
                 rows)


def effective_times(found):
    """``T = N t + own`` for each cost ``t`` of a call, of the methods that found the
    saddle from every start, and which of them no other beats in both parts."""
    rows = []
    for case, methods in found.items():
        sure = {m: e for m, e in methods.items() if e["good"] == e["of"]}
        if not sure:
            continue
        cells = []
        for t in ORACLES_S:
            times = {m: e["calls"] * t + e["own"] for m, e in sure.items()}
            first, *others = sorted(times, key=times.get)
            second = f"; then {others[0]} {times[others[0]]:.3g}" if others else ""
            cells.append(f"{first} {times[first]:.3g}{second}")
        front = sorted((e["calls"], e["own"], m) for m, e in sure.items() if not any(
            o["calls"] <= e["calls"] and o["own"] <= e["own"] and o is not e
            and (o["calls"], o["own"]) != (e["calls"], e["own"]) for o in sure.values()))
        turns = [f"{m} ({n:.0f}, {own:.2g} s)" for n, own, m in front]
        steps = [f"{1e3 * (a[1] - b[1]) / (b[0] - a[0]):.3g}"
                 for a, b in pairwise(front) if b[0] > a[0]]
        rows.append([case, *cells, ", ".join(turns), ", ".join(steps) or "-"])
    return lines(("Case", *(f"Least time at {t:g} s a call, s" for t in ORACLES_S),
                  "No other better in both (calls, own time)",
                  "Cost of a call where neighbors on that list are level, ms"), rows)


def report(group, rows):
    found = summary(rows)
    failed = [f"- {r['case']}, start {r['seed']}, {r['method']}: " + r.get(
        "failure", f"{r['calls']} calls, order {r.get('order')}, "
        f"{r.get('error_A', np.nan):.3f} A off, converged {r.get('converged')}, "
        f"misfit {r.get('misfit') or 1:.3g} {r.get('reason', '')}")
        for r in rows if not r["success"]]
    parts = [f"## {group}: {len(rows)} runs", comparison(found), effective_times(found),
             "\n".join(failed)]
    return "\n\n".join(p for p in parts if p)


# ---- size and accuracy of the models alone


def models_for(dims):
    surface = CurvedValley(dims)
    case = built(f"coupled {dims}", 0)
    path = np.array(case["images"])
    return surface, path, {
        "GP": lambda: surrogate("GP", case, 0),
        "Fourier 600": lambda: surrogate("Fourier", case, 600),
        "Fourier 2400": lambda: surrogate("Fourier", case, 2400),
        "spline": lambda: surrogate("spline", case, 0),
        "last layer 200": lambda: surrogate("last layer", case, 200)}


def about(path, count, seed, spread=0.05):
    """Structures near the straight path."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(size=(count, 1))
    return path[0] + t * (path[-1] - path[0]) + rng.normal(size=(count, path.shape[1])) * spread


def scaling(structures=(5, 10, 20, 40, 80), dims=(10, 30, 60)):
    """Milliseconds, the least of three."""
    def least(action, repeats=3):
        taken = []
        for _ in range(repeats):
            begun = time.perf_counter()
            action()
            taken.append(1e3 * (time.perf_counter() - begun))
        return f"{min(taken):.3g}"

    rows = []
    for d in dims:
        surface, path, models = models_for(d)
        for name, make in models.items():
            for m in structures:
                model, points = make(), about(path, m + 3, 1)
                for x in points[:m]:
                    model.add(x, *surface(x))
                model.fit(optimize=False)
                rest = iter(points[m:])

                def one_more(model=model, rest=rest, surface=surface):
                    x = next(rest)
                    model.update(x, *surface(x))

                functions = getattr(model, "weights", np.empty(0)).size
                rows.append([d, name, functions or m * (1 + path.shape[1]), m, least(one_more),
                             least(partial(model.evaluate, path[1:-1])),
                             least(partial(model.predict, path[4])),
                             least(model.fit, 1) if functions or m * d <= 1300 else "-"])
                print(rows[-1], file=sys.stderr, flush=True)
    return lines(("D", "Model", "Unknowns", "Structures", "One structure more, ms",
                  "Energy and forces of 7, ms", "Prediction with variances and Hessian, ms",
                  "Hyperparameters, ms"), rows)


def learning(structures=(5, 10, 20, 40), dims=(10, 30, 60)):
    """Root mean square error of a force component on 50 structures not seen, eV/A."""
    rows = []
    for d in dims:
        surface, path, models = models_for(d)
        test = about(path, 50, 2)
        truth = np.array([surface(x)[1] for x in test])
        for name, make in models.items():
            cells = []
            for m in structures:
                if name == "GP" and m * d > 1300:
                    cells.append("-")
                    continue
                model = make()
                for x in about(path, m, 1):
                    model.add(x, *surface(x))
                model.fit()
                off = np.sqrt(np.mean((model.evaluate(test)[1] - truth) ** 2))
                cells.append(f"{off:.3g} ({getattr(model, 'misfit', 1.0):.3g})")
            rows.append([d, name, *cells])
            print(rows[-1], file=sys.stderr, flush=True)
    return lines(("D", "Model", *(f"{m} structures: error (misfit)" for m in structures)), rows)


def main():
    alone = {"scaling": scaling, "learning": learning}
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--group", nargs="+", choices=[*GROUPS, *alone],
                        default=[*GROUPS, *alone])
    parser.add_argument("--starts", type=int, default=5)
    parser.add_argument("--cases", nargs="+", help="only these of the groups")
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
    for group in asked.group:
        if group in alone:
            print(f"## {group}\n\n{alone[group]()}\n", flush=True)
            continue
        methods = SIZES if group == "size" else [*DIRECT, *LEARNED]
        cases = [c for c in GROUPS[group] if not asked.cases or c in asked.cases]
        tasks = [(c, s, m) for c in cases for m in methods for s in range(asked.starts)]
        rows = everything[group] = []
        begun = time.perf_counter()
        with ProcessPoolExecutor(asked.jobs) as pool:
            for r in pool.map(run, tasks):
                rows.append(r)
                print(f"{r['case']}, start {r['seed']}, {r['method']}: {r['calls']} calls, "
                      f"{'found' if r['success'] else 'not found'}, "
                      f"{r.get('seconds', np.nan):.1f} s", file=sys.stderr, flush=True)
        print(report(group, rows), f"\n\n{time.perf_counter() - begun:.0f} s\n", flush=True)
        if asked.json:
            asked.json.write_text(json.dumps(everything, indent=1, default=float),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
