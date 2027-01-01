"""Find transitions, compute them, learn from them, and let the model choose the next ones.

    python examples/studies/transition_learning/run.py [--out DIR] [--quick] [--processes N]

Hops, exchanges, bond breaking, adsorption and desorption on nine metal surfaces, with EMT.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc111, fcc211
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import INK, PALE, SERIES, panels

from srxnkit.atoms import relax_to_minimum
from srxnkit.atoms.transition_features import (
    guessed_saddle,
    saddle_place,
    transition_descriptors,
)
from srxnkit.export import TransitionStore, validate_handoff, write_event_catalog
from srxnkit.export.event_catalog import event_catalog
from srxnkit.export.measured_transition import (
    RELAX,
    measure_approach,
    measure_transition,
)
from srxnkit.export.msdep_handoff import species_room
from srxnkit.export.transition_store import slab_name
from srxnkit.graphs import AtomRole, StructureRoles, attach_roles
from srxnkit.surfaces import diffusion_moves
from srxnkit.surrogate.barrier_model import BarrierModel, error_measures, grouped_errors

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
METALS = ("Cu", "Pt", "Ag", "Au", "Ni", "Pd")
SURFACES = {**{f"{m}(111)": (fcc111, m, (2, 2, 3)) for m in METALS},
            **{f"{m}(100)": (fcc100, m, (3, 3, 3)) for m in ("Cu", "Pt")},
            "Cu(211)": (fcc211, "Cu", (3, 2, 3))}
ADATOMS = (*METALS, "O", "N", "C")
HEADER = dict(system="adatoms and fragments on metals", level_of_theory="EMT (ASE)",
              provenance="examples/studies/transition_learning")


def surface(name: str) -> Atoms:
    build, metal, size = SURFACES[name]
    slab = build(metal, size, vacuum=9.0)
    z = np.unique(slab.positions[:, 2].round(2))
    held = z[len(z) // 3 - 1] if name.endswith("(211)") else z[0]
    slab.set_constraint(FixAtoms([a.index for a in slab if a.position[2] < held + 0.1]))
    return slab


def crowded(slab: Atoms) -> Atoms:
    """The slab with one Au atom on it that has the role of an inhibitor."""
    move = diffusion_moves(slab, "Au")[0]
    held = relax_to_minimum(move.initial, EMT(), settings=RELAX, verify=False)["atoms"]
    n = len(slab)
    return attach_roles(held, StructureRoles.from_atoms(
        {AtomRole.SUBSTRATE: range(n), AtomRole.INHIBITOR: [n]}))


def proposals(quick: bool) -> tuple[list, list]:
    """``(steps, approaches)``: what is to be computed, each a dict with its two ends."""
    steps, approaches = [], []
    for name in ("Cu(111)", "Pt(111)") if quick else SURFACES:
        slab = surface(name)
        key = dict(calculator="EMT", slab=slab_name(slab), surface=name)
        for element in ("Cu", "Pt", "Au", "O", "N") if quick else ADATOMS:
            square = name.endswith("(100)")
            for move in diffusion_moves(slab, element, exchange=square and element in METALS,
                                        max_jump_A=2.9):
                steps.append(dict(initial=move.initial, final=move.final, name={
                    **key, "adsorbate": element, "channel": "diffusion",
                    "mechanism_detail": move.mechanism, "sites": move.label,
                    "degeneracy_sigma": move.ways, "origin_site": move.origin.label,
                    "target_site": move.target.label,
                    "jump_vector_A": [float(v) for v in move.jump_vector_A]}))
            first = diffusion_moves(slab, element)[0]
            approaches.append(dict(slab=slab, adsorbed=first.initial, name={
                **key, "adsorbate": element, "mechanism_detail": "clean",
                "sites": first.origin.label, "degeneracy_sigma": 1}))
        if name.endswith("(111)"):
            steps += opened_dimers(name)
        if name in ("Cu(100)", "Pt(100)"):
            full = crowded(slab)
            for move in [m for m in diffusion_moves(full, "Cu") if m.clear][:3]:
                steps.append(dict(initial=move.initial, final=move.final, name={
                    **key, "adsorbate": "Cu", "channel": "diffusion",
                    "mechanism_detail": "hop beside an inhibitor", "sites": move.label
                    + f" {move.room_A:.2f}", "degeneracy_sigma": move.ways,
                    "origin_site": move.origin.label, "target_site": move.target.label,
                    "jump_vector_A": [float(v) for v in move.jump_vector_A]}))
                approaches.append(dict(slab=full, adsorbed=move.initial, name={
                    **key, "adsorbate": "Cu", "mechanism_detail": "beside an inhibitor",
                    "sites": f"{move.origin.label} {move.room_A:.2f}", "degeneracy_sigma": 1}))
    return steps, approaches


def opened_dimers(name: str) -> list:
    """Two atoms of the metal side by side, one of which hops away from the other.  Bonds of
    metals are what EMT is made for; with it OH, NH and H2 fall apart by themselves, and C-O and
    C-N on a metal are worth next to nothing."""
    build, metal, _ = SURFACES[name]
    slab = build(metal, (3, 3, 3), vacuum=9.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == 3]))
    move, n = diffusion_moves(slab, metal)[0], len(slab)
    first = move.initial.positions[-1]
    second = first + slab.cell[0] / 3
    turned = [np.array([np.cos(t) * x - np.sin(t) * y, np.sin(t) * x + np.cos(t) * y, 0.0])
              for x, y in [move.jump_vector_A] for t in np.deg2rad([0, 120, 240])]
    away = max(turned, key=lambda v: np.linalg.norm(second + v - first))
    pair = [move.initial + Atoms(metal, [second + v]) for v in (0 * away, away)]
    for made in pair:
        made.set_constraint(slab.constraints)
    return [dict(initial=pair[0], final=pair[1], breaks=[(n, n + 1)], name=dict(
        calculator="EMT", slab=slab_name(slab), surface=name, adsorbate=metal, channel="decomp",
        mechanism_detail="dimer opens", sites=move.label, degeneracy_sigma=2))]


def with_room(jobs: list, species: dict) -> None:
    """The room each adsorbate takes, into the names of ``jobs``."""
    rooms = {name: species_room(name, *one) for name, one in species.items()}
    for job in jobs:
        room = rooms[job["name"]["adsorbate"]]
        job["name"].update(footprint_A2=100 * room["footprint_nm2"],
                           exclusion_radius_A=room["R_eff_A"],
                           buried_volume_fraction=room["V_bur_pct"] / 100)


def relaxed(step: dict) -> dict:
    """The descriptors of a step need its relaxed ends."""
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    ends = [relax_to_minimum(step[k], EMT(), settings=RELAX, verify=False)
            for k in ("initial", "final")]
    a, b = (run["atoms"] for run in ends)
    return {**step, "initial": a, "final": b, "dE": ends[1]["energy_eV"] - ends[0]["energy_eV"],
            "x": transition_descriptors(a, b)}


def computed(job: tuple) -> tuple:
    """One search; ``place`` -- where the model expects the saddle, or ``None`` for a band."""
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    step, place = job
    guess = None if place is None else lambda a, b, _: guessed_saddle(a, b, *place)
    return measure_transition(step["initial"], step["final"], EMT(), step["name"], guess=guess,
                              breaks=step.get("breaks", ()))


def approached(job: dict) -> list:
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    n = len(job["slab"])
    return measure_approach(job["adsorbed"], range(n, len(job["adsorbed"])), job["slab"], EMT(),
                            job["name"])


class Learned:
    """The barrier, and where the saddle is, from the trusted steps so far."""

    def __init__(self, known: list) -> None:
        x, dE = np.array([k["x"] for k in known]), [k["dE"] for k in known]
        self.barrier = BarrierModel().fit(x, dE, [k["Ea"] for k in known])
        self.place = [BarrierModel().fit(x, dE, [k["place"][i] for k in known]) for i in (0, 1)]

    def places(self, steps: list) -> list:
        x, dE = np.array([s["x"] for s in steps]), [s["dE"] for s in steps]
        return list(zip(*(m.predict(x, dE)[0].tolist() for m in self.place)))

    def barriers(self, steps: list) -> tuple:
        return self.barrier.predict(np.array([s["x"] for s in steps]), [s["dE"] for s in steps])


def chosen(model: Learned, left: list, count: int) -> list:
    """Half where the model knows least, half where it expects the lowest barriers."""
    value, sd = model.barriers(left)
    unsure = list(np.argsort(-sd)[: count // 2])
    low = [i for i in np.argsort(value) if i not in unsure][: count - len(unsure)]
    return sorted(int(i) for i in unsure + low)


def learn(bundle: Bundle, store: TransitionStore, steps: list, run, quick: bool) -> dict:
    """The rounds.  A fixed part of the steps is held out and never learned from."""
    order = np.random.default_rng(0).permutation(len(steps))
    n_held = max(2, len(steps) // 5)
    held, left = [steps[i] for i in order[:n_held]], [steps[i] for i in order[n_held:]]
    first = max(4, len(left) // 4)
    known, log, failures = [], [], Counter()

    def assimilate(some, places):
        good = 0
        for step, (record, structures) in zip(some, run(computed, list(zip(some, places)))):
            store.add(record, structures)
            good += record["trusted"]
            failures[record["failure"]] += not record["trusted"]
            if record["trusted"]:
                known.append({**step, "Ea": record["Ea_fwd_eV"], "place": saddle_place(
                    structures["initial"], structures["saddle"], structures["final"])})
        return good

    cold = list(run(computed, [(s, None) for s in held]))
    sound = [i for i, (r, _) in enumerate(cold) if r["trusted"]]
    truth = np.array([cold[i][0]["Ea_fwd_eV"] for i in sound])
    now, left = left[:first], left[first:]
    places = [None] * len(now)
    for number in range(4 if not quick else 2):
        good = assimilate(now, places)
        model = Learned(known)
        value, sd = model.barriers([held[i] for i in sound])
        seen = error_measures(truth, value, sd)
        log.append(dict(round=number, computed=len(now), trusted=good, known=len(known),
                        held_out_mae_eV=seen["mae"], within_2sd=seen["within_2sd"]))
        if not left:
            break
        rounds_left = (3 if not quick else 1) - number
        pick = chosen(model, left, int(np.ceil(len(left) / max(1, rounds_left))))
        now = [left[i] for i in pick]
        left = [s for i, s in enumerate(left) if i not in set(pick)]
        places = model.places(now)
    mean = float(np.abs(truth - np.mean([k["Ea"] for k in known])).mean())
    return dict(log=log, known=known, held=held, cold=cold, sound=sound, model=model,
                failures={str(k): v for k, v in failures.items() if v}, mean_mae=mean,
                predicted=model.barriers([held[i] for i in sound]), truth=truth)


def compare_starts(found: dict, run) -> list:
    """Force calls on the held-out steps: from a band, the middle, and where the model says."""
    held = found["held"]
    middle = list(run(computed, [(s, (0.5, 0.0)) for s in held]))
    learned = list(run(computed, list(zip(held, found["model"].places(held)))))
    return [dict(step=f"{s['name']['adsorbate']} {s['name']['surface']} "
                      f"{s['name']['mechanism_detail']}",
                 band=a["force_calls"], middle=b["force_calls"], model=c["force_calls"],
                 band_trusted=a["trusted"], middle_first_try=b["trusted"] and not b["fell_back"],
                 model_first_try=c["trusted"] and not c["fell_back"],
                 same_barrier=bool(a["trusted"] and c["trusted"] and abs(
                     a["Ea_fwd_eV"] - c["Ea_fwd_eV"]) < 5e-3))
            for s, (a, _), (b, _), (c, _) in zip(held, found["cold"], middle, learned)]


def draw(bundle: Bundle, found: dict, starts: list, errors: dict) -> None:
    fig, axes = panels(1, 2, (7.2, 3.2))
    value, sd = found["predicted"]
    axes[0].errorbar(found["truth"], value, yerr=2 * sd, ls="none", marker="o", ms=5,
                     color=SERIES[0], ecolor=PALE, elinewidth=1.2)
    top = 1.1 * max(found["truth"].max(), value.max())
    axes[0].plot([0, top], [0, top], color=INK, lw=0.8)
    axes[0].set(title="Held-out steps, two sd", xlabel="computed barrier (eV)",
                ylabel="predicted barrier (eV)")
    axes[1].plot([r["known"] for r in found["log"]], [r["held_out_mae_eV"] for r in found["log"]],
                 marker="o", color=SERIES[0], label="model")
    axes[1].axhline(found["mean_mae"], color="#8a8a8a", ls="--", label="mean of the training")
    axes[1].set(title="Error against size", xlabel="transitions learned from",
                ylabel="mean absolute error (eV)", ylim=(0, None))
    axes[1].legend(loc="best")
    bundle.figure("fig1_learned_barriers", fig, "Left: barriers of steps the model has not seen. "
                  "Right: their error after each round.")
    fig, axes = panels(1, 2, (7.2, 3.2))
    names = ("band", "middle", "model")
    axes[0].boxplot([[s[n] for s in starts if s["band_trusted"]] for n in names], widths=0.5,
                    medianprops=dict(color=SERIES[1], lw=2))
    axes[0].set_xticks([1, 2, 3], names)
    axes[0].set(title="Held-out steps with a saddle", ylabel="force calls", ylim=(0, None))
    groups = list(errors)
    for k, kind in enumerate(("mean", "line", "model")):
        axes[1].bar(np.arange(len(groups)) + 0.26 * (k - 1), [errors[g][kind]["mae"] for g in
                    groups], width=0.24, color=(PALE, SERIES[1], SERIES[0])[k], label=kind)
    axes[1].set_xticks(range(len(groups)), [f"one {g}\nleft out" for g in groups])
    axes[1].set(title="Whole groups left out", ylabel="mean absolute error (eV)")
    axes[1].margins(y=0.3)
    axes[1].legend(loc="upper center", ncols=3)
    bundle.figure("fig2_starts_and_groups", fig, "Left: force calls of a search begun with a band, "
                  "in the middle of the straight way, and where the model puts the saddle. "
                  "Right: errors on a surface or an adsorbate that the training does not hold.")


def main(argv: list | None = None) -> int:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--processes", type=int, default=3)
    mine, rest = own.parse_known_args(argv)
    args = arguments(NAME, __doc__.splitlines()[0], rest)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Transitions that are found, computed and learned", args)
    store = TransitionStore(bundle.out / "store")
    if store.index.exists():
        store.index.unlink()
    with ProcessPoolExecutor(mine.processes) as pool:
        run = pool.map
        steps, approaches = proposals(args.quick)
        species = {e: (Atoms(e), 0) for e in {s["name"]["adsorbate"] for s in steps}}
        with_room(steps + approaches, species)
        steps = list(run(relaxed, steps))
        for pair in run(approached, approaches):
            for record, structures in pair:
                store.add(record, structures)
        found = learn(bundle, store, steps, run, args.quick)
        starts = compare_starts(found, run)
    for step, (record, structures) in zip(found["held"], found["cold"]):
        store.add(record, structures)
    known = found["known"]
    x, dE, y = (np.array([k[n] for k in known]) for n in ("x", "dE", "Ea"))
    errors = {g: grouped_errors(x, dE, y, [k["name"][g] for k in known])
              for g in ("surface", "adsorbate")}
    write_event_catalog(store, bundle.out / "catalog.json", HEADER, species)
    catalog, left = event_catalog(store, HEADER, species)
    reasons = dict(Counter(why["reason"] for why in left.values()))
    kept = Counter(s["channel"] for s in catalog["reactions"])
    problems = validate_handoff(catalog)
    bundle.check("catalog.valid", not problems, "the catalog passes its validation",
                 value=len(problems), expected="0 problems")
    bundle.check("catalog.size", len(catalog["reactions"]) >= (8 if args.quick else 60),
                 "trusted transitions in the catalog", value=len(catalog["reactions"]))
    bundle.check("model.error", found["log"][-1]["held_out_mae_eV"] < found["mean_mae"],
                 "the model errs less than the mean on held-out steps",
                 value=found["log"][-1]["held_out_mae_eV"], expected=f"below {found['mean_mae']}")
    # a step without a saddle between its ends has nothing to compare; its calls are in the sums
    fair = [s for s in starts if s["band_trusted"]]
    names = ("band", "middle", "model")
    median = {n: float(np.median([s[n] for s in fair])) for n in names}
    calls = [dict(steps=f"{len(fair)} with a saddle, median", **median),
             dict(steps=f"{len(fair)} with a saddle, sum", **{
                 n: sum(s[n] for s in fair) for n in names}),
             dict(steps=f"all {len(starts)}, sum", **{
                 n: sum(s[n] for s in starts) for n in names})]
    bundle.check("starts.fewer", median["model"] < median["band"], "a start from the model takes "
                 "fewer force calls than a band", value=median["model"],
                 expected=f"below {median['band']}")
    draw(bundle, found, starts, errors)
    rows = [dict(left_out=g, by=k, **{m: v for m, v in e.items()}) for g in errors
            for k, e in errors[g].items()]
    bundle.say("Rounds", markdown_table(found["log"]))
    bundle.say("Force calls", markdown_table(calls))
    bundle.say("Groups left out", markdown_table(rows))
    bundle.say("Held-out searches", markdown_table(starts))
    bundle.say("Kept and not", f"In the catalog: {dict(kept)}. Failed searches: "
               f"{found['failures']}. Trusted but left out: {len(left)} {reasons}.")
    for file in sorted(bundle.out.rglob("*")):
        if file.is_file() and ("store" in file.parts or file.name == "catalog.json"):
            bundle.path(file.relative_to(bundle.out).as_posix())
    return bundle.close(dict(rounds=found["log"], starts=starts, errors=errors, median=median,
                             kept=dict(kept), failures=found["failures"]), found["log"])


if __name__ == "__main__":
    raise SystemExit(main())
