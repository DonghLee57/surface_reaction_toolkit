"""Surface reactions of deposition, on oxides and on Si(100), beside published barriers.

    python examples/lit_05_ald_and_si100_barriers/run.py [--out DIR] [--quick]
    python examples/lit_05_ald_and_si100_barriers/run.py --stage compute \\
        --calculator sevennet:7net-nano --refine-calculator sevennet:7net-omni --step all

The first stage builds the two ends of each step and first images between them, no energy.
The second finds the saddles with potentials the user has installed.
"""

from __future__ import annotations

import json
import logging
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import diamond100
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.clusters import ALUMINA, ISOPROPYL, METHYL, free_molecule, on_silica
from _common.literature import KCAL, cited
from _common.plotting import INK, MUTED, SERIES, bar_values, formula, panels

from srxnkit.atoms import (
    load_umlip,
    minimum_energy_path,
    modes_from_calculator,
    refine_barrier_with_calculator,
    relax_to_minimum,
)
from srxnkit.atoms.band_start import idpp_images, start_report
from srxnkit.geometry import reaction_pairs
from srxnkit.geometry.state_structures import placement_verdict
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.numerics import minimum_image
from srxnkit.paths import NEBSettings, ligand_images
from srxnkit.reactions import NetworkState
from srxnkit.saddles import EigenvectorFollowingSettings, FollowingSettings
from srxnkit.validation.transition_checks import band_start_sound

NAME = Path(__file__).resolve().parent.name
COMPUTED = Path(__file__).resolve().parent / "computed.json"
#: published energies in eV, a range where the source gives one
PUBLISHED = (
    ("TMA cycle, adduct formation", 0.57, 0.74, "widjaja2002"),
    ("TMA cycle, barrier to CH4", 0.52, 0.91, "widjaja2002"),
    ("TMA cycle, energy released", 1.30, 1.70, "widjaja2002"),
    ("DIPAS, adsorption", 0.67, 0.67, "dipas2014"),
    ("DIPAS, barrier to amine", 0.38, 0.38, "dipas2014"),
    ("SiH4, one dimer", 7.4 * KCAL, 7.4 * KCAL, "kang2001"),
    ("SiH4, two dimers", 14.3 * KCAL, 14.3 * KCAL, "kang2001"),
    ("SiH4, desorption experiments", 3.3 * KCAL, 4.0 * KCAL, "kang2001"),
    ("SiH4, from physisorbed", 0.919, 0.919, "lin2003"))
#: earlier results of this library, docs/CASE_LOG.md C01: DIPAS on a silanol of a silica slab
EARLIER = {"amine": {"7net-nano": 0.70, "7net-omni": 0.51},
           "H2": {"7net-nano": 1.27, "7net-omni": 1.32}}
TMA, WATER = ("Al", [METHYL] * 3), ("O", ["H", "H"])
DIPAS = ("Si", [("N", [ISOPROPYL, ISOPROPYL]), "H", "H", "H"])
SILANE, DISILANE = ("Si", ["H"] * 4), ("Si", [("Si", ["H"] * 3), "H", "H", "H"])
SILICON_A, DIMER_A, BUCKLED_A, SI_H_A = 5.43, 2.35, 0.75, 1.48
MOLECULE_ATOMS = {"TMA": 13, "H2O": 3, "DIPAS": 25, "SiH4": 5, "Si2H6": 8}
IMAGES = 7
RELAX = FollowingSettings(fmax=0.03)
FOLLOW = EigenvectorFollowingSettings(fmax=0.03)
#: step: what it is, atoms in the ring of the published saddle (0: no ring), and the
#: published numbers for its barrier
STEPS = {
    "TMA_OH_adduct": ("TMA + Al-OH -> adduct", 0, ()),
    "TMA_OH_methane": ("adduct -> Al-O-AlMe2 + CH4", 4, ("TMA cycle, barrier to CH4",)),
    "H2O_AlMe_adduct": ("H2O + Al-CH3 -> adduct", 0, ()),
    "H2O_AlMe_methane": ("adduct -> Al-OH + CH4", 4, ("TMA cycle, barrier to CH4",)),
    "DIPAS_OH_amine": ("DIPAS + Si-OH -> amine", 4, ("DIPAS, barrier to amine",)),
    "DIPAS_OH_H2": ("DIPAS + Si-OH -> H2", 4, ()),
    "SiH4_one_dimer": ("SiH4 on one dimer", 4, ("SiH4, one dimer",)),
    "SiH4_two_dimers": ("SiH4 across two dimers", 0, ("SiH4, two dimers",)),
    "Si2H6_one_dimer": ("Si2H6 on one dimer", 4, ())}


class NoPairError(RuntimeError):
    """No orientation gave two sound ends."""


def silicon(layers: int = 6) -> tuple:
    """Si(100) in a 4 x 2 cell, dimers buckled one way and the other along a row, hydrogen
    below; ``(slab, dimers)``, each dimer its lower atom first, neighbors in a row."""
    slab = diamond100("Si", (4, 2, layers), a=SILICON_A, vacuum=9.0)
    slab.pbc = True
    x, n = slab.positions, len(slab)
    top = np.flatnonzero(x[:, 2] > x[:, 2].max() - 0.1)
    below = np.flatnonzero(abs(x[:, 2] - x[:, 2].max() + SILICON_A / 4) < 0.1)
    v = slab.get_distances(top[0], below, mic=True, vector=True)
    back = v[np.argmin(np.linalg.norm(v, axis=1))] * [1, 1, 0]
    along = back / np.linalg.norm(back)                        # of a row; dimers lie across
    across = np.array([-along[1], along[0], 0.0])
    across = across * np.sign(across[np.argmax(abs(across))])
    step = SILICON_A / np.sqrt(2.0)
    origin = x[top[0]]
    cells = {i: tuple(np.round([(x[i] - origin) @ across / step,
                                (x[i] - origin) @ along / step]).astype(int)) for i in top}
    dimers, taken = [], set()
    for i in sorted(top, key=lambda i: cells[i]):
        if i in taken or cells[i][0] % 2:
            continue
        d = minimum_image(x[top] - x[i] - step * across, slab.cell[:], slab.pbc)
        j = int(top[np.argmin(np.linalg.norm(d[:, :2], axis=1))])
        taken |= {i, j}
        low, high = (i, j) if cells[i][1] % 2 else (j, i)
        toward = across if low == i else -across
        flat = np.sqrt(DIMER_A**2 - BUCKLED_A**2)
        x[low] += 0.5 * (step - flat) * toward - [0, 0, 0.55]
        x[high] += -0.5 * (step - flat) * toward + [0, 0, BUCKLED_A - 0.55]
        dimers.append((int(low), int(high), cells[i]))
    bottom = np.flatnonzero(x[:, 2] < x[:, 2].min() + 0.1)
    down = []
    for i in bottom:                      # where the two atoms of the crystal below were
        d = slab.get_distances(i, range(n), mic=True, vector=True)
        near = [w for w in d if 0.1 < np.linalg.norm(w) < 2.5]
        flat = near[0] * [1, 1, 0]
        turned = np.array([-flat[1], flat[0], 0.0])
        for s in (1, -1):
            w = s * turned - [0, 0, abs(near[0][2])]
            down.append(x[i] + SI_H_A * w / np.linalg.norm(w))
    constraint = [*bottom, *range(n, n + len(down))]
    slab = slab + Atoms("H" * len(down), down)
    slab.set_constraint(FixAtoms(constraint))
    rows: dict = {}
    for low, high, cell in dimers:
        rows.setdefault(cell[0], []).append((cell[1], low, high))
    return slab, [(low, high) for _, low, high in sorted(next(iter(rows.values())))]


def joined(surface: Atoms, molecule: Atoms, over: int) -> Atoms:
    """``molecule`` behind the atoms of ``surface``, 5 A over its atom ``over``."""
    molecule = molecule.copy()
    molecule.positions += surface.positions[over] + [0, 0, 5.0] - molecule.positions.mean(axis=0)
    out = surface + molecule
    out.set_constraint(surface.constraints)
    return out


def ends_of(atoms: Atoms, broken: list, formed: list, starts: int) -> tuple:
    """The two ends of the step, the pair whose ends are nearest each other."""
    held = {i for c in atoms.constraints for i in c.index}
    if any(atoms.pbc):                    # of a slab, only what reacts moves to begin with
        held |= {i for i in range(len(atoms)) if atoms.positions[i, 2] < 0.0} \
            | set(atoms.info["surface"])
    pairs = reaction_pairs(atoms.positions, atoms.get_chemical_symbols(), molecule_bonds(atoms),
                           broken, formed, held, cell=atoms.cell[:], pbc=atoms.pbc,
                           starts=starts)
    if not pairs:
        raise NoPairError("no sound pair of ends")
    out = []
    for end in (pairs[0].reactant, pairs[0].product):
        out.append(atoms.copy())
        out[-1].set_positions(end.positions, apply_constraint=False)
    return tuple(out)


def held_by(atoms: Atoms, center: int, element: str) -> list:
    """The atoms of ``element`` bonded to ``center``."""
    return sorted(j for b in molecule_bonds(atoms) if center in b for j in b
                  if j != center and atoms.symbols[j] == element)


def on_cluster(first: str, starts: int) -> dict:
    """The steps of one molecule on one cluster: ``{step: (initial, final, broken, formed)}``."""
    if first == "TMA":
        base, tree, over, name = on_silica("H", ALUMINA), TMA, 0, "TMA_OH"
    elif first == "H2O":
        base, tree, name = on_silica(("Al", [METHYL, METHYL]), ALUMINA), WATER, "H2O_AlMe"
        over = next(i for i in range(6, len(base)) if base.symbols[i] == "Al")
    else:
        base, tree, over, name = on_silica("H"), DIPAS, 0, "DIPAS_OH"
    n, both, out = len(base), joined(base, free_molecule(tree), over), {}
    if first == "DIPAS":
        for gas, element in (("amine", "N"), ("H2", "H")):
            leaves = held_by(both, n, element)[0]
            broken, formed = [(0, n - 1), (n, leaves)], [(0, n), (n - 1, leaves)]
            out[f"{name}_{gas}"] = *ends_of(both, broken, formed, starts), broken, formed
        return out
    formed = [(over, n)]
    initial, adduct = ends_of(both, [], formed, starts)
    out[f"{name}_adduct"] = initial, adduct, [], formed
    oxygen, metal = (0, n) if first == "TMA" else (n, over)
    for h in held_by(adduct, oxygen, "H"):          # like ones, not all with room for it
        for carbon in held_by(adduct, metal, "C"):
            broken, formed = [(oxygen, h), (metal, carbon)], [(h, carbon)]
            try:
                out[f"{name}_methane"] = *ends_of(adduct, broken, formed, 1), broken, formed
                return out
            except NoPairError:
                continue
    raise NoPairError(f"{name}: no methyl has room for the hydrogen")


def on_silicon(starts: int) -> dict:
    slab, dimers = silicon()
    slab.info["surface"] = list(range(len(slab)))
    (low, high), (_, next_high) = dimers[:2]
    n, out = len(slab), {}
    for step, tree, second in (("SiH4_one_dimer", SILANE, high),
                               ("SiH4_two_dimers", SILANE, next_high),
                               ("Si2H6_one_dimer", DISILANE, high)):
        both = joined(slab, free_molecule(tree), low)
        both.info["surface"] = slab.info["surface"]
        broken, formed = [(n, n + 1)], [(n, low), (n + 1, second)]
        out[step] = *ends_of(both, broken, formed, starts), broken, formed
    return out


def ring(initial: Atoms, broken: list, formed: list) -> int:
    """Atoms in the ring of the bonds that change and of those between their atoms, all the
    changing ones in it; 0 without one."""
    changing = {frozenset(b) for b in (*broken, *formed)}
    bonds = changing | {frozenset(b) for b in molecule_bonds(initial)}
    first, *others = sorted({i for b in changing for i in b})
    for order in permutations(others):
        around = {frozenset(b) for b in zip((first, *order), (*order, first))}
        if len(others) > 1 and changing <= around <= bonds:
            return len(others) + 1
    return 0


def first_images(initial: Atoms, final: Atoms) -> dict:
    """``{how: (images, report, verdict)}`` of a band between the ends."""
    out = {}
    if not any(initial.pbc):
        x = ligand_images(initial.positions, final.positions, initial.get_chemical_symbols(),
                          molecule_bonds(initial), molecule_bonds(final), n_images=IMAGES)
        out["ligands"] = []
        for positions in x:
            out["ligands"].append(initial.copy())
            out["ligands"][-1].set_positions(positions, apply_constraint=False)
    out["idpp"] = idpp_images(initial, final, IMAGES)
    return {how: (images, start_report(images), band_start_sound(start_report(images), how, how))
            for how, images in out.items()}


def built(bundle: Bundle, quick: bool) -> dict:
    """Every step with its ends, their bonds and its first images."""
    starts = 1 if quick else 12
    ends = {**on_cluster("TMA", 12), **on_cluster("H2O", 12),
            **on_cluster("DIPAS", starts), **on_silicon(starts)}
    found = {}
    for step, (what, size, _) in STEPS.items():
        initial, final, broken, formed = ends[step]
        surface = len(initial) - MOLECULE_ATOMS[step.split("_")[0]]
        ids, symbols = range(len(initial)), dict(enumerate(initial.get_chemical_symbols()))
        before = {tuple(sorted(b)) for b in molecule_bonds(initial)}
        after = (before - {tuple(sorted(b)) for b in broken}) \
            | {tuple(sorted(b)) for b in formed}
        held = {i for c in initial.constraints for i in c.index}
        placed = placement_verdict(final, list(ids), NetworkState.from_graph(symbols, after),
                                   held, held, allow_metal_surface_bonds=True)
        bundle.check(f"product.bonds {step}", placed.ok, f"{what}: the product has its bonds")
        got = ring(initial, broken, formed)
        bundle.check(f"saddle.ring {step}", got == size,
                     f"{what}: the atoms that react are in the ring of the published saddle"
                     if size else f"{what}: no ring", value=got, expected=str(size))
        images = first_images(initial, final)
        good = [how for how, (*_, verdict) in images.items() if verdict.ok]
        bundle.check(f"band_start.sound {step}", bool(good),
                     f"{what}: first images without torn bonds or clashes",
                     value=max(r.closest for _, r, _ in images.values()),
                     expected=">= 0.5 of the covalent radii")
        how = good[0] if good else "idpp"
        path, report, _ = images[how]
        bundle.structure(f"{step}_ends", [initial, final], step=what)
        bundle.structure(f"{step}_first_images", path, step=what)
        found[step] = dict(what=what, atoms=len(initial), surface_atoms=surface, ring=got,
                           first_images=how,
                           closest=report.closest, stretch=report.stretch,
                           lengths={f"{symbols[i]}-{symbols[j]} {kind}": [
                               float(a.get_distance(i, j, mic=True)) for a in path]
                               for kind, bonds in (("breaks", broken), ("forms", formed))
                               for i, j in bonds}, ends=(initial, final), images=path)
    return found


def separated(initial: Atoms, relaxed: Atoms, n: int, calculator) -> float:
    """The energy of the surface and of the molecule behind it, relaxed apart."""
    surface, molecule = initial[:n], relaxed[n:]
    molecule.set_constraint()
    molecule.pbc = False
    return sum(relax_to_minimum(piece, calculator, settings=RELAX, verify=False)["energy_eV"]
               for piece in (surface, molecule))


def saddle_of(step: str, ends: tuple, fast, fine, bundle: Bundle) -> tuple:
    """``(path, imaginary modes, minima a descent reached)`` of one step."""
    path = minimum_energy_path(
        *ends, fast.calculator, settings=NEBSettings(n_images=IMAGES, fmax=0.08, max_steps=300),
        refine="eigenvector", refine_settings=FOLLOW, identity="bond_graph", relabel=False,
        tag=step)
    if fine:
        path = refine_barrier_with_calculator(path, fine, fast_calculator=fast,
                                              identity="bond_graph", settings=FOLLOW,
                                              relax_settings=RELAX, tag=step)
    saddle = path["atoms"]
    held = {i for c in saddle.constraints for i in c.index}
    modes = modes_from_calculator(saddle.copy(), (fine or fast).calculator,
                                  active=[i for i in range(len(saddle)) if i not in held])
    bundle.report.absorb(path["guards"], source=step)
    bundle.structure(f"{step}_saddle", [path["images"][0], saddle, path["images"][-1]])
    reached = sorted(str(s.get("reached")) for s in (path["descent"] or {}).values())
    return (path, int(np.count_nonzero(modes["modes"].imaginary_energies_eV > 1e-3)),
            " and ".join(reached))


def computed(bundle: Bundle, args, found: dict) -> list:
    """The saddle of each step asked for, its modes, and its barrier from the complex and
    from the molecule far away; of a step that only forms a bond, the energy it releases."""
    fast = load_umlip(args.calculator, device=args.device)
    fine = load_umlip(args.refine_calculator, device=args.device) \
        if args.refine_calculator else None
    bundle.potentials += [h.provenance for h in (fast, fine) if h]
    last, rows = (fine or fast).calculator, []
    for step in found if args.step == "all" else [args.step]:
        n = found[step]["surface_atoms"]
        row = dict(step=step, what=STEPS[step][0],
                   potential=args.refine_calculator or args.calculator)
        initial, final = found[step]["ends"]
        apart = separated(initial, initial, n, last)
        if step.endswith("adduct"):
            adduct = relax_to_minimum(final, last, settings=RELAX, verify=False, tag=step)
            bundle.structure(f"{step}_relaxed", adduct["atoms"])
            rows.append(dict(row, barrier_eV=None, over_separated_eV=None,
                             reaction_eV=adduct["energy_eV"] - apart, imaginary_modes=None,
                             reached=None, trusted=bool(adduct["trusted"]), joins=None))
            continue
        ends = [relax_to_minimum(e, fast.calculator, settings=RELAX, verify=False)["atoms"]
                for e in (initial, final)]
        path, imaginary, reached = saddle_of(step, ends, fast, fine, bundle)
        over = None if "adduct" in STEPS[step][0] else path["saddle"]["energy_eV"] - apart
        rows.append(dict(row, barrier_eV=path["initial_barrier_eV"], over_separated_eV=over,
                         reaction_eV=path["initial_barrier_eV"] - path["final_barrier_eV"],
                         imaginary_modes=imaginary, reached=reached,
                         trusted=bool(path["trusted"]),
                         joins=reached == "final and initial" and imaginary == 1))
        bundle.check(f"saddle.joins {step}", rows[-1]["joins"],
                     f"{STEPS[step][0]}: one imaginary mode, and downhill both ends")
    return rows


def draw_oxides(bundle: Bundle, rows: list) -> None:
    fig, (left, right) = panels(1, 2, (7.4, 3.4), width_ratios=(1.2, 1))
    said = [r for r in PUBLISHED if r[0].startswith("TMA")]
    y = np.arange(len(said))[::-1]
    left.barh(y, [b - a for _, a, b, _ in said], left=[a for _, a, b, _ in said], height=0.42,
              color=SERIES[0], label="published")
    for at, (_, a, b, _) in zip(y, said):
        left.annotate(f"{a:.2f} to {b:.2f}", (b, at), xytext=(4, 0), va="center",
                      textcoords="offset points", fontsize=7.5)
    for k, step in enumerate(("TMA_OH_methane", "H2O_AlMe_methane")):
        ours = [r["barrier_eV"] for r in rows if r["step"] == step]
        left.scatter(ours, [y[1] - 0.36] * len(ours), marker="oD"[k], s=30, color=SERIES[1 + k],
                     zorder=3, label=("computed, TMA + OH", "computed, H₂O + AlMe")[k] if ours else None)
        ours = [-r["reaction_eV"] for r in rows if r["step"] == step.replace("methane", "adduct")]
        left.scatter(ours, [y[0] - 0.36] * len(ours), marker="oD"[k], s=30, color=SERIES[1 + k],
                     zorder=3)
    left.set_yticks(y, [r[0].split(", ")[1].replace("CH4", "CH₄") for r in said])
    left.set(xlabel="energy, eV", title="Al(CH₃)₃ and H₂O on alumina", xlim=(0, 2.3),
             ylim=(-0.6, 2.6))
    left.tick_params(axis="y", length=0)
    groups = ("amine", "H2")
    series = [(None, {"amine": 0.38}, SERIES[0])]
    series += [(f"{p}, slab (C01)", {g: EARLIER[g][p] for g in groups}, c)
               for p, c in (("7net-nano", MUTED), ("7net-omni", SERIES[3]))]
    here = {g: r["barrier_eV"] for g in groups for r in rows if r["step"] == f"DIPAS_OH_{g}"}
    if here:
        series.append(("computed, cluster", here, SERIES[1]))
    for k, (label, values, color) in enumerate(series):
        x = [groups.index(g) + (k - (len(series) - 1) / 2) * 0.2 for g in values]
        bars = right.bar(x, list(values.values()), width=0.17, color=color, label=label)
        bar_values(right, bars, [f"{v:.2f}" for v in values.values()])
    right.set_xticks((0, 1), ("amine leaves", "H₂ leaves"))
    right.set(ylabel="barrier, eV", title="SiH₃-N(iPr)₂ on Si-OH")
    right.margins(y=0.12)
    handles, labels = left.get_legend_handles_labels()
    more = right.get_legend_handles_labels()
    fig.legend(handles + more[0], labels + more[1], loc="outside lower center", ncols=3)
    bundle.figure("fig1_oxide_steps", fig,
                  "Left: published ranges over both half reactions. Right: the two ways out of "
                  "the aminosilane; no published H2 barrier was found.")


def draw_silicon(bundle: Bundle, found: dict, rows: list) -> None:
    fig, (left, right) = panels(1, 2, (7.4, 3.4), width_ratios=(1.1, 1))
    items = [(n, (a + b) / 2, "published", (b - a) / 2) for n, a, b, _ in PUBLISHED
             if n.startswith("SiH4")]
    items += [(STEPS[r["step"]][0], r["over_separated_eV"], "computed, over surface + gas", 0.0)
              for r in rows if r["step"].startswith("Si")]
    y = np.arange(len(items))[::-1]
    for kind, color in (("published", SERIES[0]), ("computed, over surface + gas", SERIES[1])):
        at = [k for k, item in enumerate(items) if item[2] == kind]
        if not at:
            continue
        bars = left.barh(y[at], [items[k][1] for k in at], height=0.6, color=color, label=kind)
        bar_values(left, bars, [f"{items[k][1]:.2f}" for k in at], horizontal=True)
    left.axvline(0.0, color=INK, lw=0.8)
    left.set_yticks(y, [formula(n) for n, *_ in items])
    left.set(xlabel="barrier, eV", title="Silanes on Si(100)")
    left.tick_params(axis="y", length=0)
    left.margins(x=0.15)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=2)
    names = {"Si-H breaks": "Si-H breaks", "Si-Si forms": "Si-Si forms",
             "H-Si forms": "H-Si forms"}
    for k, (name, lengths) in enumerate(found["SiH4_one_dimer"]["lengths"].items()):
        right.plot(range(len(lengths)), lengths, "o-", color=SERIES[k], ms=4, lw=1.4,
                   label=names.get(name, name))
    right.set(xlabel="image", ylabel="length, Å", title="SiH₄ on one dimer: first images")
    right.legend(loc="best", fontsize=7)
    bundle.figure("fig2_silicon_steps", fig,
                  "Left: published barriers of SiH4 on Si(100), which disagree by more than "
                  "0.5 eV. Right: the bonds that change along the first images, before any "
                  "force.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv, options={
        "--stage": dict(choices=("build", "compute"), default="build",
                        help="structures only, or barriers too (default: %(default)s)"),
        "--calculator": dict(help="the fast potential, as srxnkit.atoms.load_umlip names it"),
        "--refine-calculator": dict(help="the accurate one; without it nothing is refined"),
        "--device": dict(default="auto", help="cpu, cuda, ... (default: %(default)s)"),
        "--step": dict(choices=(*STEPS, "all"), default="TMA_OH_methane")})
    if args.stage == "compute" and not args.calculator:
        raise SystemExit("--stage compute needs --calculator, sevennet:7net-nano for one")
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Deposition steps on oxides and Si(100)", args)
    found = built(bundle, args.quick)
    earlier = json.loads(COMPUTED.read_text(encoding="utf-8")) if COMPUTED.is_file() else []
    rows = computed(bundle, args, found) if args.stage == "compute" else earlier
    joined = [r for r in rows if r["joins"] is not False]
    by_step = {r["step"]: r["barrier_eV"] for r in joined}
    ways = [("7net-nano, slab (C01)", *(EARLIER[g]["7net-nano"] for g in ("amine", "H2"))),
            ("7net-omni, slab (C01)", *(EARLIER[g]["7net-omni"] for g in ("amine", "H2")))]
    if {"DIPAS_OH_amine", "DIPAS_OH_H2"} <= set(by_step):
        ways.append(("cluster", by_step["DIPAS_OH_amine"], by_step["DIPAS_OH_H2"]))
    for what, amine, hydrogen in ways:
        bundle.check(f"selectivity {what}", amine < hydrogen,
                     f"{what}: the amine leaves over the lower barrier",
                     value=hydrogen - amine, expected="> 0 eV")
    draw_oxides(bundle, joined)
    draw_silicon(bundle, found, joined)
    table = [dict(step=k, **{n: v for n, v in f.items()
                             if n not in ("lengths", "ends", "images")})
             for k, f in found.items()]
    published = [dict(quantity=n, low_eV=a, high_eV=b, source=s) for n, a, b, s in PUBLISHED]
    bundle.say("Steps built", markdown_table(table))
    bundle.say("Published energies", markdown_table(published),
               "The cluster and slab of a paper are not the ones here: compare trends.")
    if rows:
        origin = "" if args.stage == "compute" else \
            "Computed before with `--stage compute` and kept in `computed.json`; not run now."
        bundle.say("Computed barriers", markdown_table(rows), origin)
    bundle.say("Sources", cited("widjaja2002", "dipas2014", "huang2017", "kang2001", "lin2003",
                                "smardon2005"))
    return bundle.close(dict(steps=table, published=published, barriers=rows,
                             lengths={k: f["lengths"] for k, f in found.items()}), table)


if __name__ == "__main__":
    raise SystemExit(main())
