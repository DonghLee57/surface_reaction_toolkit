"""Dissociation of H2, CH4 and N2 on metals against the SBH17 barriers.

    python examples/literature/metal_surface_barriers/run.py [--out DIR] [--quick]
    python examples/literature/metal_surface_barriers/run.py --stage compute \\
        --calculator sevennet:7net-omni --system H2_Cu111

The first stage builds the surfaces, the ends, the published saddle and first images, no
energy.  The second finds the saddle with a potential the user has installed.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, hcp0001
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.literature import cited
from _common.plotting import INK, MUTED, SERIES, bar_values, formula, panels

from srxnkit.atoms import (
    load_umlip,
    minimum_energy_path,
    modes_from_calculator,
    refine_barrier_with_calculator,
    relax_to_minimum,
)
from srxnkit.atoms.band_start import band_start_images, start_report
from srxnkit.geometry.state_structures import placement_verdict
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.paths import NEBSettings
from srxnkit.reactions import NetworkState
from srxnkit.saddles import EigenvectorFollowingSettings, FollowingSettings
from srxnkit.validation.transition_checks import band_start_sound

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
#: table 2 of the paper: barrier in eV, and whether it is a fitted functional's (SRP-DFT)
#: or a value from experiments
SBH17 = (
    ("H2 + Cu(111)", 0.628, True), ("H2 + Cu(100)", 0.740, True), ("H2 + Cu(110)", 0.789, True),
    ("H2 + Pt(111)", -0.008, True), ("H2 + Pt(211)", -0.083, True),
    ("H2 + Ru(0001)", 0.004, True), ("H2 + Ni(111)", 0.024, True),
    ("H2 + Ag(111)", 1.082, True), ("N2 + Ru(0001)", 1.840, True),
    ("N2 + Ru(10-10)", 0.40, False), ("CH4 + Ni(111)", 1.015, True),
    ("CH4 + Ni(100)", 0.76, False), ("CH4 + Ni(211)", 0.699, True),
    ("CH4 + Pt(111)", 0.815, True), ("CH4 + Pt(211)", 0.559, True),
    ("CH4 + Ir(111)", 0.836, True), ("CH4 + Ru(0001)", 0.80, False))
#: molecule, metal, lattice, layers and cell; the saddle of table 2: site, length of the bond
#: that breaks and height of the molecule in A, angle of that bond to the normal in degrees
SYSTEMS = {
    "H2_Cu111": dict(molecule="H2", metal="Cu", a=3.61, size=(2, 2, 4), row="H2 + Cu(111)",
                     site="bridge", bond=1.03, height=1.16, angle=90.0),
    "CH4_Pt111": dict(molecule="CH4", metal="Pt", a=3.92, size=(3, 3, 4), row="CH4 + Pt(111)",
                      site="top", bond=1.56, height=2.28, angle=133.4),
    "CH4_Ni111": dict(molecule="CH4", metal="Ni", a=3.52, size=(3, 3, 4), row="CH4 + Ni(111)",
                      site="top", bond=1.606, height=2.176, angle=135.7),
    "N2_Ru0001": dict(molecule="N2", metal="Ru", a=2.70, c=4.28, size=(2, 2, 4),
                      row="N2 + Ru(0001)", site="bridge", bond=1.741, height=1.318,
                      angle=84.0, apart=1.0)}
REFERENCE = {row: barrier for row, barrier, _ in SBH17}
#: how high over the surface atoms the pieces are put, A
HEIGHT_A = {"H": 0.95, "N": 1.15, "C": 2.05}
GAS_LENGTH_A = {"H2": 0.741, "N2": 1.098, "CH4": 1.087}
START_A, IMAGES, FAR_A = 3.2, 7, 6.0
COMPUTED = Path(__file__).resolve().parent / "computed.json"
RELAX = FollowingSettings(fmax=0.02)
FOLLOW = EigenvectorFollowingSettings(fmax=0.02)


def surface(system: dict, a: float, c: float | None = None) -> Atoms:
    """The clean slab, periodic, every atom held."""
    if "c" in system:
        slab = hcp0001(system["metal"], system["size"], a=a, c=c or system["c"], vacuum=9.0)
    else:
        slab = fcc111(system["metal"], system["size"], a=a, vacuum=9.0)
    slab.pbc = True
    slab.set_constraint(FixAtoms(range(len(slab))))
    return slab


def frame(slab: Atoms) -> tuple:
    """``(top, along, across, near)``: an atom of the surface, the unit vector to a neighbor
    in the plane, the one across that goes to a hollow, and the distance of neighbors."""
    x = slab.positions
    highest = np.flatnonzero(x[:, 2] > x[:, 2].max() - 0.1)
    top = int(highest[0])
    vectors = slab.get_distances(top, highest, mic=True, vector=True)
    lengths = np.linalg.norm(vectors, axis=1)
    k = int(np.argmin(np.where(lengths > 0.1, lengths, np.inf)))
    along = vectors[k] / lengths[k]
    return top, along, np.cross([0.0, 0.0, 1.0], along), float(lengths[k])


def methyl(axis: np.ndarray, side: np.ndarray, length: float = 1.09) -> np.ndarray:
    """Three hydrogens about a carbon at the origin, bent toward ``axis`` by 110 degrees
    from the other direction; the first over ``side``."""
    side = side - axis * (side @ axis)
    side = side / np.linalg.norm(side)
    third = np.cross(axis, side)
    tilt = np.radians(70.0)
    return length * np.array([
        np.cos(tilt) * axis + np.sin(tilt) * (np.cos(t) * side + np.sin(t) * third)
        for t in np.radians([0.0, 120.0, 240.0])])


def with_molecule(slab: Atoms, symbols: str, positions: np.ndarray) -> Atoms:
    out = slab + Atoms(symbols, positions)
    out.set_constraint(FixAtoms(range(len(slab))))
    return out


def states(system: dict, slab: Atoms) -> tuple:
    """``(reactant, saddle, product, metal bonds)``: the molecule over the surface, the
    published saddle, and its pieces on the sites next to it."""
    top, along, across, near = frame(slab)
    up = np.array([0.0, 0.0, 1.0])
    origin, hollow = slab.positions[top], near / np.sqrt(3.0)
    if system["molecule"] in ("H2", "N2"):
        symbol = system["molecule"][0]
        middle, angle = origin + 0.5 * near * along, np.radians(system["angle"])
        half = np.cos(angle) * up + np.sin(angle) * across
        gas, there = GAS_LENGTH_A[system["molecule"]], system["bond"]
        reactant = [middle + START_A * up + s * 0.5 * gas * across for s in (1, -1)]
        saddle = [middle + system["height"] * up + s * 0.5 * there * half for s in (1, -1)]
        product = [middle + HEIGHT_A[symbol] * up + s * 0.5 * hollow * across for s in (1, -1)]
        # the hollows of one bridge are 1.6 A apart, a bond for two nitrogens: the next one
        product[1] = product[1] + system.get("apart", 0.0) * near * along
        return *(with_molecule(slab, symbol * 2, np.array(x))
                 for x in (reactant, saddle, product)), {0: 3, 1: 3}
    angle = np.radians(system["angle"])
    gas = GAS_LENGTH_A["CH4"]
    down = np.cos(angle) * up + np.sin(angle) * across       # the bond that breaks
    lean = up * np.cos(np.radians(12.0)) - across * np.sin(np.radians(12.0))
    start = origin + (START_A + 0.4) * up
    reactant = np.vstack([start, start + methyl(-down, -across, gas), start + gas * down])
    carbon = origin + system["height"] * up
    saddle = np.vstack([carbon, carbon + methyl(lean, -across), carbon + system["bond"] * down])
    carbon = origin + HEIGHT_A["C"] * up
    # the hollow behind the bridge across: it shares no atom with the methyl
    far = origin + 2.0 * hollow * across + HEIGHT_A["H"] * up
    product = np.vstack([carbon, carbon + methyl(up, -across), far])
    return *(with_molecule(slab, "CH4", x) for x in (reactant, saddle, product)), {0: 1, 4: 3}


def wanted_bonds(slab: Atoms, product: Atoms, holds: dict) -> NetworkState:
    """The product as it should be: each piece on that many of the nearest metal atoms, the
    hydrogens of a methyl on its carbon."""
    n = len(slab)
    bonds = list(molecule_bonds(slab))
    for piece, count in holds.items():
        distances = product.get_distances(n + piece, range(n), mic=True)
        bonds += [(int(m), n + piece) for m in np.argsort(distances)[:count]]
    if 4 in holds:
        bonds += [(n, n + k) for k in (1, 2, 3)]
    return NetworkState.from_graph(dict(enumerate(product.get_chemical_symbols())), bonds)


def shape(system: dict, atoms: Atoms, n: int) -> dict:
    """The broken bond and the height of the molecule: of its middle, or of its carbon."""
    x, high = atoms.positions, atoms.positions[:n, 2].max()
    pair = (n, n + 1) if system["molecule"] != "CH4" else (n, n + 4)
    vector = atoms.get_distance(*pair, mic=True, vector=True)
    length = float(np.linalg.norm(vector))
    height = x[n, 2] if system["molecule"] == "CH4" else 0.5 * (x[pair[0], 2] + x[pair[1], 2])
    angle = float(np.degrees(np.arccos(vector[2] / length)))
    return dict(bond_A=length, height_A=float(height - high),
                angle_deg=angle if system["molecule"] == "CH4" else 90 - abs(90 - angle))


def downhill(system: dict, folder: Path, name: str, n: int) -> str:
    """Whether the bond is whole or broken where the two descents of a saddle end."""
    gas, said = GAS_LENGTH_A[system["molecule"]], []
    for file in sorted(folder.glob(f"{name}_descent_*.extxyz")):
        length = shape(system, read(file), n)["bond_A"] / gas
        said.append("whole" if length < 1.15 else "broken" if length > 1.5 else "between")
    return " and ".join(sorted(said))


def built(bundle: Bundle) -> dict:
    """The structures of each system, their bonds, and first images between them."""
    found = {}
    for name, system in SYSTEMS.items():
        slab = surface(system, system["a"])
        n = len(slab)
        reactant, saddle, product, holds = states(system, slab)
        said = shape(system, saddle, n)
        same = (abs(said["bond_A"] - system["bond"]) < 1e-6
                and abs(said["height_A"] - system["height"]) < 1e-6)
        bundle.check(f"saddle.as_published {name}", same,
                     f"{system['row']}: the saddle is built with its published lengths",
                     value=said["bond_A"], expected=f"{system['bond']} A")
        placed = placement_verdict(product, list(range(len(product))),
                                   wanted_bonds(slab, product, holds), frozenset(range(n)),
                                   frozenset(range(n)), allow_metal_surface_bonds=True)
        bundle.check(f"product.bonds {name}", placed.ok,
                     f"{system['row']}: the pieces are bonded to their sites and to nothing "
                     "else")
        images, record = band_start_images(reactant, product, IMAGES, range(n, len(product)))
        report = start_report(images)
        bundle.check(f"band_start.sound {name}", record["verdict"].ok,
                     f"{system['row']}: first images without torn bonds or clashes",
                     value=report.closest, expected=">= 0.5 of the covalent radii")
        through = start_report([reactant, saddle, product])
        bundle.check(f"saddle.sound {name}", band_start_sound(through, "ts", name).ok,
                     f"{system['row']}: the published saddle fits between the ends",
                     value=through.closest, expected=">= 0.5 of the covalent radii")
        shapes = [shape(system, a, n) for a in images]
        lengths = [s["bond_A"] for s in shapes]
        at = float(np.interp(system["bond"], lengths, [s["height_A"] for s in shapes]))
        bundle.structure(f"{name}_ends", [reactant, saddle, product], system=system["row"])
        bundle.structure(f"{name}_first_images", images, system=system["row"])
        found[name] = dict(
            system=system["row"], site=system["site"], sbh17_eV=REFERENCE[system["row"]],
            published_bond_A=system["bond"], published_height_A=system["height"],
            published_angle_deg=system["angle"], first_images_height_A=at,
            closest=report.closest, start=record.get("start", None))
    return found


def lattice(system: dict, calculator) -> tuple:
    """``(a, c)`` of the crystal with the potential's own forces and stresses."""
    kind = dict(crystalstructure="hcp", a=system["a"], c=system["c"]) if "c" in system \
        else dict(crystalstructure="fcc", a=system["a"])
    crystal = bulk(system["metal"], **kind)
    crystal.calc = calculator
    BFGS(FrechetCellFilter(crystal), logfile=None).run(fmax=0.005, steps=100)
    a = float(crystal.cell.lengths()[0])
    return (a, float(crystal.cell.lengths()[2])) if "c" in system else (a * np.sqrt(2.0), None)


def relaxed_surface(system: dict, calculator) -> tuple:
    """The slab at the potential's lattice, its two upper layers relaxed, then held: the
    published saddles are of surfaces that do not answer to the molecule."""
    a, c = lattice(system, calculator)
    slab = surface(system, a, c)
    x = slab.positions[:, 2]
    slab.set_constraint(FixAtoms(np.flatnonzero(x < 0.5 * (x.min() + x.max()))))
    slab.calc = calculator
    BFGS(slab, logfile=None).run(fmax=0.01, steps=100)
    out = slab.copy()
    out.set_constraint(FixAtoms(range(len(out))))
    return out, a


def far_away(reactant: Atoms, n: int, calculator) -> float:
    """The energy with the molecule in the middle of the vacuum, relaxed there."""
    away = reactant.copy()
    away.set_constraint()
    away.positions[n:, 2] += FAR_A - START_A
    away.set_constraint(FixAtoms(range(n)))
    away.calc = calculator
    BFGS(away, logfile=None).run(fmax=0.02, steps=30)
    return float(away.get_potential_energy())


def computed(bundle: Bundle, args) -> list:
    """The saddle of each system asked for, its modes and what is downhill of it."""
    fast = load_umlip(args.calculator, device=args.device)
    fine = load_umlip(args.refine_calculator, device=args.device) \
        if args.refine_calculator else None
    bundle.potentials += [h.provenance for h in (fast, fine) if h]
    last, rows = fine or fast, []
    for name in SYSTEMS if args.system == "all" else [args.system]:
        system = SYSTEMS[name]
        slab, a = relaxed_surface(system, last.calculator)
        n = len(slab)
        reactant, _, product, _ = states(system, slab)
        ends = [relax_to_minimum(e, fast.calculator, settings=RELAX, verify=False)["atoms"]
                for e in (reactant, product)]
        kept = bundle.path("structures/descents")
        path = minimum_energy_path(
            *ends, fast.calculator, settings=NEBSettings(n_images=IMAGES, fmax=0.05,
                                                         max_steps=400),
            refine="eigenvector", refine_settings=FOLLOW, identity="bond_graph",
            relabel=False, tag=name, workdir=None if fine else kept)
        if fine:
            path = refine_barrier_with_calculator(path, fine, fast_calculator=fast,
                                                  identity="bond_graph", settings=FOLLOW,
                                                  relax_settings=RELAX, tag=name, workdir=kept)
        saddle = path["atoms"]
        modes = modes_from_calculator(saddle.copy(), last.calculator, active=range(n, len(saddle)),
                                      expected_order=1)
        energy = float(path["saddle"]["energy_eV"])
        bundle.report.absorb(path["guards"], source=name)
        bundle.structure(f"{name}_saddle", path["images"] if fine else [*path["images"], saddle])
        reached = sorted(str(s.get("reached")) for s in (path["descent"] or {}).values())
        rows.append(dict(
            name=name, system=system["row"], potential=args.refine_calculator or args.calculator,
            lattice_A=a, barrier_eV=energy - far_away(reactant, n, last.calculator),
            from_physisorbed_eV=path["initial_barrier_eV"],
            sbh17_eV=REFERENCE[system["row"]], **shape(system, saddle, n),
            imaginary_modes=int(np.count_nonzero(modes["modes"].imaginary_energies_eV > 1e-3)),
            reached=" and ".join(reached), downhill=downhill(system, kept, name, n),
            trusted=bool(path["trusted"])))
        row = rows[-1]
        row["difference_eV"] = row["barrier_eV"] - row["sbh17_eV"]
        row["breaks_bond"] = row["downhill"] == "broken and whole" and row["imaginary_modes"] == 1
        bundle.check(f"saddle.breaks_bond {name}", row["breaks_bond"],
                     f"{system['row']}: one imaginary mode; downhill, the bond is whole on "
                     "one side and broken on the other")
    return rows


def draw_barriers(bundle: Bundle, rows: list) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 4.4), width_ratios=(1.5, 1))
    y = np.arange(len(SBH17))[::-1]
    values = [v for _, v, _ in SBH17]
    bars = left.barh(y, values, height=0.6, color=[SERIES[0] if s else MUTED
                                                   for *_, s in SBH17])
    bar_values(left, bars, [f"{v:g}" for v in values], horizontal=True)
    left.set_yticks(y, [formula(n).replace("₁₁₁", "111") for n, *_ in SBH17], fontsize=7.5)
    left.set(xlabel="barrier, eV", title="The 17 barriers of SBH17", xlim=(-0.15, 2.1))
    left.tick_params(axis="y", length=0)
    for k, (color, said) in enumerate(((SERIES[0], "fitted functional"),
                                       (MUTED, "from experiments"))):
        left.scatter([], [], marker="s", color=color, label=said, zorder=k)
    right.plot([0.2, 2.1], [0.2, 2.1], color=MUTED, lw=0.9)
    right.fill_between([0.2, 2.1], [0.157, 2.057], [0.243, 2.143], color=MUTED, alpha=0.25, lw=0,
                       label="1 kcal/mol")
    for row in rows:
        right.scatter(row["sbh17_eV"], row["barrier_eV"], s=42, color=SERIES[1], zorder=3,
                      edgecolor="white")
        right.annotate(formula(row["system"].replace(" + ", "/")),
                       (row["sbh17_eV"], row["barrier_eV"]),
                       xytext=(8, -9) if row["sbh17_eV"] < 1.5 else (0, -15),
                       ha="left" if row["sbh17_eV"] < 1.5 else "center",
                       textcoords="offset points", fontsize=7.5)
    right.scatter([], [], s=42, color=SERIES[1],
                  label=rows[0]["potential"].split(":")[-1] if rows else "not computed")
    right.set(xlabel="SBH17, eV", ylabel="srxnkit with a potential, eV", xlim=(0.2, 2.1),
              ylim=(0.2, 2.1), aspect="equal", title="Computed")
    handles = [*left.get_legend_handles_labels()[0], *right.get_legend_handles_labels()[0]]
    labels = [*left.get_legend_handles_labels()[1], *right.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    bundle.figure("fig1_sbh17_barriers", fig,
                  "Left: the published reference barriers. Right: barriers found with a machine "
                  "learned potential beside them; the band is the accuracy claimed for SBH17.")


def draw_saddles(bundle: Bundle, found: dict, rows: list) -> None:
    fig, axes = panels(1, 2, (7.2, 3.1))
    by_name = {r["name"]: r for r in rows}
    y = np.arange(len(found))[::-1]
    for ax, key, title in zip(axes, ("bond", "height"), ("Length of the breaking bond",
                                                         "Height over the surface atoms")):
        said = [f[f"published_{key}_A"] for f in found.values()]
        bars = ax.barh(y + 0.19, said, height=0.34, color=SERIES[0], label="SBH17")
        bar_values(ax, bars, [f"{v:.2f}" for v in said], horizontal=True)
        ours = [by_name[n][f"{key}_A"] if n in by_name else 0.0 for n in found]
        bars = ax.barh(y - 0.19, ours, height=0.34, color=SERIES[1],
                       label="computed with a potential")
        bar_values(ax, bars, [f"{v:.2f}" if v else "not computed" for v in ours],
                   horizontal=True)
        ax.set_yticks(y, [formula(f["system"].replace(" + ", "/")) for f in found.values()]
                      if key == "bond" else [""] * len(found))
        ax.set(title=title, xlabel="Å")
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.margins(x=0.14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=2)
    bundle.figure("fig2_saddle_geometry", fig,
                  "The saddles: published, and found with a machine learned potential.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv, options={
        "--stage": dict(choices=("build", "compute"), default="build",
                        help="structures only, or barriers too (default: %(default)s)"),
        "--calculator": dict(help="the potential, as srxnkit.atoms.load_umlip names it"),
        "--refine-calculator": dict(help="an accurate one for the saddle found with the first"),
        "--device": dict(default="auto", help="cpu, cuda, ... (default: %(default)s)"),
        "--system": dict(choices=(*SYSTEMS, "all"), default="H2_Cu111")})
    if args.stage == "compute" and not args.calculator:
        raise SystemExit("--stage compute needs --calculator, sevennet:7net-omni for one")
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Dissociation on metals beside SBH17", args)
    found = built(bundle)
    earlier = json.loads(COMPUTED.read_text(encoding="utf-8")) if COMPUTED.is_file() else []
    rows = computed(bundle, args) if args.stage == "compute" else earlier
    joined = [r for r in rows if r["breaks_bond"]]
    draw_barriers(bundle, joined)
    draw_saddles(bundle, found, joined)
    table = list(found.values())
    bundle.say("Published saddles", markdown_table(table),
               "`first_images_height_A`: how high the molecule is in the first images, before "
               "any force, where the bond is as long as in the published saddle. For "
               "H2 + Cu(111) table 2 of the paper has 0.628 eV and its text 0.636.")
    if rows:
        origin = "" if args.stage == "compute" else \
            "Computed before with `--stage compute` and kept in `computed.json`; not run now."
        bundle.say("Computed barriers", markdown_table(rows), origin)
    bundle.say("Sources", cited("tchakoua2023", "sharada2017"))
    return bundle.close(dict(saddles=found, barriers=rows, sbh17=[
        dict(system=n, barrier_eV=v, fitted_functional=s) for n, v, s in SBH17]), table)


if __name__ == "__main__":
    raise SystemExit(main())
