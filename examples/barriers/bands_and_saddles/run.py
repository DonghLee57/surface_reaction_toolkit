"""Bands, saddles and what proves them; first images from the bond graph.

    python examples/barriers/bands_and_saddles/run.py [--out DIR] [--quick]

A: a copper adatom hops and exchanges on Cu(100) and hops along the step of Cu(211), EMT.
B: the first images of a complex that turns, made three ways, on a potential made from
its bond graph.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc100, fcc211
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.mep import NEB
from ase.optimize import BFGS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import BAD, INK, MUTED, SERIES, bar_values, formula, panels
from matplotlib.lines import Line2D

from srxnkit.atoms import MinimumPathSettings, find_saddle, minimum_energy_path
from srxnkit.atoms.endpoints import match_endpoint
from srxnkit.graphs.bonds import bonded_neighbors, molecule_bonds
from srxnkit.numerics import rotation_about
from srxnkit.paths import NEBSettings, image_report, ligand_images, match_ligands

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
OPTIONS = MinimumPathSettings(settings=NEBSettings(n_images=5))
STARTS = ("straight", "IDPP", "graph")


# --- A: adatoms


def minimized(atoms):
    atoms.calc = EMT()
    BFGS(atoms, logfile=None).run(fmax=1e-3, steps=400)
    return atoms


def on_the_terrace(process: str, layers: int = 3) -> tuple:
    """``(initial, final, symmetric)`` on Cu(100).  The third is on the mirror plane
    between the two (hop), or has the two moving atoms as mirror images (exchange):
    forces keep the symmetry, so a plain minimizer ends at the saddle.  The lowest of the
    ``layers`` is held."""
    slab = fcc100("Cu", (3, 3, layers), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=[a.tag == layers for a in slab]))
    half = slab.cell[0, 0] / 6
    site = [a.index for a in slab if a.tag == 1][4]
    x, y, _ = slab.positions[site]

    def adatom(dx, dy, height=1.8):
        out = slab.copy()
        add_adsorbate(out, "Cu", height, position=(x + dx, y + dy))
        return out

    initial = adatom(half, half)
    if process == "hop":
        ends = initial, adatom(-half, half), adatom(0, half, 2.0)
    else:
        # the adatom takes the site, and the atom that was there goes on
        final = adatom(-half, -half)
        final.positions[[site, -1]] = final.positions[[-1, site]]
        both = adatom(0.8 * half, 0.8 * half, 1.2)
        both.positions[site] = [x - 0.8 * half, y - 0.8 * half, both.positions[-1, 2]]
        ends = initial, final, both
    return tuple(minimized(atoms) for atoms in ends)


def along_the_step() -> tuple:
    """The same for a hop at the foot of the step of Cu(211), one row spacing on."""
    slab = fcc211("Cu", (3, 3, 4), vacuum=6.0)
    z = slab.positions[:, 2]
    slab.set_constraint(FixAtoms(mask=z < np.median(z)))
    spacing = slab.cell[1, 1] / 3
    edge = slab.positions[int(np.argmax(z))]
    foot = slab.positions[np.isclose(z, np.unique(z.round(3))[-3], atol=1e-2)][0]
    middle = (edge + foot + [slab.cell[0, 0], 0.0, 0.0]) / 2

    def adatom(steps, lift=0.0):
        return minimized(slab + Atoms("Cu", [[
            middle[0] + 0.6, edge[1] + (0.5 + steps) * spacing,
            middle[2] + 0.75 * spacing + lift]]))
    return adatom(0), adatom(1), adatom(0.5, 0.4)


def adatom_paths(bundle: Bundle, quick: bool) -> list:
    """Each process: the band and its saddle, against the symmetric structure."""
    processes = [("Cu(100) hop", "cu100_hop", lambda: on_the_terrace("hop", 2 if quick else 3))]
    if not quick:
        processes += [("Cu(100) exchange", "cu100_exchange", lambda: on_the_terrace("exchange")),
                      ("Cu(211) step hop", "cu211_step_hop", along_the_step)]
    out = []
    for title, name, structures in processes:
        initial, final, symmetric = structures()
        start = initial.get_potential_energy()
        path = minimum_energy_path(initial, final, EMT(), options=OPTIONS, tag=name)
        expected = symmetric.get_potential_energy() - start
        barrier = path["initial_barrier_eV"]
        bundle.report.absorb(path["guards"], source=title)
        bundle.check(f"barrier.symmetric {title}", abs(barrier - expected) < 3e-3,
                     f"{title}: the barrier is that of the structure minimized with its "
                     "symmetry kept", value=barrier, expected=f"{expected:.4f} eV, within 3 meV")
        reached = [path["descent"][side]["reached"] for side in ("minus", "plus")]
        bundle.structure(f"{name}_initial", initial)
        bundle.structure(f"{name}_saddle", path["atoms"],
                         imaginary_meV=path["verification"]["imaginary_meV"][0])
        bundle.structure(f"{name}_final", final)
        bundle.structure("mep_band" if name == "cu100_hop" else f"mep_band_{name}",
                         path["images"])
        out.append(dict(title=title, path=path, barrier=barrier, expected=expected,
                        initial=initial, final=final, reached=reached))
    if quick:
        return out
    hop = out[0]
    middle = hop["initial"].copy()
    middle.positions = 0.55 * hop["initial"].positions + 0.45 * hop["final"].positions
    alone = find_saddle(middle, EMT(), method="dimer", initial=hop["initial"],
                        final=hop["final"],
                        direction=hop["final"].positions - hop["initial"].positions)
    hop["dimer"] = alone["initial_barrier_eV"]
    bundle.check("barrier.without_band", alone["trusted"]
                 and abs(hop["dimer"] - hop["barrier"]) < 3e-3,
                 "Cu(100) hop: a dimer search from a guess finds the same saddle",
                 value=hop["dimer"], expected=f"{hop['barrier']:.4f} eV, within 3 meV")
    return out


def draw_paths(bundle: Bundle, paths: list) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.6), width_ratios=(1.3, 1))
    for k, p in enumerate(paths):
        band = p["path"]["band"]
        s, zero = np.array(band["spline_coordinate_A"]), band["energies_eV"][0]
        energy = np.array(band["spline_energies_eV"]) - zero
        left.plot(s, energy, color=SERIES[k])
        left.plot(band["reaction_coordinate_A"], np.array(band["energies_eV"]) - zero,
                  ls="none", marker="o", markersize=4, color=SERIES[k])
        top = float(band["spline_max_coordinate_A"])
        left.plot(top, p["barrier"], marker="*", markersize=13, color=SERIES[k], zorder=5,
                  markeredgecolor="white")
        below = "211" in p["title"]              # under the curve of the terrace
        left.annotate(f"{p['barrier']:.3f} eV", (top, p["barrier"]), ha="center", fontsize=8,
                      xytext=(0, -9 if below else 8), textcoords="offset points",
                      va="top" if below else "bottom")
        ends = [p["path"]["descent"][side]["energy_eV"] - zero - (
            p["initial"].get_potential_energy() - zero) for side in ("minus", "plus")]
        left.plot([s[0], s[-1]], ends, ls="none", marker="o", markersize=9, zorder=6,
                  markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.1)
    highest = max(p["barrier"] for p in paths)
    left.set(ylim=(-0.07 * highest, 1.15 * highest), xlabel="distance along the band (Å)",
             ylabel="energy from the initial minimum (eV)", title="Bands and saddles")
    fig.legend(handles=[
        *(Line2D([], [], color=SERIES[k], label=formula(p["title"]))
          for k, p in enumerate(paths)),
        Line2D([], [], ls="none", marker="o", markersize=4, color=MUTED, label="image"),
        Line2D([], [], ls="none", marker="*", markersize=11, color=MUTED, label="saddle"),
        Line2D([], [], ls="none", marker="o", markersize=8, markerfacecolor="none",
               markeredgecolor=INK, label="where the descent from it ends")],
        loc="outside lower center", ncols=3 if len(paths) > 1 else 4)
    for k, p in enumerate(paths):
        check = p["path"]["verification"]
        row = len(paths) - 1 - k
        real = [e for e in check["mode_energies_meV"] if e > 0]
        right.vlines(real, row - 0.22, row + 0.22, color=MUTED, lw=0.9)
        for e in check["imaginary_meV"]:
            right.vlines(-e, row - 0.3, row + 0.3, color=BAD, lw=2.4)
            right.annotate(f"{e:.1f}i", (-e, row + 0.3), xytext=(0, 2), ha="center",
                           textcoords="offset points", fontsize=8)
    right.axvline(0, color=MUTED, lw=0.8)
    right.set_yticks(range(len(paths)), [formula(p["title"]) for p in paths[::-1]])
    right.text(-1, len(paths) - 0.38, "imaginary", ha="right", fontsize=7.5)
    right.text(1, len(paths) - 0.38, "real", fontsize=7.5)
    right.set(xlim=(-13, 38), ylim=(-0.6, len(paths) - 0.2), xlabel="mode energy (meV)",
              title="Modes at the saddle")
    right.tick_params(axis="y", length=0)
    bundle.figure("fig1_mep_and_modes", fig,
                  "Left: bands of a copper adatom, the refined saddles, and the minima reached by "
                  "going down from them to both sides. Right: the vibrational modes at each "
                  "saddle; exactly one is imaginary (red).")


# --- B: first images


def tetramethyl_titanium() -> Atoms:
    """Ti(CH3)4, tetrahedral: Ti, then C, H, H, H four times."""
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
    x = [np.zeros(3)]
    for u in corners:
        side = np.cross(u, [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)
        x.append(2.1 * u)
        x += [2.1 * u + 0.36 * u + 1.03 * (rotation_about(u, a) @ side)
              for a in 2 * np.pi * np.arange(3) / 3]
    return Atoms("Ti" + "CH3" * 4, x)


def potential_of_the_graph(x, bonds):
    """The energy of positions: a Morse well 4 eV deep for each bond, a spring between
    atoms two bonds apart, a wall between the others; zero at ``x``."""
    near = bonded_neighbors(range(len(x)), bonds)
    bonded = {tuple(sorted(b)) for b in bonds}
    angle = {(i, j) for c in near for i in near[c] for j in near[c] if i < j} - bonded
    i, j = np.triu_indices(len(x), 1)
    pairs = list(zip(i.tolist(), j.tolist()))
    r0 = np.linalg.norm(x[j] - x[i], axis=1)
    bond, bend = (np.array([p in some for p in pairs]) for some in (bonded, angle))
    reach = np.minimum(r0, 2.4)

    def energy(y):
        r = np.linalg.norm(y[j] - y[i], axis=1)
        well = 4.0 * (1 - np.exp(-2.0 * (r - r0))) ** 2
        wall = 5.0 * np.minimum(r - reach, 0.0) ** 2
        return float(np.where(bond, well, np.where(bend, 1.5 * (r - r0) ** 2, wall)).sum())
    return energy


def turned(x, rows, center, axis, degrees):
    out = x.copy()
    out[rows] = (x[rows] - center) @ rotation_about(
        np.asarray(axis, float), np.deg2rad(degrees)).T + center
    return out


def complex_cases(bundle: Bundle, quick: bool) -> tuple:
    """``(molecule, [(title, file name, final positions)])``, all numbered alike."""
    molecule = tetramethyl_titanium()
    x, symbols = molecule.positions, molecule.get_chemical_symbols()
    bonds = molecule_bonds(molecule)
    whole = turned(x, slice(None), x[0], (1, 2, 0.5), 150)
    methyls = x.copy()
    for c, degrees in ((1, 120), (5, -120)):
        methyls = turned(methyls, [c + 1, c + 2, c + 3], methyls[c], methyls[c] - x[0], degrees)
    cases = [("whole complex\nturned by 150°", "complex_turned", whole),
             ("two methyls\nturned by 120°", "methyls_turned", methyls)]
    if not quick:
        swapped = x.copy()
        swapped[1:5], swapped[5:9] = x[5:9], x[1:5]
        order, _ = match_ligands(x, swapped, symbols, bonds, bonds, exchange_ligands=False)
        cases.append(("two methyls\nexchanged", "methyls_exchanged", swapped[order]))

    # listed in another order, as from another program, and turned
    listed = [0, 9, 3, 11, 6, 1, 10, 4, 15, 13, 2, 12, 7, 5, 8, 14, 16]
    other = Atoms(molecule.symbols, turned(x, slice(None), x[0], (1, 2, 0.5), 100)[listed])
    matched, record = match_endpoint(molecule, other, range(len(x)))
    i, j = np.array(sorted(bonds)).T
    as_listed = np.linalg.norm(other.positions[j] - other.positions[i], axis=1)
    before = float((as_listed / np.linalg.norm(x[j] - x[i], axis=1)).max())
    after = image_report(ligand_images(x, matched.positions, symbols, bonds), symbols, bonds)
    bundle.check("numbering.keeps_bonds", set(molecule_bonds(matched)) == set(bonds)
                 and after.sound(),
                 "a complex listed in another order is numbered so that no bond changes",
                 value=after.stretch, expected="no bond longer than at the ends by 25 %")
    numbering = dict(as_listed_longest_bond_ratio=before,
                     matched_longest_bond_ratio=after.stretch,
                     path_price_A=record.get("path_price"))
    return molecule, cases, numbering


def first_images(x, y, symbols, bonds, how: str, n: int = 7) -> np.ndarray:
    if how == "graph":
        return ligand_images(x, y, symbols, bonds, n_images=n)
    straight = x + np.linspace(0, 1, n + 2)[:, None, None] * (y - x)
    if how == "straight":
        return straight
    images = [Atoms(symbols, z) for z in straight]
    with np.errstate(all="ignore"):              # not finite where two atoms coincide
        NEB(images, method="improvedtangent").interpolate("idpp")
    return np.array([image.positions for image in images])


def compared_starts(bundle: Bundle, molecule, cases) -> list:
    x, symbols = molecule.positions, molecule.get_chemical_symbols()
    bonds, rows = molecule_bonds(molecule), []
    energy = potential_of_the_graph(x, bonds)
    for title, name, y in cases:
        for how in STARTS:
            images = first_images(x, y, symbols, bonds, how)
            report = image_report(images, symbols, bonds)
            row = dict(case=title.replace("\n", " "), start=how, finite=report.finite,
                       sound=report.sound(), longest_bond_ratio=None, shortest_bond_ratio=None,
                       closest_contact_ratio=None, highest_energy_eV=None)
            if report.finite:
                row.update(longest_bond_ratio=report.stretch, shortest_bond_ratio=report.squeeze,
                           closest_contact_ratio=report.contact,
                           highest_energy_eV=max(map(energy, images)))
                bundle.structure(f"start_{name}_{how.lower()}",
                                 [Atoms(symbols, z, info=dict(energy_eV=energy(z)))
                                  for z in images])
            rows.append(row)
        bundle.check(f"start.sound {name}", rows[-1]["sound"],
                     f"{row['case']}: the images from the graph tear and crush no bond",
                     value=rows[-1]["shortest_bond_ratio"], expected="above 0.75")
    return rows


def draw_starts(bundle: Bundle, rows: list, cases) -> None:
    fig, axes = panels(1, 3, (7.2, 3.4), sharey=True)
    measures = [("shortest_bond_ratio", "Shortest a bond gets", "of its length at the ends", "{:.2f}"),
                ("closest_contact_ratio", "Closest contact", "of the distance to keep", "{:.2f}"),
                ("highest_energy_eV", "Highest image", "energy (eV)", "{:.1f}")]
    places = -np.arange(len(cases))
    for ax, (key, title, unit, form) in zip(axes, measures):
        for k, how in enumerate(STARTS):
            values = [r[key] for r in rows if r["start"] == how]
            bars = ax.barh(places - 0.27 * (k - 1), [v or 0.0 for v in values], height=0.24,
                           color=SERIES[k], label=how)
            bar_values(ax, bars, ["none" if v is None else form.format(v) for v in values],
                       horizontal=True)
        ax.set_yticks(places, [title for title, _, _ in cases])
        ax.set(title=title, xlabel=unit)
        ax.margins(x=0.3)
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3,
               title="first images", title_fontsize=8)
    bundle.figure("fig2_band_start_comparison", fig,
                  "First images of Ti(CH3)4 between two placements, before any band is run. "
                  "'none': two atoms fall on one point of the straight line that IDPP starts "
                  "from, and it has no finite images.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    # the general check of a minimum, loud on the one imaginary mode a saddle must have
    logging.getLogger("srxnkit").setLevel(logging.CRITICAL)
    bundle = Bundle(NAME, "Bands, saddles, their evidence, and first images", args)
    paths = adatom_paths(bundle, args.quick)
    molecule, cases, numbering = complex_cases(bundle, args.quick)
    rows = compared_starts(bundle, molecule, cases)
    draw_paths(bundle, paths)
    draw_starts(bundle, rows, cases)

    evidence = [dict(
        process=p["title"], barrier_eV=p["barrier"], symmetric_structure_eV=p["expected"],
        imaginary_modes=len(p["path"]["verification"]["imaginary_meV"]),
        imaginary_meV=p["path"]["verification"]["imaginary_meV"][0],
        descends_to=" and ".join(map(str, p["reached"])),
        force_calls=p["path"]["band"]["force_calls"]) for p in paths]
    bundle.say("Barriers and their evidence", markdown_table(evidence),
               "" if args.quick else "A dimer search of the Cu(100) hop without a band: "
               f"{paths[0]['dimer']:.3f} eV.")
    bundle.say("First images", markdown_table(rows),
               "Ratios are to the lengths at the two ends, and for contacts to the distance two "
               "atoms not bonded should keep.")
    bundle.say("Numbering", (
        "The complex listed in another order and turned by 100°: joined as listed, a bond "
        f"grows to {numbering['as_listed_longest_bond_ratio']:.1f} times its length; numbered "
        f"by `match_endpoint`, to {numbering['matched_longest_bond_ratio']:.2f}."))
    return bundle.close(dict(
        paths=[dict(e, descent={side: p["path"]["descent"][side]["reached"]
                                for side in ("minus", "plus")},
                    mode_energies_meV=p["path"]["verification"]["mode_energies_meV"],
                    band_coordinate_A=p["path"]["band"]["reaction_coordinate_A"],
                    band_energies_eV=p["path"]["band"]["energies_eV"],
                    library_verdicts=[dict(id=v["id"], severity=v["severity"])
                                      for v in p["path"]["guards"]["verdicts"]])
               for e, p in zip(evidence, paths)],
        dimer_without_band_eV=paths[0].get("dimer"), first_images=rows, numbering=numbering), rows)


if __name__ == "__main__":
    raise SystemExit(main())
