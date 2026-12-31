"""Buried volumes of known ligands, and the room of silanes whole and as fragments.

    python examples/literature/buried_volumes/run.py [--out DIR] [--quick]

No energy is computed: ``ligands.extxyz`` holds the structures and ``make_ligands.py`` says
how they were made.  ``README.md`` says where every expected value comes from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.literature import cited
from _common.plotting import MUTED, SERIES, bar_values, formula, panels

from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.graphs.contacts import CONTACT_SCALE, contact_radius
from srxnkit.surfaces import (
    adsorption_footprint,
    buried_volume,
    pairwise_exclusion_radius,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
STRUCTURES = Path(__file__).resolve().parent / "ligands.extxyz"
#: of the published numbers: sphere in A, factor of the radii of Bondi, no hydrogen
SPHERE_A, WIDENED = 3.5, 1.17
#: percent buried of [AuCl(L)] by the distance of the metal from the donor, in A
PUBLISHED = {
    "PMe3": {2.00: 27.3, 2.28: 23.3}, "PEt3": {2.00: 31.7, 2.28: 27.1},
    "PPh3": {2.00: 34.8, 2.28: 29.9}, "PtBu3": {2.00: 43.9, 2.28: 38.1},
    "IMes": {2.00: 36.5}, "IPr": {2.00: 45.4}}
PHOSPHINES, CARBENES = ("PH3", "PMe3", "PEt3", "PPh3", "PtBu3"), ("IMes", "IPr")
DISTANCES_A = (2.00, 2.28)
#: how far apart the published numbers of one ligand are when its structure is another, +-:
#: the wider of the two the review gives, for IPr
PRECISION = 1.4
SILANES = {"DMATMS": "SiMe3", "HMDS": "SiMe3", "DIPAS": "SiH3"}
#: N of a silane on its way in over Si of a bound silyl: 2.8 A for O-H...N less 1.65 for Si-O
HIGHER_A = 1.15
TILT_DEG = 15.0


def lens_percent(distance: float, radius: float, sphere: float) -> float:
    """What a sphere of ``radius`` at ``distance`` fills of ``sphere``: two spherical caps."""
    volume = (np.pi * (sphere + radius - distance)**2 / (12.0 * distance)
              * (distance**2 + 2.0 * distance * (radius + sphere) - 3.0 * (radius - sphere)**2))
    return float(100.0 * volume / (4.0 / 3.0 * np.pi * sphere**3))


def buried(atoms: Atoms, distance: float, spacing: float) -> tuple:
    """``(percent, quarters)`` with the metal put at ``distance`` on its line to the donor."""
    symbols = np.array(atoms.get_chemical_symbols())
    metal = int(np.flatnonzero(symbols == "Au")[0])
    bonds = molecule_bonds(atoms)
    donor = next(j for b in bonds if metal in b for j in b if symbols[j] in ("P", "C"))
    x = atoms.positions
    out = x[metal] - x[donor]
    out = out / np.linalg.norm(out)
    side = next(j for b in sorted(bonds) if donor in b for j in b if j not in (donor, metal))
    result = buried_volume(
        atoms, x[donor] + distance * out, radius_A=SPHERE_A, contact_scale=WIDENED,
        exclude=np.flatnonzero(np.isin(symbols, ("H", "Au", "Cl"))), grid_spacing_A=spacing,
        z_axis=out, x_axis=x[side] - x[donor])
    return result.percent_buried, result.quadrants


def ligands(bundle: Bundle, structures: dict, spacing: float) -> tuple:
    """Buried volumes of the lowest conformers beside the published ones, and of the others."""
    rows, others = [], []
    for name in (*PHOSPHINES, *CARBENES):
        for k, atoms in enumerate(structures[name]):
            for distance in DISTANCES_A:
                percent, quarters = buried(atoms, distance, spacing)
                others.append(dict(ligand=name, conformer=k, distance_A=distance,
                                   above_lowest_eV=atoms.info["above_lowest_eV"],
                                   percent_buried=percent))
                if k:
                    continue
                said = PUBLISHED.get(name, {}).get(distance)
                rows.append(dict(
                    ligand=name, distance_A=distance, percent_buried=percent, published=said,
                    difference=None if said is None else percent - said,
                    **dict(zip(("NE", "NW", "SW", "SE"), quarters))))
    others = [r for r in others if len(structures[r["ligand"]]) > 1]
    value = {(r["ligand"], r["distance_A"]): r for r in rows}
    for distance in DISTANCES_A:
        exact = lens_percent(distance, WIDENED * contact_radius("P"), SPHERE_A)
        got = value["PH3", distance]["percent_buried"]
        bundle.check(f"buried.exact PH3 {distance:.2f}", abs(got - exact) < 0.3,
                     f"PH3 without its hydrogens is one sphere, at {distance:.2f} A",
                     value=got, expected=f"{exact:.2f} by the volume of a lens")
        for family in (PHOSPHINES, CARBENES):
            order = [value[n, distance]["percent_buried"] for n in family]
            bundle.check(f"buried.order {family[0]} {distance:.2f}",
                         bool(np.all(np.diff(order) > 0)),
                         f"{' < '.join(family)} at {distance:.2f} A")
    for r in rows:
        if r["published"] is not None:
            bundle.check(
                f"buried.published {r['ligand']} {r['distance_A']:.2f}",
                abs(r["difference"]) <= PRECISION,
                f"{r['ligand']} at {r['distance_A']:.2f} A as published",
                value=r["percent_buried"], expected=f"{r['published']} +- {PRECISION}")
        mean = np.mean([r[q] for q in ("NE", "NW", "SW", "SE")])
        bundle.check(f"buried.quarters {r['ligand']} {r['distance_A']:.2f}",
                     abs(mean - r["percent_buried"]) < 0.2,
                     "the mean of the quarters is the whole", value=mean)
    return rows, others


def fragment_of(silane: Atoms) -> tuple:
    """``(silyl, its Si)``: what stays on the oxygen when the Si-N bond is broken."""
    symbols = silane.get_chemical_symbols()
    silicon, nitrogen = symbols.index("Si"), symbols.index("N")
    near: dict = {i: set() for i in range(len(silane))}
    for i, j in molecule_bonds(silane):
        near[i].add(j)
        near[j].add(i)
    kept, left = {silicon}, [silicon]
    while left:
        for j in near[left.pop()] - kept - {nitrogen}:
            kept.add(j)
            left.append(j)
    kept = sorted(kept)
    return silane[kept], kept.index(silicon), silane.positions[silicon] \
        - silane.positions[nitrogen]


def silanes(bundle: Bundle, structures: dict, orientations: int) -> tuple:
    """Exclusion radii and footprints of whole silanes and of the silyls they leave."""
    atom = Atoms("Ar")
    radius = CONTACT_SCALE * contact_radius("Ar")
    disk = pairwise_exclusion_radius(atom, n_orientations=50).effective_radius_A
    bundle.check("exclusion.exact", abs(disk - radius) < 1e-9,
                 "one atom has its own radius", value=disk, expected=f"{radius:.4f} A")
    rows, curves = [], {}
    settings = dict(max_tilt_deg=TILT_DEG, n_orientations=orientations)
    for name, group in SILANES.items():
        whole = structures[name][0]
        nitrogen = whole.get_chemical_symbols().index("N")
        silyl, silicon, axis = fragment_of(whole)
        pairs = {"whole": pairwise_exclusion_radius(whole, binding_a=nitrogen, **settings),
                 "fragment": pairwise_exclusion_radius(
                     silyl, binding_a=silicon, axis_a=axis, **settings),
                 "whole beside fragment": pairwise_exclusion_radius(
                     silyl, whole, binding_a=silicon, axis_a=axis, binding_b=nitrogen,
                     height_offset_A=HIGHER_A, **settings)}
        prints = {"whole": adsorption_footprint(whole, nitrogen),
                  "fragment": adsorption_footprint(silyl, silicon, normal=axis)}
        for kind, got in pairs.items():
            print_ = prints.get(kind)
            rows.append(dict(
                silane=name, species=kind, leaves=group,
                effective_radius_A=got.effective_radius_A,
                closest_A=got.min_clearance_distance_A, free_from_A=got.free_rotation_distance_A,
                footprint_A2=None if print_ is None else print_.projected_area_A2,
                swept_radius_A=None if print_ is None else print_.swept_radius_A))
            curves[name, kind] = got
        bundle.structure(f"{name}_whole_and_fragment", [whole, silyl], species=name)
    radius_of = {(r["silane"], r["species"]): r["effective_radius_A"] for r in rows}
    same = abs(radius_of["DMATMS", "fragment"] - radius_of["HMDS", "fragment"])
    bundle.check("silyl.same", same < 0.05, "DMATMS and HMDS leave the same group",
                 value=same, expected="< 0.05 A")
    apart = radius_of["HMDS", "whole"] - radius_of["DMATMS", "whole"]
    bundle.check("silane.apart", abs(apart) > 2 * same and abs(apart) > 0.05,
                 "whole, DMATMS and HMDS need different room", value=apart,
                 expected="more than their fragments differ")
    for name in SILANES:
        bundle.check(f"silane.larger {name}",
                     radius_of[name, "whole"] > radius_of[name, "fragment"],
                     f"{name} needs more room whole than its fragment",
                     value=radius_of[name, "whole"] - radius_of[name, "fragment"],
                     expected="> 0 A")
    bundle.check("silyl.order", radius_of["DIPAS", "fragment"] < radius_of["HMDS", "fragment"],
                 "-SiH3 needs less room than -SiMe3")
    return rows, curves


def draw_buried(bundle: Bundle, rows: list) -> None:
    fig, (left, right) = panels(1, 2, (7.4, 3.7), width_ratios=(1, 1.25))
    lim = (18, 50)
    left.plot(lim, lim, color=MUTED, lw=0.9)
    left.fill_between(lim, [lim[0] - PRECISION, lim[1] - PRECISION],
                      [lim[0] + PRECISION, lim[1] + PRECISION], color=MUTED, alpha=0.2, lw=0,
                      label=f"±{PRECISION}")
    for k, distance in enumerate(DISTANCES_A):
        said = [r for r in rows if r["distance_A"] == distance and r["published"] is not None]
        left.scatter([r["published"] for r in said], [r["percent_buried"] for r in said], s=36,
                     color=SERIES[k], edgecolor="white", zorder=3, label=f"{distance:.2f} Å")
        for r in said:
            below = k == 0 and r["ligand"] not in ("PPh3", "PtBu3")
            left.annotate(formula(r["ligand"]), (r["published"], r["percent_buried"]),
                          xytext=(7, -10) if below else (-7, 6), textcoords="offset points",
                          ha="left" if below else "right", fontsize=7.5)
    left.set(xlabel="published, %", ylabel="srxnkit, %", xlim=lim, ylim=lim, aspect="equal",
             title="Buried volume of [AuCl(L)]")
    left.legend(loc="upper left")
    here = [r for r in rows if r["distance_A"] == 2.00]
    x = np.arange(len(here))
    for k, quarter in enumerate(("NE", "NW", "SW", "SE")):
        right.bar(x + (k - 1.5) * 0.2, [r[quarter] for r in here], width=0.17,
                  color=SERIES[k], label=quarter)
    right.set_xticks(x, [formula(r["ligand"]) for r in here])
    right.set(ylabel="buried, %", title="Its quarters, metal at 2.00 Å")
    right.set_ylim(0, 1.25 * max(r[q] for r in here for q in ("NE", "NW", "SW", "SE")))
    right.legend(loc="upper left", ncols=4)
    bundle.figure("fig1_sambvca_parity_and_quadrants", fig,
                  "Sphere of 3.5 Å, radii of Bondi times 1.17, no hydrogen. The band is the "
                  "spread of published numbers for one ligand in different structures.")


def draw_radii(bundle: Bundle, rows: list, curves: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.4, 3.5), width_ratios=(1.15, 1))
    for k, name in enumerate(SILANES):
        for kind, style in (("whole", "-"), ("fragment", "--")):
            got = curves[name, kind]
            left.plot(got.distances_A, got.clear_fractions, style, color=SERIES[k], lw=1.6)
    for k, name in enumerate(SILANES):
        left.plot([], [], color=SERIES[k], label=name)
    left.plot([], [], "-", color=MUTED, label="whole")
    left.plot([], [], "--", color=MUTED, label="fragment")
    left.set(xlabel="distance of the binding atoms, Å", ylabel="orientations with room",
             title="Two of a kind side by side", ylim=(0, 1.03))
    left.set_xlim(left=2.0)
    kinds = ("whole", "fragment", "whole beside fragment")
    y = np.arange(len(SILANES))[::-1]
    for k, kind in enumerate(kinds):
        values = [r["effective_radius_A"] for r in rows if r["species"] == kind]
        bars = right.barh(y + (1 - k) * 0.26, values, height=0.22, color=SERIES[3 + k],
                          label=kind)
        bar_values(right, bars, [f"{v:.2f}" for v in values], horizontal=True)
    right.set_yticks(y, [f"{n}\n(-{formula(g)})" for n, g in SILANES.items()])
    right.tick_params(axis="y", length=0)
    right.set(xlabel="effective radius, Å", title="Radius of the equal hard disk")
    right.margins(x=0.12)
    left.legend(loc="upper left", fontsize=7)
    fig.legend(*right.get_legend_handles_labels(), loc="outside lower right", ncols=3)
    bundle.figure("fig2_asd_intact_vs_fragment_radii", fig,
                  "Left: the part of the orientations in which two have room. Right: the hard "
                  "disk with the same second virial coefficient.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Buried volumes, and silanes whole and as fragments", args)
    structures: dict = {}
    for atoms in read(STRUCTURES, ":"):
        structures.setdefault(atoms.info["species"], []).append(atoms)
    for name in (*PHOSPHINES, *CARBENES):
        bundle.structure(f"AuCl_{name}", structures[name], species=name)
    rows, others = ligands(bundle, structures, 0.1 if args.quick else 0.05)
    radii, curves = silanes(bundle, structures, 1000 if args.quick else 10000)
    draw_buried(bundle, rows)
    draw_radii(bundle, radii, curves)
    bundle.say("Buried volume, %", markdown_table(rows),
               "No published number was found for PH3, nor for the carbenes at 2.28 A.")
    bundle.say("Ligands with a second conformer", markdown_table(others),
               "The published number belongs to one conformer; another one can have a "
               "different volume.")
    bundle.say("Silanes", markdown_table(radii),
               "No radius is published for these silanes. The paper says that inhibitors with "
               "the same fragment differ because of the room the whole molecules need.")
    bundle.say("Sources", cited("clavier2010", "nhc2017", "falivene2019", "kim2026"))
    return bundle.close(dict(buried=rows, conformers=others, silanes=radii), rows)


if __name__ == "__main__":
    raise SystemExit(main())
