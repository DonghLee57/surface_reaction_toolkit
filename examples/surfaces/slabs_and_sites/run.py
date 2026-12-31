"""Slabs cut from crystals, the sites on them, coordination numbers and polarity.

    python examples/surfaces/slabs_and_sites/run.py [--out DIR] [--quick]

Copper (111), (100), (110) and stepped (211), MgO (100) and (111), rutile TiO2 (110).
No energy is computed.  ``README.md`` says how each step works.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.spacegroup import crystal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table, verdict_record
from _common.plotting import (
    INK,
    MUTED,
    SEQUENTIAL,
    SERIES,
    bar_values,
    draw_atoms,
    formula,
    panels,
    scale_bar,
)
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from srxnkit.surfaces import (
    coordination_numbers,
    find_adsorption_sites,
    find_dangling_bonds,
    generate_slabs,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
VACUUM_A = 12.0
COPPER = bulk("Cu", "fcc", a=3.61, cubic=True)
MAGNESIA = bulk("MgO", "rocksalt", a=4.21, cubic=True)
RUTILE = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136,
                 cellpar=[4.594, 4.594, 2.959, 90, 90, 90])
OXIDES = [("mgo100", "MgO(100)", MAGNESIA, (1, 0, 0), {"Mg": 2, "O": -2}, 1),
          ("mgo111", "MgO(111)", MAGNESIA, (1, 1, 1), {"Mg": 2, "O": -2}, 3),
          ("tio2_110", "TiO2(110)", RUTILE, (1, 1, 0), {"Ti": 4, "O": -2}, 2)]
#: the sum of the coordination numbers of the neighbors of the outermost atom; its
#: generalized coordination number is a twelfth of it
NEIGHBOR_SUM = {(1, 1, 1): 6 * 9 + 3 * 12, (1, 0, 0): 4 * 8 + 4 * 12,
                (1, 1, 0): 2 * 7 + 4 * 11 + 12, (2, 1, 1): 2 * 7 + 2 * 9 + 2 * 10 + 14}
MARKERS = {"top": "o", "bridge": "s", "hollow": "^"}


def label(miller) -> str:
    return "Cu({}{}{})".format(*miller)


def copper_facets(bundle: Bundle) -> dict:
    """Each facet's slab, sites and coordination numbers, checked."""
    found = {}
    for miller, expected in NEIGHBOR_SUM.items():
        slab = generate_slabs(COPPER, miller, min_thickness_A=8.0, vacuum_A=VACUUM_A)[0].atoms
        numbers = coordination_numbers(slab)
        sites = find_adsorption_sites(slab.positions, slab.cell[:], slab.numbers)
        kinds = Counter(site.kind for site in sites)
        euler = kinds["top"] - kinds["bridge"] + kinds["hollow"]
        outermost = int(np.argmax(slab.positions[:, 2]))
        gcn = float(numbers.gcn[outermost])
        name = label(miller)
        bundle.check(f"sites.euler {name}", euler == 0,
                     f"{name}: top - bridge + hollow sites of a cell is 0", value=euler,
                     expected="0, a tiling of a torus")
        bundle.check(f"gcn.outermost {name}", abs(gcn - expected / 12) < 1e-9,
                     f"{name}: generalized coordination number of the outermost atom",
                     value=gcn, expected=f"{expected}/12")
        slab.set_array("coordination_number", numbers.cn)
        slab.set_array("generalized_coordination_number", numbers.gcn)
        found[miller] = dict(slab=slab, sites=sites, numbers=numbers, kinds=dict(kinds),
                             outermost=outermost, gcn=gcn, exact=expected / 12)
    for miller, name in (((1, 1, 1), "cu111"), ((2, 1, 1), "cu211")):
        facet = found[miller]
        bundle.structure(name, facet["slab"], site_labels=" ".join(
            representative.label for representative in representatives(facet["sites"])))
    return found


def representatives(sites) -> list:
    """The first site of each orbit, in the order of the orbits."""
    first = {}
    for site in sites:
        first.setdefault(site.orbit, site)
    return [first[k] for k in sorted(first)]


def site_gcn(numbers, site) -> float | None:
    """``None`` for a group of atoms whose neighbors in the bulk are not tabulated."""
    try:
        return numbers.of_site(site)
    except ValueError:
        return None


def oxide_slabs(bundle: Bundle, thicknesses) -> dict:
    """The dipole of each oxide slab as it gets thicker, and Tasker's type."""
    found = {}
    for name, title, crystal_, miller, charges, tasker in OXIDES:
        slabs = [generate_slabs(crystal_, miller, min_thickness_A=t, vacuum_A=VACUUM_A,
                                oxidation_states=charges)[0] for t in thicknesses]
        thin = slabs[0]
        bundle.check(f"slab.tasker {title}", all(s.tasker_type == tasker for s in slabs),
                     f"{title} is of Tasker type {thin.tasker_type}", value=thin.tasker_type,
                     expected=f"type {tasker}")
        polarity = next(v for v in thin.guards.verdicts if v.id == "slab.polarity")
        bundle.structure(name, thin.atoms, tasker_type=thin.tasker_type,
                         dipole_eA=thin.dipole_eA)
        found[name] = dict(title=title, slab=thin.atoms, tasker=thin.tasker_type,
                           polar=bool(thin.polar), polarity=verdict_record(polarity),
                           thickness=[s.thickness_A for s in slabs],
                           dipole=[abs(s.dipole_eA) / s.area_A2 for s in slabs])
    return found


def missing_bonds(bundle: Bundle, slab) -> list:
    """Dangling bonds of TiO2(110): six bonds to Ti and three to O in the crystal."""
    bonds = find_dangling_bonds(slab, valences={"Ti": 6, "O": 3}, depth_A=2.0)
    ideal = Counter((b.symbol, b.bonded) for b in bonds)
    bundle.check("dangling.tio2_110", ideal == {("O", 2): 1, ("Ti", 5): 1},
                 "TiO2(110): one bond missing at the bridging O, one at the five-fold Ti",
                 value=len(bonds), expected="2 in a 1x1 cell")
    return bonds


def draw_sites(bundle: Bundle, facets: dict) -> None:
    fig, axes = panels(1, 2, (7.2, 4.6))
    shade = Normalize(5.5, 12.0)
    for ax, miller in zip(axes, ((1, 1, 1), (2, 1, 1))):
        facet = facets[miller]
        slab, sites = facet["slab"], facet["sites"]
        x, y = (slab.cell[0] + slab.cell[1])[:2] / 2
        draw_atoms(ax, slab, colors=[SEQUENTIAL(shade(g)) for g in facet["numbers"].gcn],
                   depth_A=2.6, window=((x - 3.6, x + 3.6), (y - 4.1, y + 4.1)))
        inside = ax.get_xlim(), ax.get_ylim()
        for number, chosen in enumerate(representatives(sites), 1):
            for site in (s for s in sites if s.orbit == chosen.orbit):
                x, y = site.position[:2]
                first = site is chosen
                ax.scatter(x, y, marker=MARKERS[site.kind], zorder=5, lw=0.9,
                           s=(170 if site.kind == "hollow" else 105) if first else 34, facecolor="white", edgecolor=INK)
                if first:
                    ax.text(x, y - (0.06 if site.kind == "hollow" else 0.0), str(number),
                            fontsize=6, ha="center", va="center", zorder=6)
        ax.set(xlim=inside[0], ylim=inside[1])
        scale_bar(ax)
        ax.set_title(f"{label(miller)}: {len(representatives(sites))} distinct sites")
    fig.colorbar(ScalarMappable(shade, SEQUENTIAL), ax=axes, shrink=0.75, pad=0.02,
                 label="generalized coordination number of the atom")
    handles = [Line2D([], [], ls="none", marker=m, markersize=7, markerfacecolor="white",
                      markeredgecolor=INK, label=k) for k, m in MARKERS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=3,
               title="numbered: one of each orbit; small: its equivalents",
               title_fontsize=8)
    bundle.figure("fig1_sites_and_gcn", fig,
                  "Outer atoms of Cu(111) and Cu(211) from above, by generalized coordination "
                  "number, and the sites of one cell. The numbers are those of the site table.")


def draw_polarity(bundle: Bundle, facets: dict, oxides: dict) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.0))
    order = sorted(facets, key=lambda m: -facets[m]["gcn"])
    bars = left.bar([label(m) for m in order], [facets[m]["gcn"] for m in order], width=0.55,
                    color=SERIES[0])
    bar_values(left, bars, [f"{facets[m]['gcn']:.2f}" for m in order])
    left.axhline(12, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    left.annotate("bulk", (3.4, 12), xytext=(0, 3), textcoords="offset points", ha="right",
                  fontsize=7.5)
    left.set(ylim=(0, 13.5), ylabel="generalized coordination number",
             title="Outermost atom of each facet")
    styles = {"mgo100": ("o", 0), "mgo111": ("s", 1), "tio2_110": ("^", 2)}
    for name, oxide in oxides.items():
        marker, k = styles[name]
        right.plot(oxide["thickness"], oxide["dipole"], marker=marker, color=SERIES[k],
                   markersize=7 - 2 * (name == "tio2_110"), label=(
                       f"{formula(oxide['title'])}: type {oxide['tasker']}, "
                       f"{'polar' if oxide['polar'] else 'not polar'}"))
    top = max(max(o["dipole"]) for o in oxides.values())
    right.set(ylim=(-0.06 * top, 1.65 * top), xlabel="slab thickness (Å)",
              ylabel="dipole per area (e/Å)", title="Dipole of formal charges")
    right.legend(loc="upper left")
    bundle.figure("fig2_gcn_and_polarity", fig,
                  "Left: generalized coordination number of the outermost atom, exactly 90/12, "
                  "80/12, 70/12 and 66/12. Right: a polar slab (Tasker type 3) has a dipole that "
                  "grows with its thickness; types 1 and 2 have none.")


def draw_missing_bonds(bundle: Bundle, slab, bonds) -> None:
    """Across the rows: y to the right, z up."""
    turned = slab.copy()
    turned.positions = slab.positions[:, [1, 0, 2]]
    turned.set_cell(np.array([[slab.cell[1, 1], 0, 0], [0, slab.cell[0, 0], 0], slab.cell[2]]))
    fig, ax = panels(1, 1, (4.6, 3.2))
    high = slab.positions[:, 2].max()
    draw_atoms(ax, turned, view="side", window=((-1.2, 11.5), (high - 5.2, high + 2.9)),
               size=0.75)
    for bond in bonds:
        start = slab.positions[bond.atom][[1, 2]]
        for image in (0, 1):
            tail = start + [image * slab.cell[1, 1], 0] + 1.0 * bond.direction[[1, 2]]
            if tail[0] > 11.0:
                continue
            ax.annotate("", tail + 1.3 * bond.direction[[1, 2]], tail, zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.8))
        tail = start + 2.45 * bond.direction[[1, 2]]
        ax.text(tail[0] + 0.25, tail[1] - 0.2, f"{bond.symbol}, {bond.bonded} bonds",
                fontsize=8, zorder=7)
    ax.set_title("TiO₂(110): bonds the cut took away")
    bundle.figure("fig3_dangling_bonds", fig,
                  "TiO2(110) seen along its rows, O red and Ti gray-blue. Arrows: the missing "
                  "bond of the bridging O and of the five-fold Ti.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    bundle = Bundle(NAME, "Slabs, adsorption sites, coordination numbers and polarity", args)
    facets = copper_facets(bundle)
    oxides = oxide_slabs(bundle, (8.0, 16.0) if args.quick else (8.0, 14.0, 20.0, 26.0, 32.0))
    bonds = missing_bonds(bundle, oxides["tio2_110"]["slab"])

    table = []
    for miller, facet in facets.items():
        for number, site in enumerate(representatives(facet["sites"]), 1):
            table.append(dict(
                facet=label(miller), site=number, kind=site.kind, label=site.label,
                multiplicity=site.multiplicity, atoms=site.coordination,
                reach_A=round(site.reach_A, 3),
                generalized_coordination_number=site_gcn(facet["numbers"], site)))
    draw_sites(bundle, facets)
    draw_polarity(bundle, facets, oxides)
    draw_missing_bonds(bundle, oxides["tio2_110"]["slab"], bonds)

    bundle.say("Method", (
        "`generate_slabs` cuts each crystal along the plane with integer lattice vectors, "
        "`find_adsorption_sites` tiles the outer atoms and sorts the sites into orbits of the "
        "slab's own symmetry, `coordination_numbers` counts neighbors, `find_dangling_bonds` "
        "compares the bonds of each atom with those it has in the crystal."))
    bundle.say("Copper facets", markdown_table([dict(
        facet=label(m), atoms=len(f["slab"]), top=f["kinds"]["top"],
        bridge=f["kinds"]["bridge"], hollow=f["kinds"]["hollow"],
        orbits=len(representatives(f["sites"])), CN=int(f["numbers"].cn[f["outermost"]]),
        GCN=f["gcn"], exact=f["exact"]) for m, f in facets.items()]))
    bundle.say("Sites of Cu(111) and Cu(211)", markdown_table(
        [r for r in table if r["facet"] in ("Cu(111)", "Cu(211)")]))
    bundle.say("Polarity", markdown_table([dict(
        slab=o["title"], type=o["tasker"], polar=o["polar"], verdict=o["polarity"]["severity"],
        thickness_A=o["thickness"][0], dipole_e_per_A=o["dipole"][0])
        for o in oxides.values()]),
        "The `WARN` of MgO(111) is the answer wanted: the library cuts the polar slab and says "
        "that it is one.")
    bundle.say("Missing bonds of TiO2(110)", markdown_table([dict(
        atom=f"{b.symbol}{b.atom}", bonds=b.bonded, missing=b.missing,
        per_cell=b.multiplicity, direction=" ".join(f"{v:.2f}" for v in b.direction + 0.0))
        for b in bonds]))
    return bundle.close(dict(
        copper_facets=[dict(
            facet=label(m), sites_per_cell=f["kinds"],
            euler_characteristic=f["kinds"]["top"] - f["kinds"]["bridge"] + f["kinds"]["hollow"],
            outermost_coordination_number=f["numbers"].cn[f["outermost"]],
            outermost_generalized_coordination_number=f["gcn"],
            exact_generalized_coordination_number=f["exact"]) for m, f in facets.items()],
        oxide_slabs=[dict(
            slab=o["title"], tasker_type=o["tasker"], polar=o["polar"],
            polarity_verdict=o["polarity"], thickness_A=o["thickness"],
            dipole_per_area_e_per_A=o["dipole"]) for o in oxides.values()],
        dangling_bonds_tio2_110=[dict(
            element=b.symbol, bonds=b.bonded, missing=b.missing, direction=b.direction,
            multiplicity=b.multiplicity) for b in bonds]), table)


if __name__ == "__main__":
    raise SystemExit(main())
