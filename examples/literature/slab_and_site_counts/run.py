"""Slabs, adsorption sites and coordination numbers against published counts.

    python examples/literature/slab_and_site_counts/run.py [--out DIR] [--quick]

No energy is computed.  ``README.md`` says where every expected value comes from.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.literature import cited
from _common.plotting import INK, MUTED, SERIES, bar_values, formula, panels

from srxnkit.surfaces import (
    bidentate_candidates,
    coordination_numbers,
    find_adsorption_sites,
    generate_slabs,
)

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])
VACUUM_A = 12.0
PLATINUM = bulk("Pt", "fcc", a=3.92, cubic=True)
IRON = bulk("Fe", "bcc", a=2.87, cubic=True)
RUTHENIUM = bulk("Ru", "hcp", a=2.70, c=4.28)
MAGNESIA = bulk("MgO", "rocksalt", a=4.21, cubic=True)
ARSENIDE = bulk("GaAs", "zincblende", a=5.65, cubic=True)
RUTILE = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136,
                 cellpar=[4.594, 4.594, 2.959, 90, 90, 90])
WURTZITE = crystal(["Zn", "O"], [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.382)], spacegroup=186,
                   cellpar=[3.25, 3.25, 5.207, 90, 90, 120])
#: crystal, plane, charges, Tasker type of each termination, whether stoichiometric slabs
#: with two like faces exist: from the charges of the planes, counted by hand
IONIC = (("MgO(100)", MAGNESIA, (1, 0, 0), {"Mg": 2, "O": -2}, [1], True),
         ("TiO2(110)", RUTILE, (1, 1, 0), {"Ti": 4, "O": -2}, [2, 3, 3], True),
         ("ZnO(10-10)", WURTZITE, (1, 0, 0), {"Zn": 2, "O": -2}, [1, 1], True),
         ("MgO(111)", MAGNESIA, (1, 1, 1), {"Mg": 2, "O": -2}, [3, 3], False),
         ("GaAs(111)", ARSENIDE, (1, 1, 1), {"Ga": 3, "As": -3}, [3, 3], False))
#: tops, bridges and hollows, and pairs of neighboring tops: the multiplicities of the
#: orbits in the smallest cell, counted on a drawing of each surface
METALS = (
    ("fcc(111)", PLATINUM, (1, 1, 1), ([1], [3], [1, 1]), [3]),
    ("fcc(100)", PLATINUM, (1, 0, 0), ([1], [2], [1]), [2]),
    ("fcc(110)", PLATINUM, (1, 1, 0), ([1], [1, 1], [1]), [1]),
    ("fcc(211)", PLATINUM, (2, 1, 1), ([1] * 3, [1, 1, 1, 1, 2, 2], [1] * 5),
     [1, 1, 1, 1, 2, 2]),
    ("bcc(100)", IRON, (1, 0, 0), ([1], [2], [1]), [2]),
    ("bcc(110)", IRON, (1, 1, 0), ([1], [1, 2], [2]), [2]),
    ("hcp(0001)", RUTHENIUM, (0, 0, 1), ([1], [3], [1, 1]), [3]))
#: the distance of two neighbors of a surface plane; on bcc(100) an edge of the cube
NEAR_A = {("fcc", False): 3.92 / 2**0.5, ("fcc", True): 3.92 / 2**0.5, ("bcc", True): 2.87,
          ("bcc", False): 2.87 * 0.75**0.5, ("hcp", False): 2.70}
#: what the tests of CatKit assert for Pd3Cu: sites by the number of atoms they touch;
#: (111) without the ones symmetry repeats, the others in a whole cell
CATKIT = {(1, 1, 1): {"top": 2, "bridge": 3, "hollow": 4},
          (2, 1, 1): {"all": 32}, (3, 2, 1): {"top": 10, "bridge": 28, "hollow": 18}}
ALLOY = bulk("Pd", "fcc", a=5.0, cubic=True)
ALLOY.symbols[3] = "Cu"
FACES = (("terrace (111)", (1, 1, 1)), ("terrace (100)", (1, 0, 0)),
         ("ridge (110)", (1, 1, 0)), ("step edge (211)", (2, 1, 1)), ("kink (321)", (3, 2, 1)))
#: of an atom beside a vacancy of (111): three neighbors of the plane keep 9 neighbors, two
#: lost one; below, one of three lost one
BESIDE_VACANCY = 3 * 9 + 2 * 8 + 11 + 2 * 12


def polarity(bundle: Bundle) -> list:
    """Each termination, its type, its symmetry and its dipole at two thicknesses."""
    rows = []
    for name, crystal_, miller, charges, types, like_faces in IONIC:
        thin, thick = (generate_slabs(crystal_, miller, min_thickness_A=t, vacuum_A=VACUUM_A,
                                      oxidation_states=charges) for t in (8.0, 16.0))
        found = [s.tasker_type for s in thin]
        bundle.check(f"slab.terminations {name}", sorted(found) == types,
                     f"{name}: terminations and Tasker types", value=len(found),
                     expected=f"{len(types)}, of types {types}")
        first = thin[0]
        bundle.check(f"slab.like_faces {name}", first.symmetric is like_faces
                     and all(s.stoichiometric for s in thin),
                     f"{name}: whole formula units, two like faces: "
                     f"{'yes' if like_faces else 'no'}")
        for k, (a, b) in enumerate(zip(thin, thick)):
            growth = (abs(b.dipole_eA) - abs(a.dipole_eA)) / a.area_A2
            polar = a.tasker_type == 3
            bundle.check(f"slab.dipole {name} {k}", (growth > 0.05) is polar,
                         f"{name} cut {k}: the dipole grows with the thickness only when polar",
                         value=growth, expected="> 0.05 e/A" if polar else "0")
            rows.append(dict(kind="slab", surface=name, what=f"cut {k}, outermost "
                             + "".join(sorted(a.top)), expected=f"type {types[k]}",
                             srxnkit=f"type {a.tasker_type}", agree=a.tasker_type == types[k],
                             dipole_e_per_A=abs(a.dipole_eA) / a.area_A2,
                             growth_e_per_A=growth))
        bundle.structure("slab_" + name.replace("(", "_").replace(")", ""), first.atoms,
                         tasker_type=first.tasker_type)
    return rows


def orbits(sites) -> dict:
    """The multiplicities of the orbits of each kind."""
    first = {s.orbit: s for s in sites}
    return {k: sorted(s.multiplicity for s in first.values() if s.kind == k)
            for k in ("top", "bridge", "hollow")}


def two_handed(distance_A: float) -> Atoms:
    """A formate whose oxygens are ``distance_A`` apart: it stands on two tops that far."""
    up = 0.5 * distance_A / np.tan(np.radians(65.0))
    return Atoms("OCOH", [[-distance_A / 2, 0, 0], [0, 0, up], [distance_A / 2, 0, 0],
                          [0, 0, up + 1.1]])


def ideal_metals(bundle: Bundle) -> list:
    """The sites and the pairs of neighboring tops of seven surfaces."""
    rows = []
    for name, crystal_, miller, expected, pairs in METALS:
        slab = generate_slabs(crystal_, miller, min_thickness_A=7.0, vacuum_A=VACUUM_A)[0].atoms
        sites = find_adsorption_sites(slab.positions, slab.cell[:], slab.numbers)
        found, wanted = orbits(sites), dict(zip(("top", "bridge", "hollow"), expected))
        bundle.check(f"sites.orbits {name}", found == wanted, f"{name}: distinct sites",
                     value=sum(map(len, found.values())),
                     expected=str(sum(map(len, expected))))
        count = Counter(s.kind for s in sites)
        euler = count["top"] - count["bridge"] + count["hollow"]
        bundle.check(f"sites.euler {name}", euler == 0,
                     f"{name}: corners - edges + faces of the tiling", value=euler, expected="0")
        near = NEAR_A[name[:3], "100" in name]
        stands = bidentate_candidates(slab, two_handed(near), kinds=("top",), distance_tol_A=0.1)
        two = sorted(c.multiplicity for c in stands.candidates)
        bundle.check(f"sites.pairs {name}", two == pairs, f"{name}: pairs of neighboring tops",
                     value=len(two), expected=f"{len(pairs)}, {sum(pairs)} in the cell")
        for kind, number in wanted.items():
            rows.append(dict(kind="site", surface=name, what=kind, expected=str(number),
                             srxnkit=str(found[kind]), agree=found[kind] == number))
        rows.append(dict(kind="pair", surface=name, what="two tops", expected=str(pairs),
                         srxnkit=str(two), agree=two == pairs))
    return rows


def alloy_sites(bundle: Bundle) -> tuple:
    """The counts CatKit's own tests assert, for the alloy they use."""
    rows, shown = [], None
    for miller, asserted in CATKIT.items():
        name = "Pd3Cu({}{}{})".format(*miller)
        slab = generate_slabs(ALLOY, miller, min_thickness_A=10.0, vacuum_A=VACUUM_A)[0].atoms
        sites = find_adsorption_sites(slab.positions, slab.cell[:], slab.numbers)
        if miller == (1, 1, 1):
            shown = slab, sites
            found = {k: len(v) for k, v in orbits(sites).items()}
        elif "all" in asserted:
            found = {"all": len(sites)}
        else:
            found = dict(Counter(s.kind for s in sites))
        same = found == asserted
        if miller != (3, 2, 1):
            bundle.check(f"sites.catkit {name}", same, f"{name}: sites as CatKit counts them",
                         value=sum(found.values()), expected=str(sum(asserted.values())))
        else:
            # not one number but one definition apart: which atoms are of the surface
            lost = 12 - coordination_numbers(slab).cn[slab.positions[:, 2] > slab.positions[
                :, 2].mean()]
            deep, exposed = int((lost == 1).sum()), int((lost > 1).sum())
            bundle.check(f"sites.catkit {name}", (exposed, exposed + deep)
                         == (found["top"], asserted["top"]),
                         f"{name}: CatKit's tops are ours and the atoms that lost one "
                         "neighbor only", value=exposed + deep, expected=str(asserted["top"]))
            bundle.check(f"sites.catkit_euler {name}", asserted["top"] - asserted["bridge"]
                         + asserted["hollow"] == 0, "CatKit's own counts tile the plane")
        for kind, number in asserted.items():
            rows.append(dict(kind="CatKit", surface=name, what=kind, expected=str(number),
                             srxnkit=str(found[kind]), agree=found[kind] == number))
    return rows, shown


def counted(miller) -> int:
    """Twelve times the generalized coordination number of the outermost atom of an fcc
    crystal cut by the plane ``miller``, in integers: an atom ``k`` planes down has lost the
    neighbors that are more than ``k`` planes above it."""
    vectors = [v for v in np.ndindex(3, 3, 3) if sorted(abs(np.array(v) - 1)) == [0, 1, 1]]
    planes = [int(np.dot(np.array(v) - 1, miller)) for v in vectors]
    step = int(np.gcd.reduce(planes))
    planes = [p // step for p in planes]
    return sum(12 - sum(up > -p for up in planes) for p in planes if p <= 0)


def generalized(bundle: Bundle) -> list:
    """The generalized coordination numbers of six platinum atoms."""
    rows = []
    slabs = [(name, generate_slabs(PLATINUM, m, min_thickness_A=9.0, vacuum_A=VACUUM_A)[0].atoms,
              counted(m)) for name, m in FACES]
    holed = slabs[0][1].repeat((4, 4, 1))
    gone = int(np.argmax(holed.positions[:, 2]))
    near = np.setdiff1d(np.flatnonzero(holed.get_distances(gone, range(len(holed)), mic=True)
                                       < 3.0), [gone])
    beside = int(near[np.argmax(holed.positions[near, 2])])
    del holed[gone]
    slabs.insert(1, ("beside a vacancy", holed, BESIDE_VACANCY))
    for name, slab, twelfths in slabs:
        atom = beside - (beside > gone) if name == "beside a vacancy" \
            else int(np.argmax(slab.positions[:, 2]))
        numbers = coordination_numbers(slab)
        gcn = float(numbers.gcn[atom])
        same = abs(gcn - twelfths / 12) < 1e-9
        bundle.check(f"gcn {name}", same, f"Pt, {name}: generalized coordination number",
                     value=gcn, expected=f"{twelfths}/12")
        slab.set_array("generalized_coordination_number", numbers.gcn)
        bundle.structure("gcn_" + name.replace(" ", "_").strip(")").replace("(", ""), slab)
        rows.append(dict(kind="GCN", surface="Pt", what=name, expected=f"{twelfths / 12:.3f}",
                         srxnkit=f"{gcn:.3f}", agree=same))
    return rows


def draw_sites(bundle: Bundle, rows: list, shown: tuple) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.6), width_ratios=(1.15, 1))
    points = Counter()
    for r in rows:
        ours = r["kind"] != "CatKit"
        n = [sum(map(int, r[k].strip("[]").split(","))) if ours else int(r[k])
             for k in ("expected", "srxnkit")]
        points[(*n, ours)] += 1
    for k, (ours, said) in enumerate(((True, "ideal metals, counted by hand"),
                                      (False, "Pd₃Cu, CatKit's own tests"))):
        some = [(x, y, n) for (x, y, o), n in points.items() if o is ours]
        x, y, n = np.array(some).T
        left.scatter(x, y, s=26 + 14 * n, color=SERIES[k], alpha=0.85, label=said,
                     edgecolor="white", lw=0.8, zorder=3 + k)
    left.plot([0.8, 40], [0.8, 40], color=MUTED, lw=0.9, zorder=1)
    left.set(xscale="log", yscale="log", xlim=(0.8, 45), ylim=(0.8, 45), aspect="equal",
             xlabel="published or counted", ylabel="srxnkit", title="Sites in a cell")
    left.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    left.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    left.minorticks_off()
    left.annotate("(321): CatKit also counts\natoms short of 1 neighbor", (28, 18), (4.2, 1.15),
                  fontsize=7.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    slab, sites = shown
    top = slab.positions[:, 2].max()
    kept = slab[slab.positions[:, 2] > top - 1.0].repeat((3, 3, 1))
    colors = {"Pd": "#d9dde6", "Cu": "#e0b48c"}
    for (x, y, _), s in zip(kept.positions, kept.symbols):
        right.scatter(x, y, s=420, color=colors[s], edgecolor="#9a9a9a", lw=0.6, zorder=1)
    markers, seen = {"top": "o", "bridge": "s", "hollow": "^"}, set()
    cell = slab.cell[:2, :2]
    for site in sites:
        at = site.position[:2] + cell[0] + cell[1]
        first = site.orbit not in seen
        seen.add(site.orbit)
        right.scatter(*at, s=26, marker=markers[site.kind], zorder=3, edgecolor="white", lw=0.5,
                      color=SERIES[list(markers).index(site.kind)],
                      label=site.kind if first and not any(
                          t.get_label() == site.kind for t in right.collections) else None)
    middle = 1.5 * (cell[0] + cell[1])
    span = 0.75 * np.linalg.norm(cell[0])
    right.set(xlim=(middle[0] - span, middle[0] + span), ylim=(middle[1] - span, middle[1] + span),
              aspect="equal", title=formula("Pd3Cu(111): 2 + 3 + 4 kinds"))
    right.set_axis_off()
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=1)
    fig.legend(*right.get_legend_handles_labels(), loc="outside lower right", ncols=3)
    bundle.figure("fig1_catkit_site_parity", fig,
                  "Left: tops, bridges, hollows and pairs of tops in one cell, larger dots where "
                  "several surfaces share a point. Right: the sites of one cell of Pd3Cu(111).")


def draw_numbers(bundle: Bundle, numbers: list, slabs: list) -> None:
    fig, (left, right) = panels(1, 2, (7.2, 3.3), width_ratios=(1.2, 1))
    y = np.arange(len(numbers))[::-1]
    bars = left.barh(y, [float(r["srxnkit"]) for r in numbers], height=0.55, color=SERIES[0],
                     label="srxnkit")
    left.scatter([float(r["expected"]) for r in numbers], y, marker="|", s=190, color=INK,
                 lw=1.6, label="counted on the lattice", zorder=3)
    bar_values(left, bars, [r["srxnkit"] for r in numbers], horizontal=True, offset=6)
    left.set_yticks(y, [r["what"] for r in numbers])
    left.set(xlabel="generalized coordination number", title="Platinum atoms", xlim=(0, 9))
    left.tick_params(axis="y", length=0)
    first: dict = {}
    for r in slabs:
        first.setdefault(r["surface"], r)
    y = np.arange(len(first))[::-1]
    values = [r["growth_e_per_A"] for r in first.values()]
    colors = [SERIES[1] if v > 0.05 else SERIES[0] for v in values]
    bars = right.barh(y, values, height=0.55, color=colors)
    bar_values(right, bars, [f"{v:.2f}  {'polar' if v > 0.05 else 'not polar'}" for v in values],
               horizontal=True)
    right.set_yticks(y, [formula(n) if "10-10" not in n else "ZnO(101̅0)" for n in first])
    right.set(xlabel="dipole gained from 8 to 16 Å, e/Å", title="Ionic slabs")
    right.margins(x=0.45)
    right.tick_params(axis="y", length=0)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", ncols=2)
    bundle.figure("fig2_gcn_and_oxide_polarity", fig,
                  "Left: generalized coordination numbers. Right: how much the dipole of a slab, "
                  "per area, grows when it is made twice as thick, from formal charges.")


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    logging.getLogger("srxnkit").setLevel(logging.ERROR)
    bundle = Bundle(NAME, "Slabs, sites and coordination numbers against published counts", args)
    slabs = polarity(bundle)
    ideal = ideal_metals(bundle)
    alloy, shown = alloy_sites(bundle)
    numbers = generalized(bundle)
    draw_sites(bundle, ideal + alloy, shown)
    draw_numbers(bundle, numbers, slabs)
    short = ("surface", "what", "expected", "srxnkit", "agree")
    said = {"Ionic slabs": (slabs, "Expected: the charges of the planes, added by hand."),
            "Sites of ideal metals": (ideal, "Multiplicities of the orbits in the smallest cell."),
            "Sites of Pd3Cu": (alloy, ("Expected: what CatKit's own tests assert. On (321) CatKit "
                               "takes every atom short of a neighbor for a surface atom, srxnkit "
                               "those short of two or more: 10 and 8 tops, and the bridges and "
                               "hollows that follow. srxnkit also leaves out an edge whose middle "
                               "is a hollow of four atoms.")),
            "Platinum atoms": (numbers, "Expected: counted on the fcc lattice in integers.")}
    for heading, (rows, text) in said.items():
        bundle.say(heading, markdown_table([{k: r[k] for k in short} for r in rows]), text)
    bundle.say("Sources", cited("sun2013", "goniakowski2008", "boes2019", "catkit",
                                "callevallejo2015"))
    table = [{k: r.get(k) for k in ("kind", *short, "growth_e_per_A")}
             for r in (*slabs, *ideal, *alloy, *numbers)]
    return bundle.close(dict(slabs=slabs, ideal_metals=ideal, alloy=alloy,
                             coordination=numbers), table)


if __name__ == "__main__":
    raise SystemExit(main())
