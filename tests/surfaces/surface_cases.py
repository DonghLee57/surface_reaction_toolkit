"""Surfaces whose distinct sites are known without running the code.

Each case is the smallest surface cell, what is on it, and why.  Counts are
per that cell, one number per symmetry orbit.

Metals: the exposed atoms, the bonds between them and the faces those bonds
enclose tile a torus, so tops - bridges + hollows = 0 whatever the facet; the
layer group then says which of them are equivalent.  Covalent surfaces: the
bonds the cut broke, counted on the crystal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.build import (
    bcc100,
    bcc110,
    bcc111,
    bulk,
    diamond100,
    diamond111,
    fcc100,
    fcc110,
    fcc111,
    fcc211,
    hcp0001,
    surface,
)

VACUUM_A = 8.0
SI_SI_DIMER_A = 2.35


@dataclass(frozen=True)
class MetalCase:
    name: str
    build: Callable
    tops: tuple
    bridges: tuple
    hollows: tuple
    why: str


@dataclass(frozen=True)
class CovalentCase:
    """``bonds``: ``{element: number per orbit}``; ``tilt_deg``: angle of a
    bond to the normal, where the crystal fixes it."""

    name: str
    build: Callable
    bonds: dict
    why: str
    tilt_deg: float | None = None


def _cut(crystal, plane, layers):
    return surface(crystal, plane, layers, vacuum=VACUUM_A)


def _primitive(slab):
    """The slab in its smallest surface cell, the third axis kept."""
    import spglib
    cell = (slab.cell[:], slab.get_scaled_positions(), slab.numbers)
    a, x, z = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True)
    k = int(np.argmax([abs(v[2]) for v in a]))
    order = [i for i in range(3) if i != k] + [k]
    out = Atoms(z, scaled_positions=x[:, order], cell=a[order], pbc=True)
    if out.cell[2, 2] < 0 or np.linalg.det(out.cell[:]) < 0:
        out.set_cell(out.cell[[1, 0, 2]] if out.cell[2, 2] > 0 else -out.cell[:])
    return out


def ordered_alloy_111():
    """Cu3Au(111), L1_2: one Au in four atoms of every layer."""
    crystal = bulk("Cu", "fcc", a=3.75, cubic=True)
    crystal.symbols[0] = "Au"
    return surface(crystal, (1, 1, 1), 6, vacuum=VACUUM_A)


def vacancy_111():
    slab = fcc111("Pt", (3, 3, 4), a=3.92, vacuum=VACUUM_A)
    del slab[int(np.argmax(slab.positions[:, 2]))]
    return slab


def dimerized_si100(per_row: int, rows: int, buckling_A: float, alternate: tuple):
    """Si(100) with its top atoms paired, ``per_row`` dimers in each of ``rows``.  The upper atom changes side from
    dimer to dimer along the row when ``alternate[0]``, from row to row when
    ``alternate[1]``: p(2x1) none, p(2x2) the first, c(4x2) both."""
    # with six layers the back bonds of the top atoms run along x
    slab = diamond100("Si", (per_row, 2 * rows, 6), a=5.43, vacuum=VACUUM_A)
    x = slab.positions
    side = 5.43 / np.sqrt(2)
    top = np.flatnonzero(x[:, 2] > x[:, 2].max() - 0.1)
    first = top[0]
    d = slab.get_distances(first, range(len(slab)), mic=True, vector=True)
    r = np.linalg.norm(d, axis=1)
    below = d[int(np.flatnonzero((r > 2.0) & (r < 2.6))[0])]
    along = int(np.argmin(np.abs(below[:2])))      # dimers close across the back bonds
    assert along == 1
    origin = x[first].copy()
    for i in top:
        n = np.round((x[i] - origin)[:2] / side).astype(int)
        pair, end = divmod(int(n[along]), 2)
        flip = alternate[0] * n[1 - along] + alternate[1] * pair
        toward = 1 if end == 0 else -1
        x[i, along] += toward * (side - SI_SI_DIMER_A) / 2
        x[i, 2] += -0.3 + toward * (-1) ** int(flip) * buckling_A / 2
    return slab


def _si111():
    slab = diamond111("Si", (1, 1, 9), a=5.43, vacuum=VACUUM_A)
    del slab[int(np.argmax(slab.positions[:, 2]))]      # hung from one bond
    return slab


def _zincblende(symbols, a, plane, layers, relaxed=0.0):
    slab = _cut(bulk(symbols, "zincblende", a=a, cubic=True), plane, layers)
    if relaxed:                      # the anion out, the cation in
        z = slab.positions[:, 2].copy()
        for i in np.flatnonzero(z > z.max() - 0.1):
            anion = slab[i].symbol in ("As", "P", "N")
            slab.positions[i, 2] += 0.3 * relaxed if anion else -0.7 * relaxed
    return slab


def _polar_111(symbols, a, top):
    """A (111) slab whose every atom of the outer layer has three bonds and is
    ``top``: single-bonded atoms the cut left are taken off."""
    slab = _cut(bulk(symbols, "zincblende", a=a, cubic=True), (1, 1, 1), 4)
    # short and long spacings alternate; which element is above a short one
    # is the polarity
    z = slab.positions[:, 2]
    i = int(np.argsort(z)[len(slab) // 2])
    above = np.sort(z[z > z[i] + 0.1])[0] - z[i]
    upper = slab[i].symbol if above > 1.2 else next(
        s for s in slab.get_chemical_symbols() if s != slab[i].symbol)
    if upper != top:
        slab.positions[:, 2] = slab.cell[2, 2] - z
        z = slab.positions[:, 2]
    if slab[int(np.argmax(z))].symbol != top:
        del slab[[k for k in range(len(slab)) if z[k] > z.max() - 0.1]]
    return slab


METALS = [
    MetalCase("fcc(111)", lambda: fcc111("Pt", (1, 1, 4), a=3.92, vacuum=VACUUM_A),
              (1,), (3,), (1, 1), "3m: the hollows differ by the layer below"),
    MetalCase("fcc(100)", lambda: fcc100("Pt", (1, 1, 4), a=3.92, vacuum=VACUUM_A),
              (1,), (2,), (1,), "4mm"),
    MetalCase("fcc(110)", lambda: fcc110("Pt", (1, 1, 6), a=3.92, vacuum=VACUUM_A),
              (1,), (1, 1), (1,), "2mm: bridges along and across the rows"),
    MetalCase("fcc(211)", lambda: fcc211("Pt", (3, 1, 4), a=3.92, vacuum=VACUUM_A),
              (1, 1, 1), (1, 1, 1, 1, 2, 2), (1, 1, 1, 1, 1),
              "m: rows with 7, 9 and 10 neighbors; two strips of (111), each an fcc "
              "and an hcp hollow and two mirrored bridges; a (100) step, one "
              "four-fold hollow and one bridge down it"),
    MetalCase("fcc(311)", lambda: _primitive(_cut(bulk("Pt", "fcc", a=3.92, cubic=True),
                                                  (3, 1, 1), 8)),
              (1, 1), (1, 1, 1, 2), (1, 1, 1),
              "m: rows with 7 and 10 neighbors; one strip of (111), one (100) step"),
    MetalCase("bcc(110)", lambda: bcc110("Fe", (1, 1, 4), a=2.87, vacuum=VACUUM_A),
              (1,), (1, 2), (2,), "2mm: short bridges, long bridge, three-fold hollows"),
    MetalCase("bcc(100)", lambda: bcc100("Fe", (1, 1, 5), a=2.87, vacuum=VACUUM_A),
              (1,), (2,), (1,), "4mm"),
    MetalCase("bcc(111)", lambda: bcc111("Fe", (1, 1, 7), a=2.87, vacuum=VACUUM_A),
              (1,), (3,), (1, 1), "3m: a hollow over the second and one over the third layer"),
    MetalCase("hcp(0001)", lambda: hcp0001("Ru", (1, 1, 4), a=2.71, c=4.28,
                                           vacuum=VACUUM_A),
              (1,), (3,), (1, 1), "3m"),
    MetalCase("Cu3Au(111)", ordered_alloy_111,
              (1, 3), (3, 3, 6), (1, 1, 3, 3),
              "3m about Au: Cu-Cu bridges on two kinds of triangle, all Au-Cu alike; "
              "hollows with and without Au, each fcc and hcp"),
]

COVALENT = [
    CovalentCase("Si(100) 1x1", lambda: diamond100("Si", (1, 1, 8), vacuum=VACUUM_A),
                 {"Si": (2,)}, "two bonds cut per atom, mirror images", 54.74),
    CovalentCase("Si(111)", _si111,
                 {"Si": (1,)}, "one bond cut, along the normal", 0.0),
    CovalentCase("Si(100) p(2x1), symmetric", lambda: dimerized_si100(1, 1, 0.0, (0, 0)),
                 {"Si": (2,)}, "one bond per dimer atom, the two mirror images"),
    CovalentCase("Si(100) p(2x1), buckled", lambda: dimerized_si100(1, 1, 0.7, (0, 0)),
                 {"Si": (1, 1)}, "the upper and the lower atom differ"),
    CovalentCase("Si(100) p(2x2)", lambda: dimerized_si100(2, 1, 0.7, (1, 0)),
                 {"Si": (2, 2)}, "upper and lower; dimers of a row are images"),
    CovalentCase("Si(100) c(4x2)", lambda: dimerized_si100(2, 2, 0.7, (1, 1)),
                 {"Si": (4, 4)}, "upper and lower; rows are images too"),
    CovalentCase("InAs(110)", lambda: _primitive(_zincblende("InAs", 6.058, (1, 1, 0), 4)),
                 {"In": (1,), "As": (1,)}, "one bond cut on each atom of the zigzag chain",
                 35.26),
    CovalentCase("InAs(110), relaxed",
                 lambda: _zincblende("InAs", 6.058, (1, 1, 0), 4, relaxed=1.0),
                 {"In": (2,), "As": (2,)}, "as cut; this cell holds two"),
    CovalentCase("GaAs(111)A", lambda: _primitive(_polar_111("GaAs", 5.653, "Ga")),
                 {"Ga": (1,)}, "one bond cut on Ga, along the normal", 0.0),
    CovalentCase("GaAs(111)B", lambda: _primitive(_polar_111("GaAs", 5.653, "As")),
                 {"As": (1,)}, "one bond cut on As, along the normal", 0.0),
    CovalentCase("ZnO(10-10)", lambda: _cut(bulk("ZnO", "wurtzite", a=3.25, c=5.21),
                                            (1, 0, 0), 4),
                 {"Zn": (1,), "O": (1,)}, "one bond cut on each atom of the Zn-O dimer"),
]
