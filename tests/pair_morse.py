"""A toy reactive potential for exercising calculations: Morse pairs plus valence.

    E = sum_pairs D [(1 - exp(-a (r - r0)))^2 - 1] s_cut(r)
        + K sum_i (n_i - v_i)^2,   n_i = sum_j b_ij(r_ij)

``b_ij`` is a smooth bond count (1 inside ``r0 + 0.3``, 0 beyond ``r0 + 0.9``,
for pairs that bond), ``v_i`` the valence of atom ``i`` (atoms without one --
the substrate -- carry no penalty but count as partners).  The valence term
is what pair potentials lack: an atom bonded to two partners when it has room
for one pays ``K``, so a ligand exchange passes over a barrier instead of
sliding down, and a ligand cannot hold the metal and the surface hydrogen at
once.  The chemistry it describes is invented; only the mechanics of a
calculation are tested with it.
"""

from __future__ import annotations

import itertools
from typing import ClassVar

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

#: (D [eV], a [1/A], r0 [A]) of the pairs that bond
TICL4_ON_OH = {
    ("Cl", "Ti"): (3.0, 1.6, 2.2),
    ("O", "Ti"): (3.5, 1.6, 1.85),
    ("Cl", "H"): (4.4, 2.0, 1.27),
    ("H", "O"): (4.5, 2.2, 0.97),
    ("Al", "O"): (3.0, 1.6, 1.9),
}
VALENCE = {"H": 1, "Cl": 1, "O": 2, "Ti": 4}
#: (D, a, r0) of every other pair: weak, mostly repulsive at bonding distances
OTHER = (0.05, 1.5, 3.4)


class PairMorse(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, params=None, valence=None, k_valence: float = 1.5,
                 cutoff: float = 6.0, r_on: float = 5.0):
        super().__init__()
        self.params = {tuple(sorted(k)): v for k, v in (params or TICL4_ON_OH).items()}
        self.valence = dict(valence or VALENCE)
        self.k, self.cutoff, self.r_on = k_valence, cutoff, r_on

    def _tables(self, sym):
        if getattr(self, "_sym", None) != sym:
            kinds = sorted(set(sym))
            index = {k: n for n, k in enumerate(kinds)}
            m = len(kinds)
            table = np.zeros((m, m, 4))           # D, a, r0, bonding
            for p, q in itertools.product(range(m), repeat=2):
                key = tuple(sorted((kinds[p], kinds[q])))
                d, a, r0 = self.params.get(key, OTHER)
                table[p, q] = (d, a, r0, float(key in self.params))
            self._sym, self._codes, self._table = sym, np.array([index[x] for x in sym]), table
            self._val = np.array([self.valence.get(x, np.nan) for x in sym])
        return self._codes, self._table, self._val

    def _pairs(self, x, cell, pbc):
        """``i, j, distance, vector`` of every pair within the cutoff, images
        included, each once."""
        height = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
        spread = np.ptp(x @ np.linalg.inv(cell), axis=0)
        reach = [int(np.ceil(self.cutoff / h + w)) if p else 0
                 for h, w, p in zip(height, spread, pbc)]
        shifts = np.array(list(itertools.product(*(range(-m, m + 1) for m in reach))))
        # one of each pair of opposite shifts, and half of the home cell
        first = [tuple(s) > (0, 0, 0) for s in shifts]
        vec = (x[None] - x[:, None])[None] + (shifts[first] @ cell)[:, None, None]
        r2 = (vec**2).sum(axis=-1)
        k, i, j = np.nonzero(r2 < self.cutoff**2)
        p, q = np.triu_indices(len(x), 1)
        home = x[q] - x[p]
        near = (home**2).sum(axis=-1) < self.cutoff**2
        i, j = np.r_[p[near], i], np.r_[q[near], j]
        vec = np.concatenate([home[near], vec[k, i[near.sum():], j[near.sum():]]])
        return i, j, np.linalg.norm(vec, axis=1), vec

    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        if not a.pbc.any():
            a = a.copy()
            a.set_cell(np.ptp(a.get_positions(), axis=0) + 3 * self.cutoff)
        n = len(a)
        codes, table, val = self._tables(a.get_chemical_symbols())
        i, j, r, vec = self._pairs(a.get_positions(), a.cell[:], a.pbc)
        par = table[codes[i], codes[j]]
        dd, aa, r0, bonding = par[:, 0], par[:, 1], par[:, 2], par[:, 3] > 0
        e = np.exp(-aa * (r - r0))
        u = dd * ((1 - e) ** 2 - 1)
        du = 2 * dd * aa * e * (1 - e)
        x = np.clip((r - self.r_on) / (self.cutoff - self.r_on), 0.0, 1.0)
        s = 0.5 * (1 + np.cos(np.pi * x))
        ds = np.where(r > self.r_on,
                      -0.5 * np.pi * np.sin(np.pi * x) / (self.cutoff - self.r_on), 0.0)
        du, u = du * s + u * ds, u * s
        lo, hi = r0 + 0.3, r0 + 0.9
        y = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
        b = np.where(bonding, 0.5 * (1 + np.cos(np.pi * y)), 0.0)
        db = np.where(bonding & (r > lo) & (r < hi),
                      -0.5 * np.pi * np.sin(np.pi * y) / (hi - lo), 0.0)
        coord = np.bincount(i, b, n) + np.bincount(j, b, n)
        excess = np.where(np.isnan(val), 0.0, coord - np.nan_to_num(val))
        energy = float(u.sum()) + self.k * float((excess ** 2).sum())
        g = du + 2 * self.k * (excess[i] + excess[j]) * db
        f = -(g / r)[:, None] * vec
        forces = np.zeros((n, 3))
        np.add.at(forces, j, f)
        np.add.at(forces, i, -f)
        self.results = dict(energy=energy, forces=forces)
