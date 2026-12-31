"""A potential for one exchange of partners among up to four atoms, on a surface or not.

London's formula for four electrons on four atoms, with the Coulomb and exchange energies of
Sato (S. Sato, J. Chem. Phys. 23, 592 (1955)):

    E = sum Q - sqrt(((w1 - w2)^2 + (w2 - w3)^2 + (w3 - w1)^2) / 2)

``w1``, ``w2`` and ``w3`` are the exchange energies of the three ways to pair the atoms.  Each
two atoms alone have their Morse curve, three are the LEPS surface of A + BC, and a bond that
forms pays for the one that breaks, so a step has a barrier.  ``held`` adds the well of an atom
held by a lone pair, and the atoms of the slab push everything away but the oxygen on them.

The numbers are near those of the free molecules, and the barriers are of this formula: they
say nothing about a real surface.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from srxnkit.numerics import minimum_image

#: depth [eV], steepness [1/A] and length [A] of the Morse curve of two atoms
MORSE = {("Cl", "H"): (4.62, 1.87, 1.275), ("Br", "H"): (3.92, 1.81, 1.414),
         ("Br", "Cl"): (2.26, 1.95, 2.136), ("H", "O"): (4.60, 2.30, 0.97),
         ("Cl", "Li"): (4.80, 1.30, 2.02), ("Li", "O"): (2.80, 1.60, 1.75),
         ("Cl", "O"): (2.20, 2.20, 1.70), ("H", "Li"): (0.60, 1.20, 1.90)}
#: the same of a metal atom at the lone pair of an oxygen, beside its bond
LONE_PAIR = {("Li", "O"): (2.0, 1.4, 1.95)}
SLAB = "Al"
#: push of an atom of the slab [eV], its steepness [1/A], the distance where it is that [A]
PUSH = (0.3, 2.0, 2.6)
#: the way of pairing (0, 1, 2) that two of the four atoms belong to
PAIRING = {(0, 1): 0, (2, 3): 0, (0, 2): 1, (1, 3): 1, (0, 3): 2, (1, 2): 2}


class ValenceBond(Calculator):
    """``sato`` -- the overlap of Sato's formula: the larger, the lower the barriers.
    ``calls`` counts the evaluations; the one after ``stop_after`` raises ``KeyboardInterrupt``."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, sato: float, stop_after: int | None = None):
        super().__init__()
        self.sato, self.stop_after, self.calls = sato, stop_after, 0
        self.parameters = dict(sato=sato)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        if self.stop_after is not None and self.calls > self.stop_after:
            raise KeyboardInterrupt
        x, symbols = atoms.positions, np.array(atoms.get_chemical_symbols())
        slab, own = np.flatnonzero(symbols == SLAB), np.flatnonzero(symbols != SLAB)
        if len(own) > 4:
            raise ValueError("at most four atoms beside the slab")

        def apart(d):
            return minimum_image(d, atoms.cell[:], atoms.pbc) if atoms.pbc.any() else d

        energy, forces = 0.0, np.zeros_like(x)
        w, slopes, s = np.zeros(3), [], self.sato
        for (p, q), way in PAIRING.items():
            if q >= len(own):
                continue
            i, j = own[p], own[q]
            v = apart((x[i] - x[j])[None])[0]
            r = np.linalg.norm(v)
            kind = tuple(sorted((symbols[i], symbols[j])))
            depth, a, length = MORSE[kind]
            e, k = np.exp(-a * (r - length)), depth / (4.0 * (1.0 + s))
            energy += k * ((3 + s) * e * e - (2 + 6 * s) * e)
            w[way] += k * ((1 + 3 * s) * e * e - (6 + 2 * s) * e)
            slope = -a * k * (2 * (3 + s) * e * e - (2 + 6 * s) * e)
            slopes.append((i, j, v / r, way, -a * k * (2 * (1 + 3 * s) * e * e - (6 + 2 * s) * e)))
            if kind in LONE_PAIR:
                depth, a, length = LONE_PAIR[kind]
                e = np.exp(-a * (r - length))
                energy += depth * (e * e - 2 * e)
                slope -= 2 * a * depth * (e * e - e)
            forces[i] -= slope * v / r
            forces[j] += slope * v / r
        root = np.sqrt(((w - np.roll(w, 1)) ** 2).sum() / 2)
        energy -= root
        if root > 1e-12:
            by_way = (2 * w - np.roll(w, 1) - np.roll(w, -1)) / (2 * root)
            for i, j, u, way, slope in slopes:
                forces[i] += by_way[way] * slope * u
                forces[j] -= by_way[way] * slope * u
        pushed = [i for i in own if symbols[i] != "O"]
        if len(slab) and pushed:
            v = apart((x[pushed][:, None] - x[slab]).reshape(-1, 3)).reshape(-1, len(slab), 3)
            r = np.linalg.norm(v, axis=-1)
            height, a, length = PUSH
            e = height * np.exp(-a * (r - length))
            energy += e.sum()
            f = (a * e / r)[..., None] * v
            forces[pushed] += f.sum(axis=1)
            forces[slab] -= f.sum(axis=0)
        self.results = dict(energy=float(energy), forces=forces)
