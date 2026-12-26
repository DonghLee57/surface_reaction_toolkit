"""A model potential for one molecule on a metal slab, in which the molecule cannot
break: EMT has no parameters for the bonds inside a molecule and may tear them.

    E = E_EMT(slab) + k/2 sum_i |x_i - (R s_i + t)|^2 + sum_(i, metal) V(r)

``s`` is the shape of the free molecule and ``R, t`` the motion that lays it best on the
atoms, so the second term is zero for a molecule moved or turned as one.  ``V`` is a Morse
function for the atoms that bind, and its repulsive part for the others, at the distance
of the covalent radii; it goes smoothly to zero at ``cutoff_A``.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.data import covalent_radii


class WholeMoleculeOnMetal(Calculator):
    """The molecule is the last ``len(molecule)`` atoms; ``donors`` are those of it that
    bind."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def __init__(self, molecule, donors, *, stiffness_eV_A2: float = 30.0,
                 depth_eV: float = 0.5, steepness_per_A: float = 1.5,
                 cutoff_A: float = 5.0):
        super().__init__()
        self.shape = molecule.positions - molecule.positions.mean(axis=0)
        self.binds = np.isin(np.arange(len(molecule)), list(donors))
        self.stiffness, self.depth = stiffness_eV_A2, depth_eV
        self.steepness, self.cutoff = steepness_per_A, cutoff_A
        self.metal = EMT()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(self.atoms) - len(self.shape)
        slab, x = self.atoms[:n], self.atoms.positions[n:]
        slab.calc = self.metal
        energy = slab.get_potential_energy()
        forces = np.vstack([slab.get_forces(apply_constraint=False), np.zeros_like(x)])

        # R and t fit best, so the energy does not change with them to first order
        centered = x - x.mean(axis=0)
        u, _, v = np.linalg.svd(self.shape.T @ centered)
        proper = np.diag([1.0, 1.0, np.linalg.det(u @ v)])
        off = centered - self.shape @ u @ proper @ v
        energy += 0.5 * self.stiffness * (off**2).sum()
        forces[n:] -= self.stiffness * off

        d = x[:, None, None] - slab.positions[None, :, None] + self._images()
        r = np.linalg.norm(d, axis=-1)
        length = (covalent_radii[self.atoms.numbers[n:], None]
                  + covalent_radii[slab.numbers])[..., None]
        z = np.exp(-self.steepness * (r - length))
        pull = self.binds[:, None, None] * z
        fade = np.where(r < self.cutoff, 1 - (r / self.cutoff) ** 2, 0.0)
        pair = self.depth * (z**2 - 2 * pull)
        slope = (-2 * self.steepness * self.depth * (z**2 - pull) * fade**2
                 - 4 * r / self.cutoff**2 * fade * pair)
        energy += (pair * fade**2).sum()
        push = -(slope / r)[..., None] * d
        forces[n:] += push.sum(axis=(1, 2))
        forces[:n] -= push.sum(axis=(0, 2))
        self.results = dict(energy=float(energy), forces=forces)

    def _images(self) -> np.ndarray:
        """Lattice translations in the plane that bring an atom within the cutoff."""
        a = self.atoms.cell.array[:2]
        reach = self.cutoff + np.linalg.norm(a, axis=1).sum()
        heights = np.abs(np.linalg.det(a[:, :2])) / np.linalg.norm(a, axis=1)[::-1]
        i, j = (np.arange(-m, m + 1) for m in np.ceil(reach / heights).astype(int))
        return np.stack(np.meshgrid(i, j), axis=-1).reshape(-1, 2) @ a
