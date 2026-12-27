"""A band whose highest image stands in an intermediate, not on a saddle.

The two saddles lie closer together than the images, so the band shows one top.  A
search from it has nothing to climb: it stalls or finds another process's saddle.
"""

from __future__ import annotations

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from srxnkit.atoms import connected_path
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.paths import NEBSettings

SIDE, TOP, DIP, WIDTH = 2.2, 1.0, 0.15, 0.25          # A, eV, eV, A


class HandedOver(Calculator):
    """A hydrogen on a line between two oxygens, over an aluminum half way that
    holds it for a moment: a barrier of ``TOP`` with a dip at its top."""

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = self.atoms.positions[-1]
        u, dip = 1.0 - (x / SIDE) ** 2, DIP * np.exp(-(x / WIDTH) ** 2)
        slope = -4.0 * TOP * u * x / SIDE**2 + 2.0 * dip * x / WIDTH**2
        forces = np.zeros((len(self.atoms), 3))
        forces[-1] = -slope, -4.0 * y, -4.0 * z
        self.results = dict(energy=TOP * u * u - dip + 2.0 * (y * y + z * z), forces=forces)


def on(x):
    atoms = Atoms("OOAlH", [[-SIDE, 0, -0.97], [SIDE, 0, -0.97], [0, 0, -1.6], [x, 0, 0]],
                  constraint=FixAtoms([0, 1, 2]))
    atoms.calc = HandedOver()
    return atoms


@every("refine", ["dimer", "eigenvector"])
def test_an_intermediate_at_the_top_of_the_band_joins_the_chain(refine):
    out = connected_path(on(-SIDE), on(SIDE), HandedOver(), refine=refine, identity="bond_graph",
                         settings=NEBSettings(n_images=3, fmax=0.02), rigid="none")
    assert out["trusted"], out["guards"]
    x = np.linspace(0.0, SIDE, 220001)
    saddle = (TOP * (1 - (x / SIDE) ** 2) ** 2 - DIP * np.exp(-(x / WIDTH) ** 2)).max()
    energies = np.array(out["chain"]["energies_eV"])
    assert np.allclose(energies, [0, saddle, TOP - DIP, saddle, 0], atol=1e-3)
    middle = out["atoms"][2]
    assert molecule_bonds(middle) == {(2, 3)} and abs(middle.positions[3, 0]) < 0.01
    assert out["cycles"][0]["rests"] == {2: 2}
