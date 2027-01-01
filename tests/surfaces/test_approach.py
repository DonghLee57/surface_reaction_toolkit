"""Whether a species comes to the surface without a barrier."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from srxnkit.atoms import relax_to_minimum
from srxnkit.surfaces import approach_profile


class Bump(Calculator):
    """A well at 2 A above the surface and a bump at 4 A."""

    implemented_properties = ("energy",)

    def calculate(self, atoms=None, properties=None, system_changes=None):
        z = atoms.positions[-1, 2]
        self.results = {"energy": -np.exp(-((z - 2) ** 2)) + 0.3 * np.exp(-((z - 4) ** 2))}


def test_an_atom_comes_to_a_metal_without_a_barrier():
    slab = fcc111("Cu", (2, 2, 3), vacuum=10.0)
    adsorbed = slab.copy()
    add_adsorbate(adsorbed, "Cu", 2.0, "fcc")
    profile = approach_profile(adsorbed, [len(slab)], EMT(), bare=slab)
    assert profile.barrierless and profile.verdict.severity.name == "PASS"
    assert profile.adsorption_eV < -2.0
    with pytest.raises(ValueError, match="bare is not the slab"):
        approach_profile(adsorbed, [len(slab)], EMT(), bare=slab[1:])


def test_a_profile_that_rises_asks_for_a_saddle():
    atoms = Atoms("CuH", [[0, 0, 0], [0, 0, 2.0]], cell=[5, 5, 20], pbc=[1, 1, 0])
    profile = approach_profile(atoms, [1], Bump())
    assert not profile.barrierless and profile.verdict.severity.name == "WARN"
    assert profile.rise_eV == pytest.approx(0.27, abs=0.04)


def test_a_slab_that_stays_bent_is_not_taken_for_a_barrier():
    """Pt pulls the surface up; the slab has to let go before Pt is far away (F165)."""
    slab = fcc111("Cu", (2, 2, 3), vacuum=10.0)
    slab.set_constraint(FixAtoms([a.index for a in slab if a.tag == 3]))
    adsorbed = slab.copy()
    add_adsorbate(adsorbed, "Pt", 2.0, "fcc")
    bound, bare = (relax_to_minimum(a, EMT(), verify=False)["atoms"] for a in (adsorbed, slab))
    assert approach_profile(bound, [len(slab)], EMT(), bare=bare).barrierless


def test_a_molecule_takes_its_own_shape_far_away():
    """A molecule lifted in the shape it was bound in is too high, and a barrier under it unseen (F169)."""
    class Stretch(Calculator):
        """A well for the lower atom, and a bond that is 1.2 A long there and 1.0 A far away."""

        implemented_properties = ("energy",)

        def calculate(self, atoms=None, properties=None, system_changes=None):
            z, bond = atoms.positions[1, 2], atoms.get_distance(1, 2)
            near = np.exp(-((z - 2) ** 2))
            self.results = {"energy": -near + 0.6 * np.exp(-((z - 3) ** 2) / 0.2)
                            + 20 * (bond - 1.0 - 0.2 * near) ** 2}

    atoms = Atoms("CuNO", [[0, 0, 0], [0, 0, 2.0], [0, 0, 3.2]], cell=[5, 5, 20], pbc=[1, 1, 0])
    free = Atoms("NO", [[0, 0, 0], [0, 1.0, 0]])
    held = approach_profile(atoms, [1, 2], Stretch())
    assert held.barrierless and held.energies_eV[-1] == pytest.approx(0.8, abs=0.01)
    profile = approach_profile(atoms, [1, 2], Stretch(), free=free)
    assert not profile.barrierless and profile.energies_eV[-1] == pytest.approx(0.0, abs=0.01)
    assert profile.lifted.get_distance(1, 2) == pytest.approx(1.0)
    assert profile.highest.positions[1, 2] == pytest.approx(3.1, abs=0.3)
    with pytest.raises(ValueError, match="free is not the adsorbate"):
        approach_profile(atoms, [1, 2], Stretch(), free=free[::-1])
