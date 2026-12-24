"""A relaxed adsorbate read back: what touches the surface, where it sits, and
which orientations are one."""

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.build import fcc100

from srxnkit.surfaces import readback
from srxnkit.surfaces.sites import Site


def _carbon_monoxide(height):
    slab = fcc100("Cu", (2, 2, 2), vacuum=6.0)
    top = slab.positions[slab.positions[:, 2].argmax()]
    return slab + Atoms("CO", positions=[top + [0, 0, height], top + [0, 0, height + 1.15]])


def test_the_carbon_of_upright_co_touches_and_a_lifted_one_does_not():
    slab_index = list(range(8))
    bound, lifted = _carbon_monoxide(1.85), _carbon_monoxide(4.0)
    assert readback._contacts(bound, [8, 9], slab_index) == [0]
    assert readback._contacts(lifted, [8, 9], slab_index) == []
    assert readback._atom_distances(bound, [8, 9], slab_index) == pytest.approx([1.85, 3.0])


def test_a_position_relative_to_a_site_goes_the_short_way_around():
    atoms = _carbon_monoxide(1.85)
    a1 = np.asarray(atoms.cell)[0]
    site = Site(atoms.positions[8] - [0, 0, 1.85] + 2 * a1, "top")
    assert readback._relative_to_site(atoms, [8], site) == pytest.approx(
        np.array([[0, 0, 1.85]]), abs=1e-9)


def _record(name="A", energy=-1.0, vib=(10.0, 20.0), sites=("fcc",)):
    return dict(name=name, energy_eV=energy, vib_meV=list(vib), atom_sites=list(sites))


@pytest.mark.parametrize("change", [
    dict(name=None), dict(energy=-1.01), dict(vib=(10.0, 21.0)), dict(vib=(10.0,)),
    dict(sites=("hcp",))])
def test_twins_agree_in_energy_modes_and_sites(change):
    twin = _record(energy=-1.0002, vib=(10.2, 19.9))
    assert readback._same_state(twin, [_record()])["name"] == "A"
    assert readback._same_state(twin, [_record(**change)]) is None


def test_a_three_fold_site_holds_three_orientations_of_a_molecule_along_a_mirror():
    from srxnkit.numerics import rotation_about
    turns = [rotation_about([0, 0, 1], 2 * np.pi * k / 3) for k in range(3)]
    mirror = np.diag([1.0, -1.0, 1.0])
    group = [w for t in turns for w in (t, t @ mirror)]
    flat = np.array([[0.37, 0, 1.5], [-0.37, 0, 1.5]])
    upright = np.array([[0, 0, 1.5], [0, 0, 2.6]])
    assert readback._orientation_multiplicity(flat, ["H", "H"], group) == 3
    assert readback._orientation_multiplicity(flat, ["C", "O"], group) == 3
    assert readback._orientation_multiplicity(upright, ["C", "O"], group) == 1
