"""Reading a relaxed adsorbate back: its contacts with the surface, its geometry
relative to the site it ended on, and whether it repeats a state already found."""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import bond_lengths
from ..numerics import minimum_image
from .orientations import same_arrangement

__all__ = []


#: two relaxed configurations on the same kind of site whose molecules sit within
#: this distance of each other, relative to the site, are one configuration, A
DUPLICATE_DISTANCE_A = 0.15
#: ... or whose molecule atoms sit over the same kinds of sites and whose energies
#: and every vibrational mode agree to these, eV and meV
TWIN_ENERGY_EV = 5.0e-4
TWIN_MODE_MEV = 0.5
#: a molecule atom within this fraction of covalent radii of a surface atom
#: touches the surface (one contact: monodentate, two: bidentate, ...)
BONDED_SCALE = 1.25


def _atom_distances(atoms, molecule_index, slab_index) -> np.ndarray:
    """Each molecule atom's distance to its nearest surface atom."""
    return np.array([atoms.get_distances(i, slab_index, mic=True).min()
                     for i in molecule_index])


def _contacts(atoms, molecule_index, slab_index) -> list:
    """Molecule atoms (molecule-local indices) bonded to the surface."""
    symbols = atoms.get_chemical_symbols()
    lengths = bond_lengths([symbols[i] for i in molecule_index],
                           [symbols[i] for i in slab_index])
    out = []
    for local, i in enumerate(molecule_index):
        d = atoms.get_distances(i, slab_index, mic=True)
        if np.any(d < BONDED_SCALE * lengths[local]):
            out.append(local)
    return out


def _relative_to_site(atoms, molecule_index, site) -> np.ndarray:
    """Molecule positions relative to ``site``, in-plane minimum image."""
    out = atoms.get_positions()[molecule_index] - site.position
    out[:, :2] = minimum_image(out[:, :2], np.asarray(atoms.cell, float)[:2, :2],
                               (True, True))
    return out


def _same_state(record, records):
    """An earlier distinct record with the same energy and vibrational spectrum,
    over the same kinds of sites (fcc and hcp hollows can agree in both)."""
    for earlier in records:
        if earlier["name"] is None or len(earlier["vib_meV"]) != len(record["vib_meV"]):
            continue
        if earlier["atom_sites"] != record["atom_sites"]:
            continue
        if abs(earlier["energy_eV"] - record["energy_eV"]) > TWIN_ENERGY_EV:
            continue
        if np.abs(np.subtract(earlier["vib_meV"], record["vib_meV"])).max(
                initial=0.0) <= TWIN_MODE_MEV:
            return earlier
    return None


def _orientation_multiplicity(geometry, symbols, stabilizer) -> int:
    """How many distinct orientations of one adsorbed molecule a site holds.

    The site's operations turn the molecule into ``|G|`` arrangements; those
    the molecule's own symmetry maps onto it, like atoms exchanged, are the
    same one.  ``|G| / |self-maps|`` distinct minima, each a copy of the
    harmonic state: an upright CO or a lone atom, one; flat H2 along a mirror
    of a three-fold site, three.
    """
    same = sum(1 for w in stabilizer
               if same_arrangement(geometry, geometry, symbols, [w],
                                   DUPLICATE_DISTANCE_A))
    return max(1, len(stabilizer) // max(1, same))
