"""Symmetry: the one package that finds it.

    operations  a symmetry operation as data -- Cartesian rotation,
                translation and the atom permutation it induces -- and
                orbits and stabilizers under a set of them
    groups      space groups of crystals and layer groups of slabs, by
                spglib; the point group and primitive lattice of either
    molecules   the point group and rotational symmetry number of a
                molecule, from its coordinates (spglib has no molecules)
    site_lattice  the lattice of adsorption sites on a surface: pair
                classes and supercell permutations under its operations,
                and the distinct arrangements of adsorbates on it

Every domain that needs symmetry -- equivalent sites, distinct adsorbate
arrangements, the displacements a Hessian needs, the high-symmetry path of a
lattice, the symmetry number of a gas -- takes it from here.
"""

from __future__ import annotations

from .groups import (
    CrystalSymmetry,
    crystal_operations,
    crystal_symmetry,
    face_exchange_operations,
    layer_group,
    layer_operations,
    surface_operations,
)
from .molecules import analyze_molecule
from .operations import (
    SymmetryOperation,
    atom_permutation,
    from_atoms,
    in_plane_lattice,
    orbits,
    stabilizer,
)
from .site_lattice import PairClass, SurfaceLattice, distinct_arrangements

__all__ = ["CrystalSymmetry", "PairClass", "SurfaceLattice", "SymmetryOperation", "analyze_molecule",
           "atom_permutation", "crystal_operations", "crystal_symmetry",
           "distinct_arrangements", "face_exchange_operations", "from_atoms", "in_plane_lattice",
           "layer_group", "layer_operations", "orbits", "stabilizer",
           "surface_operations"]
