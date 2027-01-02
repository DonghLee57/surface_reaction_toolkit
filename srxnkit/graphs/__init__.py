"""Bond graphs of structures, the element tables they assume, and relabeling
one structure's atoms onto another's without breaking a bond.

    elements  one table per question asked of an element: is it a metal,
              its closed-shell and surface valences, its electronegativity,
              its van der Waals radius
    bonds     the bond rule -- covalent radii times a scale, nearest periodic
              image -- and bonded pairs of a structure or of a molecule
              inside one, as plain data; the walks over them (neighbors,
              connected pieces, the ligands of a center); bond-graph
              isomorphisms
    contacts  how near two atoms that are not bonded may come, metals included
    degeneracy  the number of equivalent ways of a step
    identity  a name for a bond graph, whatever the order of its atoms:
              isomers told apart
    relabeling  one structure's atoms renumbered onto another's by the least
              motion that keeps every bond
    roles     what each atom is there for: substrate, precursor, ligand,
              inhibitor; kept with a structure, or guessed

Nothing here computes an energy: these graphs are the input of the reaction
networks, the adsorption geometry and the band starts built on top.
"""

from __future__ import annotations

from . import bonds, contacts, degeneracy, elements, identity, relabeling, roles
from .roles import AtomRole, StructureRoles, attach_roles, infer_roles, read_roles

__all__ = [
    "AtomRole",
    "StructureRoles",
    "attach_roles",
    "bonds",
    "contacts",
    "degeneracy",
    "elements",
    "identity",
    "infer_roles",
    "read_roles",
    "relabeling",
    "roles",
]
