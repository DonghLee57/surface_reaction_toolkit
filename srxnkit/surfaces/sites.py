"""One record for a place on a surface where something binds.

Three kinds of place are found, by three modules, because they are found in
three different ways:

* a **top, bridge or hollow position** of a metal's outer layer
  (:class:`.adsorption_sites.AdsorptionSite`, from the layer's geometry);
* a **reactive group**, ``A-H`` (:class:`.functional_groups.ReactiveGroup`,
  from bonds);
* a **dangling bond** of a covalent surface atom
  (:class:`.dangling_bonds.DanglingBond`, from valences and the arrangement
  of the bonds the atom has).

What consumes them -- the site lattice of a coverage, the placement of an
adsorbate, the arrangements a lattice gas is fitted to -- needs the same few
things from each: where the binding atom goes, the direction a bond to it
points, a label, the symmetry orbit and how many equivalent copies a cell
holds.  :class:`Site` is that record and :func:`as_site` makes it from any
of the three (or from a ``(position, label)`` pair or a dict), so a coverage
can be computed on the dangling bonds of Si(100) or on the hydroxyls of an
oxide exactly as on the hollows of Pt(111).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image, unit_vector

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from ase import Atoms

__all__ = ["Site", "as_site", "as_sites"]

_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Site:
    """A place an adsorbate's binding atom goes.

    ``position`` (A, Cartesian) is where the binding atom sits; ``direction``
    the unit vector a bond to it points along, from the surface outward (the
    surface normal for a metal site, the bond for a dangling bond or a
    group); ``atom`` the surface atom that carries it, if one does; ``kind``
    what found it: ``top``, ``bridge``, ``hollow``, ``dangling`` or
    ``group``.
    """

    position: np.ndarray
    label: str
    kind: str = "site"
    direction: np.ndarray = field(default_factory=lambda: _UP.copy())
    atom: int | None = None
    orbit: int = -1
    multiplicity: int = 1

    def raised(self, height_A: float) -> Site:
        """The same site ``height_A`` further out along its direction."""
        if not height_A:
            return self
        return Site(self.position + float(height_A) * self.direction, self.label,
                    self.kind, self.direction, self.atom, self.orbit, self.multiplicity)


def as_site(obj: Any, atoms: Atoms | None = None, *, element: str = "H") -> Site:
    """A :class:`Site` from any place record.

    ``atoms`` -- the slab the record indexes -- is needed for a dangling bond
    (its atom's position) and a reactive group (its atoms' positions).  A
    dangling bond's site is where an ``element`` atom bonded along it would
    sit (the sum of covalent radii out along the bond); a reactive group's is
    its terminal atom, the one an exchange replaces, with the direction from
    the parent to it.
    """
    from .adsorption_sites import AdsorptionSite
    from .dangling_bonds import DanglingBond
    from .functional_groups import ReactiveGroup

    if isinstance(obj, Site):
        return obj
    if isinstance(obj, AdsorptionSite):
        return Site(np.asarray(obj.position, float), obj.label, obj.kind,
                    orbit=obj.orbit, multiplicity=obj.multiplicity)
    if isinstance(obj, DanglingBond):
        if atoms is None:
            raise ValueError("a dangling bond's site needs the slab it belongs to")
        from .dangling_bonds import probe_position
        return Site(probe_position(atoms, obj, element), obj.label or f"{obj.symbol}*",
                    "dangling", unit_vector(obj.direction), obj.atom, obj.orbit,
                    obj.multiplicity)
    if isinstance(obj, ReactiveGroup):
        if atoms is None:
            raise ValueError("a reactive group's site needs the slab it belongs to")
        x = np.asarray(atoms.get_positions(), float)
        bond = minimum_image(x[obj.terminal] - x[obj.parent],
                             np.asarray(atoms.get_cell(), float), atoms.get_pbc())
        return Site(x[obj.parent] + bond, obj.label, "group", unit_vector(bond), obj.parent,
                    obj.orbit, obj.multiplicity)
    if isinstance(obj, dict):
        return Site(np.asarray(obj["position"], float), str(obj.get("label", "site")),
                    str(obj.get("kind", "site")),
                    unit_vector(obj.get("direction", _UP)), obj.get("atom"),
                    int(obj.get("orbit", -1)), int(obj.get("multiplicity", 1)))
    if hasattr(obj, "position"):
        return Site(np.asarray(obj.position, float), str(getattr(obj, "label", "site")))
    position, *rest = obj
    return Site(np.asarray(position, float), str(rest[0]) if rest else "site")


def as_sites(objs: Iterable, atoms: Atoms | None = None, *, element: str = "H") -> list:
    """:func:`as_site` of each; refuses an empty list."""
    out = [as_site(o, atoms, element=element) for o in objs]
    if not out:
        raise ValueError("no sites")
    return out
