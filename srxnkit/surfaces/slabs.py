"""Slabs cut from a bulk crystal: every distinct termination of a plane
``(h k l)``, each with what is wrong with it.

The cut is exact.  The plane is expressed in the primitive lattice, where its
indices are coprime integers; the integer vectors in the plane are the surface
lattice, one more integer vector leads to the next repeat of the stacking.
The surface cell is therefore the smallest there is, whatever cell the crystal
was given in, and is reduced to its shortest vectors.

A **termination** is where the cut falls between two atomic planes.  Two cuts
are one termination when a space-group operation that keeps the normal takes
one onto the other: the A and B planes of hcp(0001) are, by its screw axis.
An operation that turns the normal over does not count.  It says that one
slab is another upside down, and the upper face is the one a molecule meets:
MgO(111) has two terminations, Mg up and O up.

Polarity follows Tasker (J. Phys. C 12, 4977 (1979)), for the crystal as this
cut leaves it, from the formal charges of the elements:

    1  every atomic plane is neutral
    2  the planes are charged, the repeat unit between two cuts has no dipole
    3  the repeat unit has a dipole along the normal: the potential across the
       slab grows with its thickness, and no such surface exists without
       charge moved or atoms added

Miller indices are those of the cell given, as in ASE: (1 1 1) of the primitive
cell of an fcc crystal is not the (111) plane of its cube.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_cell, check_positions, check_settings, reduced_lattice
from ..symmetry import crystal_operations, crystal_symmetry, face_exchange_operations
from ..validation.verdicts import GuardReport, Severity, Verdict

if TYPE_CHECKING:
    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = ["SlabTermination", "generate_slabs"]

#: slabs thinner than this by round-off are thick enough, A
_ROUND_OFF_A = 1e-6


@dataclass
class SlabTermination:
    """One slab, the way its crystal ends there, and what was checked of it."""

    atoms: object                 # ASE Atoms, normal along +z, periodic in the plane
    miller: tuple
    shift: float                  # height of the cut in repeats of the stacking, [0, 1)
    thickness_A: float            # from the lowest to the highest atomic plane
    area_A2: float
    top: dict                     # elements of the outermost atomic plane, per cell
    bottom: dict
    spacing_A: float              # to the plane the cut took away
    stoichiometric: bool
    symmetric: bool               # an operation exchanges the two faces
    charge_e: float | None = None
    dipole_eA: float | None = None       # along the normal, about the middle
    tasker_type: int | None = None
    guards: GuardReport = field(default_factory=GuardReport, repr=False)

    @property
    def polar(self) -> bool | None:
        """Tasker's type 3; ``None`` when no charges were given."""
        return None if self.tasker_type is None else self.tasker_type == 3

    def record(self) -> dict:
        """The termination without its atoms, for a table or a JSON file."""
        return dict(miller=list(self.miller), shift=self.shift, n_atoms=len(self.atoms),
                    thickness_A=self.thickness_A, area_A2=self.area_A2, top=dict(self.top),
                    bottom=dict(self.bottom), spacing_A=self.spacing_A,
                    stoichiometric=self.stoichiometric, symmetric=self.symmetric,
                    charge_e=self.charge_e, dipole_eA=self.dipole_eA,
                    tasker_type=self.tasker_type, guards=self.guards.to_dict())


def _bezout(a: int, b: int) -> tuple:
    """``(g, x, y)`` with ``x a + y b = g``, the greatest common divisor."""
    x, y, u, v = 1, 0, 0, 1
    while b:
        q = a // b
        a, b, x, y, u, v = b, a - q * b, u, v, x - q * u, y - q * v
    return (a, x, y) if a >= 0 else (-a, -x, -y)


def _plane_basis(h) -> np.ndarray:
    """Integer rows ``v1, v2, s`` of determinant one or minus one with ``h . v1 = h . v2 =
    0`` and ``h . s = 1``, for coprime ``h``."""
    h1, h2, h3 = (int(v) for v in h)
    g, x, y = _bezout(h1, h2)
    if g == 0:                                   # (0 0 1)
        return np.array([[1, 0, 0], [0, 1, 0], [0, 0, h3]])
    _, u, w = _bezout(g, h3)                     # u g + w h3 = 1
    v1 = [h2 // g, -h1 // g, 0]
    v2 = [-x * h3, -y * h3, g]
    return np.array([v1, v2, [u * x, u * y, w]])


def _primitive(bulk, tol_A):
    """``(lattice, positions, numbers)`` of the crystal in its primitive cell,
    in the frame it was given in."""
    numbers = np.asarray(bulk.get_atomic_numbers(), int)
    cell = check_cell(bulk.get_cell())
    x = check_positions(bulk.get_positions(), len(numbers))
    if not np.all(bulk.get_pbc()):
        raise ValueError("a bulk crystal is periodic along all three vectors")
    lattice = crystal_symmetry(cell, x, numbers, tol_A=tol_A).primitive
    inverse = np.linalg.inv(lattice)
    kept: list = []
    for i in range(len(x)):
        d = (x[kept] - x[i]) @ inverse
        d = np.linalg.norm((d - np.round(d)) @ lattice, axis=1)
        if not np.any((d < 5 * tol_A) & (numbers[kept] == numbers[i])):
            kept.append(i)
    if len(kept) * round(abs(np.linalg.det(cell) / np.linalg.det(lattice))) != len(x):
        raise ValueError(f"the atoms do not repeat with the primitive cell found at "
                         f"tol_A = {tol_A:g}: give the tolerance the crystal is "
                         "symmetric to")
    return lattice, x[kept], numbers[kept]


def _indices(miller, cell, lattice) -> np.ndarray:
    """The plane ``miller`` of ``cell`` in coprime indices of ``lattice``."""
    h = np.asarray(miller)
    if h.shape != (3,) or np.any(h != np.round(h)) or not h.any():
        raise ValueError(f"Miller indices are three integers, not all zero: {miller!r}")
    normal = np.linalg.solve(cell, h.astype(float))         # reciprocal: c_i . n = h_i
    ratio = lattice @ normal * abs(np.linalg.det(cell) / np.linalg.det(lattice))
    out = np.round(ratio).astype(int)
    if np.abs(ratio - out).max() > 1e-3:
        raise ValueError("the cell given is not made of whole primitive cells")
    return out // math.gcd(*out.tolist())


def _atomic_planes(height, period, tol_A) -> tuple:
    """``(plane of each atom, mean height of each plane)``: planes are apart by
    more than ``tol_A``, heights repeat with ``period`` and the planes are in
    order from just above the widest spacing."""
    z = np.asarray(height, float) % period
    order = np.argsort(z)
    gap = np.diff(z[order], append=z[order[0]] + period)
    start = (int(np.argmax(gap)) + 1) % len(z)
    order = np.roll(order, -start)
    gap = np.roll(gap, -start)
    label, unrolled = np.empty(len(z), int), np.empty(len(z))
    plane, at = 0, z[order[0]]
    for i, g in zip(order, gap):
        label[i], unrolled[i] = plane, at
        at += g
        plane += g > tol_A
    n = label.max() + 1
    return label, np.array([unrolled[label == k].mean() for k in range(n)]), unrolled


def _distinct_cuts(operations, normal, planes, period, labels) -> list:
    """One plane of every orbit under the operations that keep the normal."""
    n = len(planes)
    orbit = list(range(n))
    for op in operations:
        if op.rotation @ normal @ normal < 1.0 - 1e-6:
            continue
        for i, j in enumerate(op.permutation):       # planes go onto planes
            a, b = orbit[labels[i]], orbit[labels[j]]
            if a != b:
                orbit = [min(a, b) if o in (a, b) else o for o in orbit]
    return sorted(set(orbit))


def _composition(symbols) -> dict:
    return dict(sorted(Counter(symbols).items()))


def _charges(symbols, oxidation_states) -> np.ndarray:
    missing = sorted(set(symbols) - set(oxidation_states))
    if missing:
        raise ValueError(f"no oxidation state given for {', '.join(missing)}")
    q = np.array([float(oxidation_states[s]) for s in symbols])
    if not np.isfinite(q).all() or abs(q.sum()) > 1e-6:
        raise ValueError(f"with these oxidation states the crystal has a charge of "
                         f"{q.sum():g} per primitive cell: they must cancel")
    return q


def _tasker(q, heights, labels, order, tol_A) -> int:
    """Tasker's type of the repeat unit whose planes, from the bottom, are
    ``order``; ``heights`` those of its atoms."""
    planes = [q[labels == p].sum() for p in order]
    if np.abs(planes).max() < 1e-6:
        return 1
    dipole = float(q @ heights)
    return 2 if abs(dipole) <= tol_A * np.abs(q).sum() / 2 else 3


def _off_axis_fourfold(rotations, cell) -> bool:
    """Whether a four-fold axis lies along no cell vector: a primitive cell or
    another choice of vectors, whose indices are not the usual ones."""
    along = cell / np.linalg.norm(cell, axis=1)[:, None]
    for r in rotations:
        w = r * np.sign(np.linalg.det(r))
        if abs(np.trace(w) - 1.0) < 1e-6:                # a quarter turn
            axis = np.array([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]]) / 2
            if np.abs(along @ axis).max() < 1.0 - 1e-4:
                return True
    return False


def _verdicts(slab: SlabTermination, unusual_cell: bool) -> GuardReport:
    out = GuardReport(label="slab ({} {} {})".format(*slab.miller))
    top = "".join(f"{s}{n if n > 1 else ''}" for s, n in slab.top.items())
    bottom = "".join(f"{s}{n if n > 1 else ''}" for s, n in slab.bottom.items())
    if unusual_cell:
        out.add(Verdict(
            "slab.miller_cell", Severity.WARN,
            "the indices refer to a cell that is not the conventional one",
            expected="a four-fold axis along a cell vector",
            interpretation="(1 1 1) of a primitive fcc cell is another plane than (111) of "
                           "its cube; give the conventional cell for the usual indices"))
    out.add(Verdict(
        "slab.stoichiometry", Severity.PASS if slab.stoichiometric else Severity.WARN,
        "composition of the crystal" if slab.stoichiometric else
        "not the composition of the crystal",
        expected="the elements in the ratio of the crystal",
        detail=f"{top} above, {bottom} below",
        interpretation="" if slab.stoichiometric else
        "its surface energy depends on the chemical potentials of the elements"))
    out.add(Verdict(
        "slab.equal_faces", Severity.PASS if slab.symmetric else Severity.INFO,
        "an operation exchanges the two faces" if slab.symmetric else
        "the two faces differ",
        detail=f"{top} above, {bottom} below",
        interpretation="" if slab.symmetric else
        "a surface energy from this slab is the mean of two surfaces"))
    if slab.tasker_type is None:
        out.add(Verdict("slab.polarity", Severity.INFO, "not checked: no oxidation states",
                        blind_to="a dipole along the normal"))
    else:
        polar = slab.tasker_type == 3
        out.add(Verdict(
            "slab.polarity", Severity.WARN if polar else Severity.PASS,
            f"Tasker type {slab.tasker_type}" + (": polar" if polar else ""),
            value=slab.dipole_eA, expected="no dipole in the repeat unit",
            detail=f"charge {slab.charge_e:+g} e, dipole {slab.dipole_eA:+.4g} e A per cell",
            interpretation="the potential across it grows with its thickness: "
                           "reconstruct, hydroxylate or compensate it" if polar else "",
            blind_to="charge that moves: the charges are formal ones"))
    return out


class _Stacking:
    """The atomic planes of a crystal along the normal of a surface.

    ``planes`` are their heights in one ``period`` and ``labels`` the plane of
    each atom of the primitive cell; ``a2`` spans the surface cell, ``normal``
    is in the crystal's axes, ``step`` the repeat along the stacking in the
    slab's."""

    def __init__(self, bulk, miller, tol_A: float):
        from ase import Atoms

        self.tol_A = tol_A
        lattice, x, self.numbers = _primitive(bulk, tol_A)
        cell = np.asarray(bulk.get_cell(), float)
        in_plane = _plane_basis(_indices(miller, cell, lattice)) @ lattice
        if np.linalg.det(in_plane) < 0:                  # a1 x a2 along the stacking
            in_plane[0] *= -1
        normal = np.cross(in_plane[0], in_plane[1])
        normal /= np.linalg.norm(normal)
        self.normal, self.period = normal, float(in_plane[2] @ normal)
        a = reduced_lattice(in_plane, (True, True, False))
        if np.cross(a[0], a[1]) @ normal < 0:
            a[1] *= -1
        e1 = a[0] / np.linalg.norm(a[0])
        turn = np.array([e1, np.cross(normal, e1), normal])     # rows: the new axes
        self.a2 = (a[:2] @ turn.T)[:, :2]
        self.area = float(abs(np.linalg.det(self.a2)))
        self.labels, self.planes, self.unrolled = _atomic_planes(
            x @ normal, self.period, tol_A)
        self.operations = crystal_operations(x, lattice, self.numbers, tol_A=tol_A)
        self.unusual = _off_axis_fourfold([op.rotation for op in self.operations], cell)
        # each atom beside the others of its repeat: in the plane where it was, its
        # height the one that puts the planes in order
        whole = x + np.round((self.unrolled - x @ normal) / self.period)[:, None] * in_plane[2]
        self._whole, self._step = whole @ turn.T, in_plane[2] @ turn.T
        self.symbols = np.array(Atoms(numbers=self.numbers).get_chemical_symbols())

    def cuts(self) -> list:
        """The distinct planes a slab may end on at the top."""
        return _distinct_cuts(self.operations, self.normal, self.planes, self.period,
                              self.labels)

    def order_below(self, top_plane: int) -> list:
        """The planes of one period under a cut, from the bottom up."""
        n = len(self.planes)
        return [(top_plane + 1 + k) % n for k in range(n)]

    def slab(self, top_plane: int, count: int, vacuum_A: float) -> tuple:
        """``(slab, index, layer)``: ``count`` atomic planes down from
        ``top_plane``, the atom of the primitive cell and the plane of each,
        0 the lowest."""
        from ase import Atoms

        rows = []
        for k in range(count):
            repeat, plane = divmod(top_plane - k, len(self.planes))
            rows += [(i, repeat, count - 1 - k) for i in np.flatnonzero(self.labels == plane)]
        index, repeat, layer = np.array(rows).T
        y = self._whole[index] + repeat[:, None] * self._step
        z = y[:, 2]
        height = z.max() - z.min() + vacuum_A
        f = y[:, :2] @ np.linalg.inv(self.a2)
        f -= np.floor(f + 1e-9)
        y = np.column_stack([f @ self.a2, z - z.min() + vacuum_A / 2])
        box = np.zeros((3, 3))
        box[:2, :2], box[2, 2] = self.a2, height
        return Atoms(numbers=self.numbers[index], positions=y, cell=box,
                     pbc=(True, True, False)), index, layer

    def faces_alike(self, slab) -> bool:
        return bool(face_exchange_operations(slab.positions, slab.cell[:], slab.numbers,
                                             tol_A=self.tol_A, first_only=True))

    def thick_enough(self, top_plane: int, min_thickness_A: float, vacuum_A: float,
                     equal_faces: bool) -> tuple:
        """``(slab, index, layer, whether its faces are alike)``: whole repeats
        down to ``min_thickness_A``, or with ``equal_faces`` the first number of
        planes near it that makes the two faces alike."""
        n, period = len(self.planes), self.period
        unit = np.array([self.planes[p] + (period if p <= top_plane else 0.0)
                         for p in self.order_below(top_plane)])
        span = unit[-1] - unit[0]
        repeats = max(1, math.ceil((min_thickness_A - span - _ROUND_OFF_A) / period) + 1)
        whole = self.slab(top_plane, repeats * n, vacuum_A)
        alike = self.faces_alike(whole[0])
        if equal_faces and not alike:
            for count in range(max(1, (repeats - 1) * n), (repeats + 1) * n):
                trial = self.slab(top_plane, count, vacuum_A)
                if (np.ptp(trial[0].positions[:, 2]) >= min_thickness_A - self.tol_A
                        and self.faces_alike(trial[0])):
                    return *trial, True
        return *whole, alike

    def termination(self, slab, index, layer, alike: bool, top_plane: int,
                    miller) -> SlabTermination:
        """The record of a slab cut at ``top_plane``, without its charges."""
        planes, n, symbols = self.planes, len(self.planes), self.symbols
        bulk_count, slab_count = Counter(symbols), Counter(symbols[index])
        stoichiometric = len({slab_count[s] * len(symbols) - bulk_count[s] * len(index)
                              for s in bulk_count} | {0}) == 1
        above = planes[(top_plane + 1) % n]
        return SlabTermination(
            atoms=slab, miller=tuple(int(v) for v in miller),
            shift=float(((planes[top_plane] + above
                          + (self.period if top_plane == n - 1 else 0.0)) / 2
                         / self.period) % 1.0),
            thickness_A=float(np.ptp(slab.positions[:, 2])), area_A2=self.area,
            top=_composition(symbols[index[layer == layer.max()]].tolist()),
            bottom=_composition(symbols[index[layer == 0]].tolist()),
            spacing_A=float((above - planes[top_plane]) % self.period or self.period),
            stoichiometric=stoichiometric, symmetric=alike)

    def tasker_type(self, charges, top_plane: int):
        """Tasker's type of the stacking under a cut."""
        heights = self.unrolled + np.where(self.labels <= top_plane, self.period, 0.0)
        return _tasker(charges, heights, self.labels, self.order_below(top_plane), self.tol_A)


def generate_slabs(bulk: Atoms, miller: ArrayLike, *, min_thickness_A: float,
                   vacuum_A: float, tol_A: float = 0.05,
                   oxidation_states: dict | None = None,
                   max_terminations: int | None = None, equal_faces: bool = False,
                   fixed_layers: int | None = None,
                   fixed_thickness_A: float | None = None) -> list:
    """Every distinct termination of the plane ``miller`` of ``bulk``, as
    :class:`SlabTermination` records.

    ``bulk`` is a crystal (ASE ``Atoms``, periodic along all three vectors) and
    ``miller`` three integers in *its* cell.  Each slab has the smallest
    surface cell, its normal along +z, and enough whole repeats of the stacking
    to be ``min_thickness_A`` from its lowest to its highest plane; so it has
    the composition of the crystal.  ``vacuum_A`` is the empty space between
    the slab and its image, half on either side.

    ``equal_faces`` takes planes off the lower face, or adds them, until an
    operation exchanges the two faces, where some number of planes does; the
    composition may then differ from the crystal's, and the record says so.
    ``tol_A`` is what atoms may be out of a plane, or off a symmetry.
    ``oxidation_states`` (``{"Mg": 2, "O": -2}``) give the charge, the dipole
    and Tasker's type.

    ``fixed_layers`` freezes that many atomic planes from below, or
    ``fixed_thickness_A`` every atom that near the lowest one.  Terminations
    come in the order nonpolar first, then the widest spacing at the cut, the
    one likeliest to open; ``max_terminations`` keeps the first ones.
    """
    from ase.constraints import FixAtoms

    check_settings(positive=dict(min_thickness_A=min_thickness_A, vacuum_A=vacuum_A,
                                 tol_A=tol_A),
                   not_negative=dict(fixed_layers=fixed_layers or 0,
                                     fixed_thickness_A=fixed_thickness_A or 0.0))
    if max_terminations is not None and max_terminations < 1:
        raise ValueError("max_terminations must be at least 1")
    if fixed_layers is not None and fixed_thickness_A is not None:
        raise ValueError("give fixed_layers or fixed_thickness_A, not both")
    stacking = _Stacking(bulk, miller, tol_A)
    charges = None if oxidation_states is None else _charges(stacking.symbols, oxidation_states)
    out = []
    for top_plane in stacking.cuts():
        slab, index, layer, alike = stacking.thick_enough(
            top_plane, min_thickness_A, vacuum_A, equal_faces)
        record = stacking.termination(slab, index, layer, alike, top_plane, miller)
        z = slab.positions[:, 2]
        if charges is not None:
            q = charges[index]
            record.charge_e = float(q.sum())
            record.dipole_eA = float(q @ (z - (z.max() + z.min()) / 2))
            record.tasker_type = stacking.tasker_type(charges, top_plane)
        held = np.zeros(len(slab), bool)
        if fixed_layers:
            held = layer < fixed_layers
        elif fixed_thickness_A is not None:
            held = z <= z.min() + fixed_thickness_A + _ROUND_OFF_A
        if held.any():
            slab.set_constraint(FixAtoms(np.flatnonzero(held)))
        record.guards = _verdicts(record, stacking.unusual)
        out.append(record)
    out.sort(key=lambda s: (s.polar is True, -round(s.spacing_A, 6)))
    return out[:max_terminations]
