"""The moves of an adsorbate from one site of a slab to the next, each once with its number of
equivalent ways, and the two structures a path search begins with.

* A **hop** goes straight to a neighboring site.  Two sites are neighbors when no other site
  lies in the circle that has the jump as its diameter: past one that does, the move is two hops.
* An **exchange** puts the adsorbed atom in the place of a surface atom under it, which comes up on
  the site beyond.

The slab's layer operations decide which moves are alike.  From one site of each orbit, those that
keep the site turn a move into its equivalents, and their number is ``ways``.  A move between two
sites of one orbit is its own reverse seen from the other end, so both count as one.  With an
inhibitor on the slab the operations are those that keep it too.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.contacts import contact_distance
from ..graphs.roles import AtomRole, read_roles
from ..numerics import minimum_image
from .placement import binding_position, slab_sites
from .sites import Site

if TYPE_CHECKING:
    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation

__all__ = ["DiffusionMove", "diffusion_moves"]

_TOL_A = 0.05


@dataclass(frozen=True)
class DiffusionMove:
    """One of the distinct moves.  ``ways`` from ``origin``, ``reverse_ways`` back from ``target``;
    ``jump_vector_A`` in the plane; ``through`` the surface atom an exchange takes out.  The
    adsorbate is behind the atoms of the slab in both structures.  ``room_A`` is how much farther
    than contact it stays from the inhibitors and spectators on the straight way, ``None``
    without any."""

    mechanism: str
    origin: Site
    target: Site
    jump_vector_A: np.ndarray
    ways: int
    reverse_ways: int
    initial: Atoms
    final: Atoms
    through: int | None = None
    room_A: float | None = None

    @property
    def distance_A(self) -> float:
        """The length of the jump."""
        return float(np.linalg.norm(self.jump_vector_A))

    @property
    def clear(self) -> bool:
        """Whether nothing beside the slab is in the way."""
        return self.room_A is None or self.room_A >= 0.0

    @property
    def label(self) -> str:
        """Mechanism, sites and length."""
        return (f"{self.mechanism} {self.origin.label}->{self.target.label} "
                f"{self.distance_A:.2f}A")


class _SitePlane:
    """The sites of a cell, in the plane, and what the operations do to them."""

    def __init__(self, slab, sites, operations):
        self.cell = np.asarray(slab.cell[:2, :2], float)
        self.x = np.array([s.position[:2] for s in sites])
        self.maps = [(np.asarray(op.rotation, float)[:2, :2],
                      np.asarray(op.translation, float)[:2]) for op in operations]

    def image(self, xy) -> int | None:
        """The site at ``xy``, in whichever cell."""
        f = np.linalg.solve(self.cell.T, (self.x - xy).T).T
        off = np.linalg.norm((f - np.round(f)) @ self.cell, axis=1)
        k = int(np.argmin(off))
        return k if off[k] < _TOL_A else None

    def turns(self, origin: int, onto: int) -> list:
        """The rotations of the operations that take site ``origin`` onto ``onto``."""
        return [r for r, t in self.maps if self.image(r @ self.x[origin] + t) == onto]

    def within(self, origin: int, reach_A: float) -> list:
        """``(site, vector)`` of all others up to ``reach_A`` away, periodic images included."""
        area = abs(np.linalg.det(self.cell))
        most = [int(np.ceil(reach_A * np.linalg.norm(self.cell[1 - k]) / area)) + 1
                for k in (0, 1)]
        out = []
        for i in range(-most[0], most[0] + 1):
            for j in range(-most[1], most[1] + 1):
                d = self.x + np.array([i, j]) @ self.cell - self.x[origin]
                far = np.linalg.norm(d, axis=1)
                out += [(int(k), d[k]) for k in np.flatnonzero((far > _TOL_A) & (far <= reach_A))]
        return out


def _alike(a, b) -> bool:
    return all(np.linalg.norm(u - v) < _TOL_A for u, v in zip(a, b, strict=True))


def _distinct(plane: _SitePlane, origin: int, moves: list) -> Iterator[tuple]:
    """``(move, ways)`` of one of each kind of ``moves``, ``(target, vectors)`` from ``origin``:
    the jump and, for an exchange, where the atom is that it goes through."""
    left = list(moves)
    while left:
        target, vectors = left[0]
        images = [tuple(r @ v for v in vectors) for r in plane.turns(origin, origin)]
        # seen from the other end, brought back to the origin
        jump = vectors[0]
        back = (-jump, *(v - jump for v in vectors[1:]))
        images += [tuple(r @ v for v in back) for r in plane.turns(target, origin)]
        same = [m for m in left if any(_alike(m[1], image) for image in images)]
        yield left[0], len(same)
        left = [m for m in left if not any(m is s for s in same)]


def _ways_back(plane: _SitePlane, target: int, jump, through) -> int:
    """How many equivalents the reverse of a move has from ``target``."""
    back = (-jump,) if through is None else (-jump, through - jump)
    found: list = []
    for r in plane.turns(target, target):
        image = tuple(r @ v for v in back)
        if not any(_alike(image, other) for other in found):
            found.append(image)
    return len(found)


def _hops(plane: _SitePlane, origin: int, reach_A: float) -> list:
    near = plane.within(origin, reach_A)
    vectors = np.array([v for _, v in near]).reshape(-1, 2)
    out = []
    for target, jump in near:
        off = np.linalg.norm(vectors - jump / 2, axis=1)
        if (off < np.linalg.norm(jump) / 2 + _TOL_A).sum() == 1:        # itself alone
            out.append((target, (jump,)))
    return out


def _exchanges(plane: _SitePlane, origin: int, under: list) -> list:
    """Through each surface atom, at ``under`` from the site, to the site opposite."""
    out = []
    for v in under:
        target = plane.image(plane.x[origin] + 2 * v)
        if target is not None and np.linalg.norm(v) > _TOL_A:
            out.append((target, (2 * v, v)))
    return out


def _room(slab, others, moving, symbols, jump) -> float | None:
    """The least distance beyond contact from ``others`` on the straight way."""
    if not len(others):
        return None
    of = slab.get_chemical_symbols()
    contact = np.array([[contact_distance(a, of[j]) for j in others] for a in symbols])
    least = np.inf
    for part in np.linspace(0.0, 1.0, 9):
        d = (moving + part * jump)[:, None] - slab.positions[others]
        d = minimum_image(d.reshape(-1, 3), slab.cell[:], slab.pbc).reshape(d.shape)
        least = min(least, float((np.linalg.norm(d, axis=-1) - contact).min()))
    return least


def diffusion_moves(slab: Atoms, adsorbate: Atoms | str, *, binding: int = 0,
                    kinds: Iterable[str] = ("hollow",), max_jump_A: float = 4.0,
                    exchange: bool = False,
                    operations: Iterable[SymmetryOperation] | None = None,
                    height_A: float | str = "bonded") -> list[DiffusionMove]:
    """Every distinct move of ``adsorbate`` between sites of ``slab``, shortest first.

    ``adsorbate`` -- an element, or a molecule or fragment turned as it is to stand, held by its atom
    ``binding``; it keeps its orientation, and ``ways`` counts the moves of its site.  ``kinds``
    are the sites it rests on (:func:`~.placement.slab_sites`); a site that is only passed, such
    as the bridge between two hollows, is not one.  ``exchange`` adds the moves through an atom of
    the outermost layer, of an adsorbate of one atom.  Atoms of the slab whose role is inhibitor or
    spectator hold no site, and ``room_A`` says how near they are.  ``height_A`` is as in
    :func:`~.placement.binding_position`.
    """
    from ase import Atoms

    from ..symmetry import surface_operations

    if isinstance(adsorbate, str):
        adsorbate = Atoms(adsorbate)
    if exchange and len(adsorbate) > 1:
        raise ValueError("exchange: only an adsorbate of one atom takes the place of another")
    operations = surface_operations(slab) if operations is None else list(operations)
    roles = read_roles(slab)
    others = [] if roles is None else sorted(
        roles.of(AtomRole.INHIBITOR) | roles.of(AtomRole.SPECTATOR))
    bare = slab[[i for i in range(len(slab)) if i not in set(others)]]
    kept = [i for i in range(len(slab)) if i not in set(others)]
    kinds = tuple(kinds)
    representatives, every = slab_sites(bare, kinds=kinds, operations=operations)
    every = [s for s in every if s.kind in kinds]
    plane = _SitePlane(slab, every, operations)
    symbol = adsorbate.symbols[binding]
    shape = adsorbate.positions - adsorbate.positions[binding]
    top = bare.positions[:, 2].max()
    surface = [kept[i] for i in np.flatnonzero(bare.positions[:, 2] > top - 0.5)]
    out, done = [], set()

    def built(site, jump, through) -> tuple:
        start = binding_position(bare, site, symbol, height_A=height_A)
        end = binding_position(bare, every[target], symbol, height_A=height_A)
        end = np.array([*(start[:2] + jump), end[2]])
        initial, final = slab + adsorbate, slab + adsorbate
        initial.positions[len(slab):] = start + shape
        final.positions[len(slab):] = end + shape
        if through is not None:
            final.positions[len(slab)] = slab.positions[through] + _nearest(
                slab, slab.positions[through], start)
            final.positions[through] = end - _nearest(slab, slab.positions[through], start)
        for made in (initial, final):
            made.set_constraint(slab.constraints)
        return initial, final, start + shape, end - start

    for site in representatives:
        origin = plane.image(site.position[:2])
        moves = [("hop", m) for m in _distinct(plane, origin, _hops(plane, origin, max_jump_A))]
        if exchange:
            d = minimum_image(slab.positions[surface] - site.position, slab.cell[:], slab.pbc)
            far = np.linalg.norm(d[:, :2], axis=1)
            under = [v[:2] for v in d[far < far.min() + _TOL_A]]
            moves += [("exchange", m) for m in _distinct(
                plane, origin, _exchanges(plane, origin, under))]
        for mechanism, ((target, vectors), ways) in moves:
            orbits = (site.kind, site.orbit), (every[target].kind, every[target].orbit)
            key = (mechanism, frozenset(orbits), round(float(np.linalg.norm(vectors[0])), 2))
            if orbits[0] != orbits[1] and (key, orbits[::-1]) in done:
                continue                                   # the way back of one listed
            done.add((key, orbits))
            through = None
            if mechanism == "exchange":
                d = minimum_image(slab.positions[surface] - site.position, slab.cell[:],
                                  slab.pbc)[:, :2]
                through = surface[int(np.argmin(np.linalg.norm(d - vectors[1], axis=1)))]
            initial, final, moving, jump = built(site, vectors[0], through)
            back = ways if orbits[0] == orbits[1] else _ways_back(
                plane, target, vectors[0], vectors[1] if through is not None else None)
            out.append(DiffusionMove(
                mechanism, site, every[target], np.array(vectors[0]), ways, back, initial, final,
                through, _room(slab, others, moving, adsorbate.get_chemical_symbols(), jump)))
    return sorted(out, key=lambda m: (m.mechanism != "hop", round(m.distance_A, 3), m.label))


def _nearest(slab, x, reference) -> np.ndarray:
    """The lattice vector that takes ``x`` to its image nearest ``reference``."""
    d = (x - reference)[None]
    return (minimum_image(d, slab.cell[:], slab.pbc) - d)[0]
