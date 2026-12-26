"""A molecule held by two of its atoms at once, each on a site of its own.

:func:`adsorption_candidates` puts one atom, or the middle of a group, on one
site.  A formate stands on two metal atoms, one oxygen on each; what is
wanted is every **pair of sites** its two donors reach.

* The pairs are those of the slab's :class:`~srxnkit.symmetry.SurfaceLattice`:
  orbits of pairs under the layer operations, with their number in the cell,
  not shells of equal distance.  Each donor's place on its site is a bond
  length from the surface, and a pair fits when these two places are as far
  apart as the donors, within ``distance_tol_A``.
* On a pair, the line through the donors lies on the line through the places,
  middle on middle, so each donor is off its place by half the misfit.  The
  rest of the molecule points away from the surface.  The molecule can still
  be turned end for end and tilted about the line; those that an operation of
  the pair maps onto each other are one.
* The molecule is moved out by the shortest distance at which nothing is too
  near, found in closed form and not in steps.  Too near is: for a donor, less
  than a bond length; for an atom bonded to a donor, a distance at which it
  would be bonded itself; for the others,
  :func:`~srxnkit.graphs.contacts.contact_distance`.

A candidate carries verdicts: whether it came clear of the surface and of its
own images, and whether both donors are still within a bond of the surface.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bond_graph_isomorphisms,
    bond_pairs,
    bonded_neighbors,
    covalent_distance,
)
from ..graphs.contacts import contact_distance
from ..graphs.elements import STANDARD_VALENCE
from ..numerics import (
    check_positions,
    check_settings,
    minimum_image,
    parallel_map,
    rotation_about,
    unit_vector,
)
from ..symmetry import surface_operations
from ..symmetry.site_lattice import SurfaceLattice
from ..validation.verdicts import GuardReport, Severity, Verdict
from .orientations import same_arrangement, site_frame
from .placement import (
    MAX_LIFT_A,
    METAL_SITE_KINDS,
    binding_position,
    slab_sites,
    slab_with,
)
from .sites import as_site

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation
    from .sites import Site

#: a molecule whose center is this near the line of its donors has no side to
#: turn away from the surface, A
BALANCED_A = 0.1

__all__ = ["BidentateCandidate", "BidentateCandidates", "bidentate_candidates",
           "donor_pairs", "place_bidentate"]

#: a distance short of its limit by less is not too near, A
_TOUCH_A = 1e-6
#: pairs of sites from which on other processes are started: one took 1 to 5 ms,
#: starting processes a second
LEAST_PAIRS = 512


@dataclass
class BidentateCandidate:
    """One symmetry-distinct placement of a molecule by two donors."""

    label: str
    donors: tuple                 # molecule atoms, the first on ``sites[0]``
    sites: tuple
    tilt_deg: float
    structure: object
    distance_A: float             # between the two places a donor would take
    misfit_A: float               # that distance less the donors'
    lifted_A: float
    clear: bool
    site_multiplicity: int        # pairs of sites equivalent to this one
    orientation_multiplicity: int
    guards: GuardReport = field(repr=False, default_factory=GuardReport)

    @property
    def multiplicity(self) -> int:
        """Arrangements in the cell it stands for."""
        return self.site_multiplicity * self.orientation_multiplicity

    @property
    def name(self) -> str:
        """Sites, donors and tilt."""
        return (f"{'+'.join(s.label for s in self.sites)}-at{self.donors[0]}."
                f"{self.donors[1]}" + (f"-tilt{self.tilt_deg:g}" if self.tilt_deg else ""))

    def record(self, site_names: Mapping[str, str] | None = None) -> dict:
        """The candidate as a row of a table; ``site_names`` -- ``{label: name}`` to show."""
        names = site_names or {}
        return dict(label=self.label, name=self.name,
                    site="+".join(s.label for s in self.sites),
                    site_name="+".join(names.get(s.label, s.label) for s in self.sites),
                    donors=list(self.donors), tilt_deg=self.tilt_deg,
                    distance_A=round(self.distance_A, 4), misfit_A=round(self.misfit_A, 4),
                    lifted_A=round(self.lifted_A, 4), clear=self.clear,
                    multiplicity=self.multiplicity)


@dataclass
class BidentateCandidates:
    """The pairs of sites the donors reach and the candidates on them."""

    slab: object
    molecule_atoms: int
    donors: list
    every_site: list
    candidates: list
    n_pairs: int                  # pairs of sites in the cell that fit, all donors

    @property
    def arrangements(self) -> int:
        """Arrangements in the cell the candidates stand for."""
        return sum(c.multiplicity for c in self.candidates)

    def table(self, site_names: Mapping[str, str] | None = None) -> str:
        """The candidates as a Markdown table."""
        names = site_names or {}
        lines = [(f"{self.n_pairs} pairs of sites fit, {len(self.candidates)} "
                  f"symmetry-distinct placements, standing for {self.arrangements}."), "",
                 ("| # | sites | donors | tilt (deg) | misfit (A) | lifted (A) | clear | "
                  "arrangements |"), "|---|---|---|---|---|---|---|---|"]
        for k, c in enumerate(self.candidates):
            shown = " + ".join(names.get(s.label, s.label) for s in c.sites)
            lines.append(f"| {k:02d} | {shown} | {c.donors[0]}, {c.donors[1]} | "
                         f"{c.tilt_deg:g} | {c.misfit_A:+.2f} | {c.lifted_A:.2f} | "
                         f"{'yes' if c.clear else 'no'} | {c.multiplicity} |")
        return "\n".join(lines) + "\n"


def donor_pairs(molecule: Atoms) -> list:
    """Pairs of equivalent atoms by which ``molecule`` may hold on at two
    points, one of every kind of pair.

    Equivalent: an automorphism of the bond graph takes one onto the other.  A
    donor is an atom with a lone pair and two bonds or more to give -- O, S, N,
    P and those below them -- or one short of its valence, as the carbons of an
    alkene.  The two oxygens of a formate, of a diol, of O2.
    """
    symbols = molecule.get_chemical_symbols()
    bonds = bond_pairs(molecule.get_positions(), symbols)
    near = bonded_neighbors(range(len(symbols)), bonds)

    def gives(i):
        valence = STANDARD_VALENCE.get(symbols[i], 0)
        return (2 <= valence <= 3 and symbols[i] != "B") or len(near[i]) < valence > 1

    def marked(*atoms):
        return [(s, i in atoms) for i, s in enumerate(symbols)]

    def alike(one, other):
        return next(bond_graph_isomorphisms(marked(*one), bonds, marked(*other), bonds),
                    None) is not None

    out: list = []
    for i, j in itertools.combinations([i for i in range(len(symbols)) if gives(i)], 2):
        if symbols[i] == symbols[j] and alike((i,), (j,)) \
                and not any(alike((i, j), pair) for pair in out):
            out.append((i, j))
    return out


def _nearest_clear(x, slab_x, limits, outward, cell, pbc) -> float | None:
    """The least distance ``t`` along ``outward`` at which every atom of ``x`` is
    ``limits`` (atoms of ``x``, atoms of the slab) from the slab.

    Each pair forbids an interval of ``t``; the answer is the first point from
    zero up in none of them, or ``None`` beyond :data:`.placement.MAX_LIFT_A`.
    """
    reach = float(limits.max()) + MAX_LIFT_A
    plane = np.linalg.norm(cell[:2], axis=1)
    height = abs(np.linalg.det(cell[:2, :2])) / plane[::-1]
    m, n = np.ceil(reach / height).astype(int) if pbc[0] and pbc[1] else (0, 0)
    shifts = np.array([[i, j] for i in range(-m, m + 1) for j in range(-n, n + 1)]) @ cell[:2]
    d = slab_x[None] - x[:, None]
    f = np.round(d @ np.linalg.inv(cell)) if m else np.zeros_like(d)
    f[..., 2] = 0.0
    d = (d - f @ cell)[None] + shifts[:, None, None]
    along = d @ outward
    half2 = np.maximum(limits - _TOUCH_A, 0.0) ** 2 - ((d**2).sum(axis=-1) - along**2)
    inside = half2 > 0.0
    half = np.sqrt(half2[inside])
    low, high = along[inside] - half, along[inside] + half
    t = 0.0
    for k in np.argsort(low):
        if low[k] >= t:
            break
        t = max(t, float(high[k]))
    return t if t <= MAX_LIFT_A else None


def _limits(symbols, donors, bonds, slab_symbols) -> np.ndarray:
    """How near each atom of the molecule may come to each of the slab."""
    near = bonded_neighbors(range(len(symbols)), bonds)
    beside = set().union(*(near[d] for d in donors)) - set(donors)
    out = np.empty((len(symbols), len(slab_symbols)))
    for i, s in enumerate(symbols):
        by_element = {q: covalent_distance(s, q) if i in donors else
                      BOND_SCALE * covalent_distance(s, q) if i in beside else
                      contact_distance(s, q) for q in set(slab_symbols)}
        out[i] = [by_element[q] for q in slab_symbols]
    return out


def _near_images(x, symbols, cell, pbc) -> float:
    """The least of distance over :func:`contact_distance` between the molecule
    and its own periodic images; infinite without any."""
    worst = math.inf
    for i, j in itertools.product((-1, 0, 1), repeat=2):
        if (i, j) != (0, 0) and pbc[0] and pbc[1]:
            shift = i * cell[0] + j * cell[1]
            d = np.linalg.norm(x[:, None] - x[None] - shift, axis=-1)
            limit = np.array([[contact_distance(p, q) for q in symbols] for p in symbols])
            worst = min(worst, float((d / limit).min()))
    return worst


def _places(slab, sites, elements, height_A) -> np.ndarray:
    return np.array([binding_position(slab, s, e, height_A=height_A)
                     for s, e in zip(sites, elements, strict=True)])


def _pose(molecule, donors, places, outward, tilt_deg) -> np.ndarray:
    """The molecule with the line of its donors along ``places``, middle on
    middle, the rest outward, turned by ``tilt_deg`` about the line.  With as
    much of the rest on either side of the line, as in an alkene, its plane is
    laid flat."""
    x = molecule.get_positions()
    x -= x[list(donors)].mean(axis=0)
    own = unit_vector(x[donors[1]] - x[donors[0]], "the line between two donors")
    rest = x.sum(axis=0) / max(1, len(x) - 2)            # the donors cancel
    rest -= (rest @ own) * own
    if np.linalg.norm(rest) < BALANCED_A:
        x = site_frame(x, donors, molecule.get_chemical_symbols())
        rest = np.array([0.0, 0.0, 1.0])
    line = unit_vector(places[1] - places[0], "the line between two sites")
    up = outward - (outward @ line) * line
    up = unit_vector(up, "the way out from two sites, one above the other,")
    own = unit_vector(x[donors[1]] - x[donors[0]])
    rest = unit_vector(rest - (rest @ own) * own)
    frame = np.array([own, np.cross(rest, own), rest])
    onto = np.array([line, np.cross(up, line), up])
    x = x @ (onto.T @ frame).T
    if tilt_deg:
        x = x @ rotation_about(line, math.radians(tilt_deg)).T
    return x + places.mean(axis=0)


def _verdicts(candidate, bound, images) -> GuardReport:
    out = GuardReport(label=candidate.name)
    out.verdicts.append(Verdict(
        "bidentate.clear_of_surface", Severity.PASS if candidate.clear else Severity.FAIL,
        "no atom too near the surface" if candidate.clear else
        "an atom stays too near the surface",
        value=candidate.lifted_A, expected=f"clear within {MAX_LIFT_A:g} A of its sites",
        detail=f"moved out by {candidate.lifted_A:.2f} A"))
    held = max(bound) <= BOND_SCALE + 1e-9
    out.verdicts.append(Verdict(
        "bidentate.donors_bound", Severity.PASS if held else Severity.WARN,
        "both donors within a bond of the surface" if held else
        "a donor starts out of reach of the surface",
        value=max(bound), expected=f"nearest surface atom within {BOND_SCALE:g} bond lengths",
        interpretation="" if held else
        "the rest of the molecule keeps it off, or the sites are too far apart: it may "
        "relax to one donor"))
    out.verdicts.append(Verdict(
        "bidentate.clear_of_images", Severity.PASS if images >= 1.0 else Severity.WARN,
        "clear of its periodic images" if images >= 1.0 else
        "too near its own periodic images",
        value=None if math.isinf(images) else images, expected="1 contact distance or more",
        interpretation="" if images >= 1.0 else "use a larger surface cell"))
    return out


def _two_atoms(donors, n) -> tuple:
    donors = tuple(int(d) for d in donors)
    if len(donors) != 2 or donors[0] == donors[1] or not all(0 <= d < n for d in donors):
        raise ValueError(f"donors: two atoms of the molecule's {n}, not {donors}")
    return donors


def place_bidentate(slab: Atoms, molecule: Atoms, donors: Sequence[int],
                    sites: Sequence[Site], *, tilt_deg: float = 0.0,
                    height_A: float | str = "bonded") -> BidentateCandidate:
    """``molecule`` on ``slab`` with atom ``donors[0]`` on ``sites[0]`` and
    ``donors[1]`` on ``sites[1]``, as :class:`BidentateCandidate`.

    The sites are taken where they stand: give the second in the periodic
    image that is meant.  ``height_A`` goes to
    :func:`.placement.binding_position`, a bond length from the surface by
    default; ``tilt_deg`` turns the molecule about the line of its donors.  The
    molecule is appended last.  Its multiplicities are 1:
    :func:`bidentate_candidates` counts them.
    """
    n = len(molecule)
    donors = _two_atoms(donors, n)
    if len(sites) != 2:
        raise ValueError("two donors need two sites")
    if not abs(float(tilt_deg)) < 90.0:
        raise ValueError("a tilt of 90 degrees or more points into the surface")
    check_positions(molecule.get_positions(), n)
    sites = tuple(as_site(s, slab) for s in sites)
    symbols = molecule.get_chemical_symbols()
    bonds = bond_pairs(molecule.get_positions(), symbols)
    places = _places(slab, sites, [symbols[d] for d in donors], height_A)
    outward = unit_vector(sites[0].direction + sites[1].direction, "the way out of two sites")
    x = _pose(molecule, donors, places, outward, float(tilt_deg))
    slab_x, slab_symbols = slab.get_positions(), slab.get_chemical_symbols()
    cell, pbc = np.asarray(slab.cell, float), np.asarray(slab.pbc, bool)
    lift = _nearest_clear(x, slab_x, _limits(symbols, donors, bonds, slab_symbols),
                          outward, cell, pbc)
    x = x + (lift or 0.0) * outward
    structure = slab_with(slab, molecule, x)
    structure.info.update(lifted_A=round(lift or 0.0, 6), clear=lift is not None,
                          site="+".join(s.label for s in sites))
    bound = []
    for d in donors:
        away = np.linalg.norm(minimum_image(slab_x - x[d], cell, pbc), axis=1)
        bound.append(float((away / [covalent_distance(symbols[d], s)
                                    for s in slab_symbols]).min()))
    apart = float(np.linalg.norm(places[1] - places[0]))
    own = float(np.linalg.norm(x[donors[1]] - x[donors[0]]))
    out = BidentateCandidate(
        label="+".join(s.label for s in sites), donors=donors, sites=sites,
        tilt_deg=float(tilt_deg), structure=structure, distance_A=apart, misfit_A=apart - own,
        lifted_A=lift or 0.0, clear=lift is not None, site_multiplicity=1,
        orientation_multiplicity=1)
    out.guards = _verdicts(out, bound, _near_images(x, symbols, cell, pbc))
    return out


def _pair_rotations(first, second, operations, cell) -> list:
    """The rotations of the operations that take the pair of positions onto
    itself, either way round, up to one lattice vector."""
    middle, line = (first + second) / 2, (second - first)[:2]
    out = []
    for op in operations:
        moved = (op.rotation @ middle + op.translation - middle)[:2]
        turned = (op.rotation @ (second - first))[:2]
        if (np.linalg.norm(minimum_image(moved, cell[:2, :2], (True, True))) < 0.05
                and min(np.linalg.norm(turned - line), np.linalg.norm(turned + line)) < 0.05
                and not any(np.allclose(op.rotation, w, atol=1e-6) for w in out)):
            out.append(np.asarray(op.rotation, float))
    return out


def _on_two_sites(slab, molecule, operations, tilts, height_A, distance_tol_A, job) -> list:
    """The distinct ways the donors stand on a pair of sites, either way round,
    and none when they do not reach; ``job`` -- ``(donors, sites, how many such
    pairs the cell has)``."""
    (first, second), sites, count = job
    symbols = molecule.get_chemical_symbols()
    apart = float(np.linalg.norm(molecule.positions[second] - molecule.positions[first]))
    made = []
    for order in ((first, second), (second, first)):
        places = _places(slab, sites, [symbols[d] for d in order], height_A)
        if abs(np.linalg.norm(places[1] - places[0]) - apart) <= distance_tol_A:
            made += [place_bidentate(slab, molecule, order, sites, tilt_deg=t,
                                     height_A=height_A) for t in tilts]
    if not made:
        return []
    turns = _pair_rotations(sites[0].position, sites[1].position, operations,
                            np.asarray(slab.cell, float))
    middle = (sites[0].position + sites[1].position) / 2
    kept: list = []
    out = []
    for one in made:
        x = one.structure.positions[-len(molecule):] - middle
        if any(same_arrangement(y, x, symbols, turns) for y in kept):
            continue
        kept.append(x)
        images: list = []
        for w in turns:
            y = x @ w.T
            if not any(same_arrangement(z, y, symbols, [np.eye(3)]) for z in images):
                images.append(y)
        one.site_multiplicity, one.orientation_multiplicity = count, len(images)
        out.append(one)
    return out


def bidentate_candidates(slab: Atoms, molecule: Atoms,
                         donors: Sequence[int] | None = None, *,
                         kinds: Iterable[str] = METAL_SITE_KINDS,
                         distance_tol_A: float = 0.4,
                         tilts_deg: Sequence[float] = (0.0,),
                         height_A: float | str = "bonded",
                         operations: Iterable[SymmetryOperation] | None = None,
                         valences: Mapping[str, int] | None = None,
                         n_workers: int = 1) -> BidentateCandidates:
    """Every symmetry-distinct way ``molecule`` stands on two sites of ``slab``.

    ``donors`` is a pair of its atoms, a list of pairs, or ``None`` for those
    :func:`donor_pairs` finds.  ``kinds`` are the site kinds of
    :func:`.placement.slab_sites`.  Two sites fit when the places the donors
    would take on them, a bond length from the surface, are as far apart as the
    donors, within ``distance_tol_A``: 0.4 A takes a formate (O-O 2.2 A) to
    neighboring atoms of Cu(111); it needs 0.8 A for two Ti of TiO2(110), 2.96 A
    apart, where its bonds lean inward.  ``tilts_deg`` are tried to either side.
    The multiplicities count arrangements of the cell as given.  ``n_workers``
    processes share out the pairs of sites, to the same result.
    """
    check_settings(positive=dict(distance_tol_A=distance_tol_A))
    if donors is None:
        pairs = donor_pairs(molecule)
        if not pairs:
            raise ValueError("no two equivalent donor atoms in this molecule: give donors")
    else:
        pairs = [_two_atoms(p, len(molecule)) for p in
                 ([donors] if np.isscalar(donors[0]) else donors)]
    if operations is None:
        operations = surface_operations(slab)
    _, every = slab_sites(slab, kinds=kinds, operations=operations, valences=valences)
    every = [s for s in every if s.kind in kinds]
    lattice = SurfaceLattice.from_sites(slab.cell, every, operations)
    cell = np.asarray(slab.cell, float)
    tilts = sorted({s * float(t) for t in tilts_deg for s in (1, -1)},
                   key=lambda t: (abs(t), -t))
    jobs = []
    for first, second in pairs:
        apart = float(np.linalg.norm(molecule.positions[second] - molecule.positions[first]))
        for found in lattice.pair_classes(apart + distance_tol_A + 0.5):
            b, c, n1, n2 = found.representative
            there = every[c]
            shift = n1 * cell[0] + n2 * cell[1]
            there = type(there)(there.position + shift, there.label, there.kind,
                                there.direction, there.atom, there.orbit, there.multiplicity)
            # each pair is listed both ways
            jobs.append(((first, second), (every[b], there), len(found.members) // 2))
    on_each = parallel_map(_on_two_sites, jobs, slab, molecule, operations, tilts, height_A,
                           distance_tol_A, n_workers=n_workers, min_items=LEAST_PAIRS)
    candidates = [one for some in on_each for one in some]
    for k, one in enumerate(candidates):
        one.label = f"b{k:02d}"
    n_pairs = sum(count for (_, _, count), some in zip(jobs, on_each) if some)
    if not candidates:
        raise ValueError(f"no two sites of kinds {list(kinds)} are as far apart as the "
                         f"donors within {distance_tol_A:g} A")
    return BidentateCandidates(slab, len(molecule), pairs, every, candidates, n_pairs)
