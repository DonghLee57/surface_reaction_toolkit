"""Several adsorbates on one cell: every symmetry-distinct arrangement, with how
many arrangements of the cell it stands for.

``n`` molecules of one kind and ``m`` of another go on different sites of the
slab.  Which arrangements are the same is decided on the sites alone, by the
permutations of :class:`~srxnkit.symmetry.SurfaceLattice` (the operations of
the slab, the translations inside a supercell among them), before anything is
built: two CO on the four tops of a 2x2 (100) cell are six arrangements and two
distinct ones, side by side (4) and across the diagonal (2).

Each molecule is put on its site as :func:`.placement.place_molecule` puts it,
its binding atom down and the rest along the site's direction.  How it is turned
about that direction is left as it comes: an arrangement is one of sites, and
two that differ only in how a lying molecule points are not told apart.  Turn
them with :func:`.candidates.adsorption_candidates`, or let a relaxation do it.

An arrangement whose molecules come nearer than
:func:`~srxnkit.graphs.contacts.contact_distance`, periodic images included, is
crowded.  It is left out or flagged as asked, and counted either way.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.contacts import contact_distance
from ..numerics import check_positions, check_settings, minimum_image, parallel_map
from ..symmetry import surface_operations
from ..symmetry.site_lattice import SurfaceLattice, distinct_arrangements
from ..validation.verdicts import GuardReport, Severity, Verdict
from .adsorption_sites import slab_layers
from .placement import METAL_SITE_KINDS, place_molecule, slab_sites, slab_with

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation

__all__ = ["CoverageCandidate", "CoverageCandidates", "coverage_candidates"]

#: distinct arrangements from which on other processes are started: one took 0.08 ms,
#: starting processes a second
LEAST_ARRANGEMENTS = 20000


@dataclass
class CoverageCandidate:
    """One symmetry-distinct arrangement: the slab with its adsorbates appended
    last, in the order of ``sites``."""

    label: str
    sites: tuple
    adsorbates: tuple             # which of the adsorbates sits on each site
    structure: object
    multiplicity: int
    closest: float                # least distance over the contact distance
    guards: GuardReport = field(repr=False, default_factory=GuardReport)

    @property
    def clear(self) -> bool:
        """No two adsorbates nearer than a contact, none in the surface."""
        return self.guards.trusted

    @property
    def name(self) -> str:
        """Which adsorbate is on which site."""
        return "+".join(f"{a}@{s.label}" for a, s in zip(self.adsorbates, self.sites))

    def record(self, site_names: Mapping[str, str] | None = None) -> dict:
        """The candidate as a row of a table; ``site_names`` -- ``{label: name}`` to show."""
        names = site_names or {}
        return dict(label=self.label, name=self.label,
                    site="+".join(s.label for s in self.sites),
                    site_name="+".join(names.get(s.label, s.label) for s in self.sites),
                    adsorbates=list(self.adsorbates), closest=round(self.closest, 4),
                    clear=self.clear, multiplicity=self.multiplicity)


@dataclass
class CoverageCandidates:
    """The arrangements of given numbers of adsorbates on the sites of a slab."""

    slab: object
    counts: dict                  # adsorbate: number in the cell
    surface_atoms: int            # atoms of the outer layer of the cell
    every_site: list
    candidates: list
    n_arrangements: int           # every way to choose the sites
    n_apart: int                  # those whose sites are min_distance_A apart
    n_crowded: int                # those of them with adsorbates too near

    @property
    def coverage(self) -> float:
        """Adsorbates per atom of the outer layer."""
        return sum(self.counts.values()) / self.surface_atoms

    @property
    def arrangements(self) -> int:
        """Arrangements the candidates stand for."""
        return sum(c.multiplicity for c in self.candidates)

    def table(self, site_names: Mapping[str, str] | None = None) -> str:
        """The candidates as a Markdown table."""
        names = site_names or {}
        what = " + ".join(f"{n} {a}" for a, n in self.counts.items())
        lines = [(f"{what} on the cell ({self.coverage:.3g} per surface atom): "
                  f"{self.n_arrangements} arrangements, {self.n_apart} with sites apart, "
                  f"{self.n_crowded} of these crowded; {len(self.candidates)} distinct, "
                  f"standing for {self.arrangements}."), "",
                 "| # | sites | nearest (contacts) | clear | arrangements |",
                 "|---|---|---|---|---|"]
        for k, c in enumerate(self.candidates):
            shown = " + ".join(f"{a} on {names.get(s.label, s.label)}"
                               for a, s in zip(c.adsorbates, c.sites))
            lines.append(f"| {k:02d} | {shown} | {c.closest:.2f} | "
                         f"{'yes' if c.clear else 'no'} | {c.multiplicity} |")
        return "\n".join(lines) + "\n"


def _site_distances(sites, cell) -> np.ndarray:
    """In-plane distances between sites, a site's own nearest image on the
    diagonal."""
    xy = np.array([s.position[:2] for s in sites])
    plane = cell[:2, :2]
    d = np.linalg.norm(minimum_image(xy[None] - xy[:, None], plane, (True, True)), axis=-1)
    steps = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3) if (i, j) != (0, 0)])
    np.fill_diagonal(d, np.linalg.norm(steps @ plane, axis=1).min())
    return d


def _nearness(x, symbols, y, others, shifts, *, own: bool) -> float:
    """The least distance over the contact distance between two molecules over
    the lattice ``shifts``; of a molecule and its images when ``own``."""
    limit = np.array([[contact_distance(p, q) for q in others] for p in symbols])
    steps = shifts[np.any(shifts != 0.0, axis=1)] if own else shifts
    d = np.linalg.norm(x[None, :, None] - y[None, None] - steps[:, None, None], axis=-1)
    return float((d / limit).min())


def _given_adsorbates(adsorbates, binding) -> tuple:
    """``([(molecule, count, binding atom)], names)`` as they were asked for,
    two of one formula told apart by a number."""
    from ase import Atoms

    given, names = [], []
    for entry in adsorbates:
        molecule, count, *atom = entry
        if not isinstance(molecule, Atoms):
            molecule = Atoms(molecule)
        check_positions(molecule.get_positions(), len(molecule), what="an adsorbate's positions")
        name = molecule.get_chemical_formula()
        if int(count) != count or count < 1:
            raise ValueError(f"{count!r} of {name}: a whole number of one or more")
        given.append((molecule, int(count), atom[0] if atom else binding))
        names.append(name if name not in names else f"{name}#{len(names) + 1}")
    if not given:
        raise ValueError("no adsorbates")
    return given, names


class _Occupied:
    """Molecules on the sites of a slab, each pair of kind and site placed, and
    each two of them compared, once."""

    def __init__(self, slab, given, sites, cell, height_A):
        self.slab, self.given, self.sites, self.height_A = slab, given, sites, height_A
        reach = 2.0 * max(np.linalg.norm(m.positions - m.positions[0], axis=1).max()
                          for m, _, _ in given) + 5.0
        height = abs(np.linalg.det(cell[:2, :2])) / np.linalg.norm(cell[:2], axis=1)[::-1]
        m1, m2 = 1 + np.ceil(reach / height).astype(int)
        self.shifts = np.array([(i, j) for i in range(-m1, m1 + 1)
                                for j in range(-m2, m2 + 1)]) @ cell[:2]
        self._placed: dict = {}
        self._near: dict = {}

    def on(self, kind: int, site: int) -> tuple:
        """The molecule on a site, and whether it came clear of the slab."""
        if (kind, site) not in self._placed:
            molecule, _, atom = self.given[kind]
            one = place_molecule(self.slab, molecule, self.sites[site], binding=atom,
                                 height_A=self.height_A)
            self._placed[kind, site] = one.positions[-len(molecule):], one.info["clear"]
        return self._placed[kind, site]

    def nearness(self, a, b) -> float:
        if (a, b) not in self._near:
            self._near[a, b] = _nearness(
                self.on(*a)[0], self.given[a[0]][0].get_chemical_symbols(),
                self.on(*b)[0], self.given[b[0]][0].get_chemical_symbols(),
                self.shifts, own=a == b)
        return self._near[a, b]

    def closest(self, taken) -> float:
        return min(self.nearness(a, b) for a, b in
                   itertools.combinations_with_replacement(taken, 2))

    def structure(self, taken):
        out = self.slab
        for kind, site in taken:
            out = slab_with(out, self.given[kind][0], self.on(kind, site)[0])
        return out


def _arranged(occupied: _Occupied, crowded: bool, taken) -> tuple:
    """``(closest, whether all came clear of the slab, structure)`` of the
    molecules ``taken``; no structure for one that does not fit, unless
    ``crowded`` ones are wanted."""
    closest = occupied.closest(taken)
    clear = all(occupied.on(*t)[1] for t in taken)
    wanted = crowded or (closest >= 1.0 and clear)
    return closest, clear, occupied.structure(taken) if wanted else None


def _spacing_verdicts(closest: float, clear: bool) -> list:
    """Whether the adsorbates keep a contact from each other and the slab."""
    out = [Verdict(          # counted, not for the log
        "coverage.adsorbates_apart", Severity.PASS if closest >= 1.0 else Severity.FAIL,
        "no two adsorbates nearer than a contact" if closest >= 1.0 else
        "two adsorbates nearer than a contact",
        value=closest, expected="1 contact distance or more",
        interpretation="" if closest >= 1.0 else "they repel, or react, at this coverage",
        blind_to="how a molecule is turned about its site")]
    if not clear:
        out.append(Verdict("coverage.clear_of_surface", Severity.FAIL,
                           "an adsorbate stays too near the surface"))
    return out


def coverage_candidates(slab: Atoms, adsorbates: Sequence, *,
                        kinds: Iterable[str] = METAL_SITE_KINDS,
                        binding: int | str | Sequence[int] = 0,
                        height_A: float | str = "bonded",
                        min_distance_A: float | None = None, crowded: str = "drop",
                        operations: Iterable[SymmetryOperation] | None = None,
                        valences: Mapping[str, int] | None = None, limit: int = 20000,
                        n_workers: int = 1) -> CoverageCandidates:
    """Every symmetry-distinct way to put ``adsorbates`` on the sites of ``slab``.

    ``adsorbates`` are ``(molecule, count)`` or ``(molecule, count, binding)``:
    ASE ``Atoms``, how many of them the cell holds, and the atom that binds
    (``binding`` when not given); ``[(co, 2, 1)]``, or ``[(co, 1, 1), (o, 1)]``
    for coadsorption.  The coverage is theirs over the atoms of the outer layer,
    so choose the cell for it.  ``kinds`` are the site kinds of
    :func:`.placement.slab_sites`; ``height_A`` is that of
    :func:`.placement.binding_position`.

    No two sites taken are nearer than ``min_distance_A`` in the plane, periodic
    images included.  Of the rest, arrangements with molecules nearer than a
    contact are left out with ``crowded="drop"``, or kept and marked with
    ``"flag"``.  Candidates come from the roomiest to the most crowded.  More
    than ``limit`` distinct arrangements are refused.  ``n_workers`` processes
    share out the arrangements, to the same result.
    """
    if crowded not in ("drop", "flag"):
        raise ValueError(f"crowded {crowded!r}: 'drop' or 'flag'")
    if min_distance_A is not None:
        check_settings(positive=dict(min_distance_A=min_distance_A))
    given, names = _given_adsorbates(adsorbates, binding)
    if operations is None:
        operations = surface_operations(slab)
    _, every = slab_sites(slab, kinds=kinds, operations=operations, valences=valences)
    every = [s for s in every if s.kind in kinds]
    cell = np.asarray(slab.cell, float)
    lattice = SurfaceLattice.from_sites(cell, every, operations)
    perms = lattice.supercell_permutations((1, 1))
    counts = [c for _, c, _ in given]
    apart = None
    if min_distance_A is not None:
        apart = _site_distances(every, cell) >= min_distance_A - 1e-6
    if apart is not None and not apart.diagonal().any():
        found = []                              # every site is too near its own image
    else:
        found = distinct_arrangements(perms, counts, apart=apart, limit=limit)
    total, left = 1, len(every)
    for c in counts:
        total *= math.comb(left, c)
        left -= c

    occupied = _Occupied(slab, given, every, cell, height_A)
    kind_of = [k for k, c in enumerate(counts) for _ in range(c)]
    candidates, n_crowded = [], 0
    looked = parallel_map(_arranged, [list(zip(kind_of, sites)) for sites, _ in found],
                          occupied, crowded == "flag", n_workers=n_workers,
                          min_items=LEAST_ARRANGEMENTS)
    for (sites, multiplicity), (closest, clear, structure) in zip(found, looked):
        fits = closest >= 1.0 and clear
        n_crowded += 0 if fits else multiplicity
        if not fits and crowded == "drop":
            continue
        one = CoverageCandidate("", tuple(every[s] for s in sites),
                                tuple(names[k] for k in kind_of),
                                structure, multiplicity, closest)
        one.guards.label = one.name
        one.guards.verdicts += _spacing_verdicts(closest, clear)
        candidates.append(one)
    candidates.sort(key=lambda c: -round(c.closest, 6))
    for k, one in enumerate(candidates):
        one.label = f"a{k:03d}"
    outer = int(np.sum(slab_layers(slab.positions[:, 2]) == 0))
    return CoverageCandidates(slab, dict(zip(names, counts)), outer, every, candidates,
                              total, sum(m for _, m in found), n_crowded)
