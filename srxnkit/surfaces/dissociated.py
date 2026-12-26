"""Starting structures of a molecule adsorbed in pieces, before anything is
relaxed: the atoms it splits into, each on a site of the slab.

Dissociative chemisorption -- H2 into two H atoms on a metal, O2 into two O
atoms -- leaves the fragments on sites of the surface, not on the site the
molecule came down on.  :func:`dissociated_candidates` puts one fragment
atom on each of ``n`` sites of the cell, every way that passes the distance
filters, and keeps one placement of every set the slab's layer operations
make equivalent, with its multiplicity: the number of placements of the cell
it stands for.  The multiplicities sum to the number of placements screened,
so nothing is lost.  Sites of different elements are told apart, so a pair
``C + O`` on a top and a hollow is not the pair with the two exchanged.

Each fragment atom sits where :func:`.placement.binding_position` puts it
on its own (``height_A="bonded"``: a covalent bond length from the atoms of
the site), the fragments in one piece across the periodic boundary.

The site permutations are those of
:class:`~srxnkit.symmetry.site_lattice.SurfaceLattice`, the lattice of
the coverage models, so the arrangements here are the lattice gas's
configurations of the same cell.  Only atomic fragments are placed: a
polyatomic fragment (the CH3 of CH4) has orientations of its own, which
:func:`.candidates.adsorption_candidates` enumerates.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import minimum_image
from .placement import METAL_SITE_KINDS, binding_position, slab_sites

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation

__all__ = ["DissociatedCandidate", "DissociatedCandidates", "dissociated_candidates"]


@dataclass
class DissociatedCandidate:
    """One symmetry-distinct placement of the fragments: the slab with the
    fragment atoms appended last, in the order of ``sites``."""

    label: str
    name: str
    sites: tuple
    elements: tuple
    structure: object
    distances_A: tuple
    multiplicity: int

    def record(self, site_names: Mapping[str, str] | None = None) -> dict:
        """The candidate as a row of a table; ``site_names`` -- ``{label: name}`` to show."""
        names = site_names or {}
        shown = [names.get(s.label, s.label) for s in self.sites]
        return dict(label=self.label, name=self.name,
                    site="+".join(s.label for s in self.sites),
                    site_name="+".join(shown),
                    elements=list(self.elements),
                    distances_A=[round(d, 3) for d in self.distances_A],
                    multiplicity=self.multiplicity)


@dataclass
class DissociatedCandidates:
    """The slab's sites and every symmetry-distinct placement of the fragments."""

    slab: object
    fragments: tuple
    representatives: list
    every_site: list
    candidates: list
    n_tried: int
    min_distance_A: float | None
    max_distance_A: float | None

    @property
    def molecule_atoms(self) -> int:
        """Fragment atoms appended to the slab."""
        return len(self.fragments)

    @property
    def arrangements(self) -> int:
        """Placements in the cell the candidates stand for."""
        return sum(c.multiplicity for c in self.candidates)

    def table(self, site_names: Mapping[str, str] | None = None) -> str:
        """The candidates as a Markdown table."""
        names = site_names or {}
        kept = []
        if self.min_distance_A is not None:
            kept.append(f"no two fragments closer than {self.min_distance_A:g} A")
        if self.max_distance_A is not None:
            kept.append(f"none farther than {self.max_distance_A:g} A apart")
        lines = [(f"{'+'.join(self.fragments)} on the sites of the cell: "
                  f"{self.n_tried} placements"
                  + (f" ({', '.join(kept)})" if kept else "")
                  + f", {len(self.candidates)} symmetry-distinct, standing for "
                  f"{self.arrangements}."), "",
                 "| # | sites | fragments | distances (A) | arrangements |",
                 "|---|---|---|---|---|"]
        for k, c in enumerate(self.candidates):
            sites = " + ".join(f"{names.get(s.label, s.label)} ({s.label})"
                               for s in c.sites)
            lines.append(f"| {k:02d} | {sites} | {'+'.join(c.elements)} | "
                         f"{', '.join(f'{d:.2f}' for d in c.distances_A)} | "
                         f"{c.multiplicity} |")
        return "\n".join(lines) + "\n"


def _pair_distances(x, cell, pbc) -> tuple:
    return tuple(float(np.linalg.norm(minimum_image(x[j] - x[i], cell, pbc)))
                 for i, j in itertools.combinations(range(len(x)), 2))


def dissociated_candidates(slab: Atoms, fragments: Sequence[str], *,
                           kinds: Iterable[str] = METAL_SITE_KINDS,
                           operations: Iterable[SymmetryOperation] | None = None,
                           height_A: float | str = "bonded",
                           min_distance_A: float | None = None,
                           max_distance_A: float | None = None,
                           valences: Mapping[str, int] | None = None) -> DissociatedCandidates:
    """Every symmetry-distinct placement of the atoms ``fragments`` (element
    symbols, ``("H", "H")`` for H2) on the sites of ``slab``, one atom per
    site.

    ``kinds`` are the site kinds of :func:`.placement.slab_sites`;
    ``height_A`` goes to :func:`.placement.binding_position`.  A placement
    with two fragments closer than ``min_distance_A`` (a molecule not split)
    or two farther apart than ``max_distance_A`` (pieces no one molecule
    leaves) is not screened.  ``operations`` are the slab's layer operations,
    found when not given.
    """
    from ase import Atoms

    from ..symmetry import surface_operations
    from ..symmetry.site_lattice import SurfaceLattice

    fragments = tuple(fragments)
    if len(fragments) < 2:
        raise ValueError("fragments: two or more atoms, one per site")
    if operations is None:
        operations = surface_operations(slab)
    representatives, every = slab_sites(slab, kinds=kinds, operations=operations,
                                        valences=valences)
    lattice = SurfaceLattice.from_sites(slab.cell, every, operations)
    perms = lattice.supercell_permutations((1, 1))
    cell = np.asarray(slab.cell, float)
    pbc = slab.get_pbc()
    allowed = [k for k, s in enumerate(every) if s.kind in kinds]
    position = {}

    def where(k, element):
        if (k, element) not in position:
            position[k, element] = binding_position(slab, every[k], element,
                                                    height_A=height_A)
        return position[k, element]

    groups, n_tried = {}, 0
    for combo in itertools.combinations(allowed, len(fragments)):
        for order in sorted(set(itertools.permutations(fragments))):
            x = np.array([where(k, e) for k, e in zip(combo, order, strict=True)])
            d = _pair_distances(x, cell, pbc)
            if min_distance_A is not None and min(d) < min_distance_A:
                continue
            if max_distance_A is not None and max(d) > max_distance_A:
                continue
            n_tried += 1
            key = min(tuple(sorted(zip(p[list(combo)].tolist(), order, strict=True)))
                      for p in perms)
            if key in groups:
                groups[key][0] += 1
            else:
                groups[key] = [1, combo, order, x, d]
    candidates, seen = [], {}
    ranked = sorted(groups.values(), key=lambda g: (sorted(g[4]), g[1], g[2]))
    for k, (count, combo, order, x, d) in enumerate(ranked):
        x = x[0] + np.array([minimum_image(y - x[0], cell, pbc) for y in x])
        structure = slab.copy()
        structure += Atoms(list(order), positions=x)
        sites = tuple(every[i] for i in combo)
        name = "+".join(s.label for s in sites) + f"-{min(d):.2f}A"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:              # same sites, as far apart, another way
            name += f"-{seen[name]}"
        candidates.append(DissociatedCandidate(
            label=f"c{k:02d}", name=name, sites=sites, elements=tuple(order),
            structure=structure, distances_A=d, multiplicity=count))
    return DissociatedCandidates(slab, fragments, representatives, every, candidates,
                                 n_tried, min_distance_A, max_distance_A)
