"""Starting configurations of an adsorbate: every distinct conformer, binding atom
and orientation on one site of every orbit, reduced by the site's operations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import parallel_map
from .orientations import (
    binding_indices,
    mirror_image,
    orientations,
    same_arrangement,
    site_azimuths,
    site_frame,
    site_rotations,
)
from .placement import place_molecule, site_axis

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation
    from .sites import Site

__all__ = ["binding_alternatives", "enumerate_starts"]

#: atoms to put down -- those of the molecule, for each conformer, binding atom and
#: site -- from which on other processes are started: one took 7 to 30 ms, starting
#: processes a second.  Few sites are much work for a large molecule: ethanol by any
#: atom on the 14 sites of Cu(211) took 34 s, water on the 4 of Cu(111) 0.3 s
LEAST_PLACED = 200


def _binding_choices(binding, n_mol) -> list:
    """The alternatives to put down: atom indices, or tuples of them for a
    group bound eta-n.  ``binding`` is one index, ``"all"``, or a list
    of alternatives -- ``[0, 3]`` two atoms tried in turn, ``[(0, 1, 2, 3, 4)]``
    one five-atom ring bound as a whole."""
    if isinstance(binding, str):
        if binding != "all":
            raise ValueError(f"binding {binding!r}: an index, a list of "
                             f"them (tuples for groups), or 'all'")
        return list(range(n_mol))
    choices = [binding] if np.isscalar(binding) else list(binding)
    out = []
    for choice in choices:
        group = binding_indices(choice, n_mol)
        out.append(group[0] if len(group) == 1 else group)
    return list(dict.fromkeys(out))


def binding_alternatives(binding: int | str | Sequence[int], n_atoms: int) -> list:
    """The alternatives ``binding`` asks for: an atom's index, a tuple of them
    (one group, bound as a whole), a list of such alternatives, or ``"all"``."""
    return _binding_choices([binding] if isinstance(binding, tuple) else binding, n_atoms)


def _binding_label(binding, symbols) -> str:
    if isinstance(binding, tuple):
        return f"eta{len(binding)}-" + ".".join(str(b) for b in binding)
    return f"{symbols[binding]}{binding}"


def enumerate_starts(clean: Atoms, representatives: Sequence[Site],
                     operations: Iterable[SymmetryOperation],
                     conformers: Sequence[tuple], binding: Sequence,
                     tilts_deg: Sequence[float] = (0.0,),
                     azimuth_step_deg: float | str | None = None,
                     height_A: float | str = 2.0, bond_length_A: float | None = None,
                     every_site: Sequence[Site] | None = None,
                     n_workers: int = 1) -> tuple:
    """One start per symmetry-distinct arrangement on every representative site.

    ``representatives`` are :class:`~srxnkit.surfaces.sites.Site` records
    of any kind (:func:`.placement.slab_sites`); the orientations are
    measured from each site's direction.  ``conformers`` are ``(index,
    Atoms)`` pairs of distinct gas minima and ``binding`` the molecule atoms
    to put down.  ``azimuth_step_deg="sites"`` turns the molecule toward the
    nearest site of every orbit of ``every_site`` instead of a fixed step
    (:func:`.orientations.site_azimuths`).  On a site with a mirror, a
    conformer that is the mirror image of one already tried is skipped: its
    every start is a mirror image of one of that conformer's.  Returns ``(starts,
    n_candidates)``; each start is a dict with its label, site, conformer,
    binding atom, orientation and placed structure.  ``n_workers`` processes
    share out the sites.
    """
    by_sites = isinstance(azimuth_step_deg, str)
    if by_sites and (azimuth_step_deg != "sites" or every_site is None):
        raise ValueError(f"azimuth_step_deg {azimuth_step_deg!r}: a step in degrees, "
                         f"None, or 'sites' with every_site given")
    # what a site costs goes with how often a molecule is put there, and its size
    each = sum(len(atoms) for _, atoms in conformers) * len(binding)
    grid = None if by_sites else orientations(tilts_deg, azimuth_step_deg)
    found = parallel_map(
        _starts_on_site, representatives, clean, operations, conformers, binding, tilts_deg,
        grid, every_site, dict(height_A=height_A, bond_length_A=bond_length_A),
        n_workers=n_workers, min_items=max(2, math.ceil(LEAST_PLACED / max(each, 1))))
    # the site as it was given, not the copy another process made of it
    starts = [{**start, "site": site} for site, (some, _) in zip(representatives, found)
              for start in some]
    return starts, sum(n for _, n in found)


def _starts_on_site(clean, operations, conformers, binding, tilts_deg, grid, every_site,
                    placing, site) -> tuple[list, int]:
    """:func:`enumerate_starts` on one site; ``grid`` -- the orientations, or
    ``None``: toward the sites around it."""
    starts, n_candidates = [], 0
    rotations = site_rotations(site, operations, clean.cell)
    axis = site_axis(site)
    if grid is None:
        grid = orientations(tilts_deg, azimuths_deg=site_azimuths(
            site, every_site, clean.cell, axis))
    kept = []
    improper = any(np.linalg.det(w) < 0 for w in rotations)
    tried = []
    for k, molecule in conformers:
        symbols = molecule.get_chemical_symbols()
        if improper and any(mirror_image(m.get_positions(), molecule.get_positions(),
                                         symbols) for m in tried):
            continue
        tried.append(molecule)
        for b in binding:
            frame = site_frame(molecule.get_positions(), b, symbols)
            for o in grid:
                n_candidates += 1
                x = frame @ o.rotation().T @ axis.T
                if any(same_arrangement(y, x, symbols, rotations) for y in kept):
                    continue
                kept.append(x)
                parts = [site.label]
                if len(conformers) > 1:
                    parts.append(f"c{k}")
                if len(binding) > 1 or isinstance(b, tuple):
                    parts.append(_binding_label(b, symbols))
                if len(grid) > 1:
                    parts.append(f"t{o.tilt_deg:g}_a{o.azimuth_deg:.4g}"
                                 + (f"_s{o.spin_deg:g}" if o.tilt_deg else ""))
                starts.append(dict(
                    label="_".join(parts), site=site, conformer=k,
                    binding=b, orientation=o,
                    structure=place_molecule(clean, molecule, site, binding=b,
                                             orientation=o, **placing)))
    return starts, n_candidates
