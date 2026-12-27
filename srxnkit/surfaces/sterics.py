r"""How much room a molecule takes on a surface, and how open a place is.

    :func:`adsorption_footprint`       the shadow of one molecule on the surface
    :func:`pairwise_exclusion_radius`  how near two adsorbates come, as the radius of the
                                       hard disk that excludes the same area
    :func:`mean_projected_area`        the shadow averaged over every direction
    :func:`buried_volume`              how much of a sphere about a place is filled
    :func:`approach_solid_angle`       from how many directions a probe gets to a place
    :func:`exposed_atoms`              the atoms nothing hides from above

Molecules are rigid, atoms are hard spheres of ``contact_scale`` times
:func:`~srxnkit.graphs.contacts.contact_radius`, and nothing is weighed by an energy.
A molecule is placed as in :mod:`~srxnkit.surfaces.steric_fit`: what binds at the origin,
the outward axis along +z.

**The radius of a pair.**  Two adsorbates whose binding atoms are a distance ``r`` apart
along the surface have room in a fraction ``f(r)`` of their orientations.  The area each
denies the other is the second virial coefficient of hard bodies in a plane,

.. math:: B_2 = \tfrac12 \int_0^\infty (1 - f(r))\, 2\pi r\, dr .

Two hard disks of radius ``R`` touch at ``2R``, so ``B_2 = 2 pi R**2``, and the radius
given here is the one of the disks with the same ``B_2``,

.. math:: R_\mathrm{eff} = \sqrt{B_2 / 2\pi} ,

which is ``R`` for an atom of radius ``R``.  (``sqrt(B_2 / pi)`` would be ``sqrt(2) R``.)
For two different species it is half the distance at which the equal disks touch: for disks
of ``R_a`` and ``R_b`` their mean.

Every result is the same however the structure is turned, moved or numbered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..graphs.bonds import molecule_bonds
from ..graphs.contacts import CONTACT_SCALE, contact_radius
from ..graphs.relabeling import whole_piece
from ..numerics import (
    check_settings,
    hemisphere_directions,
    kabsch_rotation,
    neighbors_within,
    rotation_about,
    rotation_onto,
    trapezoid,
    union_of_disks,
    unit_vector,
)
from ..validation.verdicts import GuardReport, Severity, Verdict
from .orientations import binding_indices
from .sites import as_site
from .steric_fit import Body, perpendicular_to, random_turns

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

__all__ = ["ApproachConeResult", "BuriedVolumeResult", "ExclusionRadiusMetrics",
           "FootprintMetrics", "adsorption_footprint", "approach_solid_angle",
           "buried_volume", "exposed_atoms", "mean_projected_area",
           "pairwise_exclusion_radius"]

_UP = np.array([0.0, 0.0, 1.0])
#: an effective radius more uncertain than this, relative to itself, is warned about
RADIUS_TOLERANCE = 0.02
#: coordinates this near are the same when a structure is turned to its own frame, A
SAME_PLACE_A = 1e-4
#: atoms nearer to an axis than this do not say how to turn about it, A
OFF_AXIS_A = 0.05
#: pairs of orientations looked at together, for memory
_CHUNK = 250


@dataclass(frozen=True)
class FootprintMetrics:
    """The shadow of a molecule on the surface.

    ``swept_radius_A`` -- of the circle about the binding atom that holds the shadow
    however the molecule spins: the largest distance of an atom from the axis plus its
    radius; ``projected_area_A2`` -- of the shadow, the union of the disks of all atoms,
    exact; ``area_equivalent_radius_A`` -- of the disk of that area; ``height_A`` -- from
    the lowest point of any atom to the highest; ``aspect_ratio`` -- long over short axis
    of the ellipse with the same second moments as the shadow, 1 for a round one.
    """

    swept_radius_A: float
    projected_area_A2: float
    area_equivalent_radius_A: float
    height_A: float
    aspect_ratio: float


@dataclass(frozen=True)
class ExclusionRadiusMetrics:
    """How near two adsorbates come to each other, by the distance ``r`` between their
    binding atoms along the surface.

    ``min_clearance_distance_A`` -- the shortest ``r`` at which one of the orientations
    tried has room; ``free_rotation_distance_A`` -- from here on all have; ``b2_A2`` --
    the excluded area ``B_2 = 1/2 * integral (1 - f) 2 pi r dr``; ``effective_radius_A`` --
    ``sqrt(B_2 / (2 pi))``, the radius of the hard disk with that ``B_2`` (see the
    module); ``distances_A``, ``clear_fractions`` -- ``f(r)`` on a grid from 0 to where it
    is 1; ``verdicts`` -- whether the orientations and that grid are enough.
    """

    min_clearance_distance_A: float
    free_rotation_distance_A: float
    b2_A2: float
    effective_radius_A: float
    distances_A: tuple[float, ...]
    clear_fractions: tuple[float, ...]
    verdicts: GuardReport = field(repr=False, compare=False)


@dataclass(frozen=True)
class BuriedVolumeResult:
    """How much of the sphere of ``sphere_radius_A`` about a place atoms fill.

    ``percent_buried`` -- 0 to 100; ``quadrants`` -- the same for the quarters around
    ``z_axis``, seen against it: +x+y (NE), -x+y (NW), -x-y (SW), +x-y (SE), or ``None``
    without an axis; ``n_contributing_atoms`` -- those that reach into the sphere, every
    periodic image counted.
    """

    percent_buried: float
    quadrants: tuple[float, float, float, float] | None
    sphere_radius_A: float
    n_contributing_atoms: int


@dataclass(frozen=True)
class ApproachConeResult:
    """From where a probe gets to a site: ``open_fraction`` of the half space above it,
    ``open_solid_angle_sr`` the same in steradian (at most ``2 pi``), and
    ``min_clear_tilt_deg``, the angle to the outward normal of the open direction nearest
    to it, ``None`` when none is open."""

    open_fraction: float
    open_solid_angle_sr: float
    min_clear_tilt_deg: float | None


# ---- one frame for a structure, however it is given --------------------------------------

def _rows(x: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """The atoms as whole numbers, sorted: equal for equal structures.  The odd shift
    keeps coordinates such as 0 away from where rounding turns over."""
    rows = np.floor(np.column_stack([x, radii]) / SAME_PLACE_A + 0.377).astype(np.int64)
    return rows[np.lexsort(rows.T[::-1])]


def _first(frames: Iterable[np.ndarray], radii: np.ndarray) -> np.ndarray:
    """The one of ``frames`` whose sorted atoms come first."""
    return min(frames, key=lambda x: _rows(x, radii).ravel().tolist())


def _leading(keys: np.ndarray) -> np.ndarray:
    """The rows of ``keys`` equal to the smallest, as indices."""
    keys = np.floor(keys / SAME_PLACE_A + 0.377).astype(np.int64)
    return np.flatnonzero((keys == keys[np.lexsort(keys.T[::-1])[0]]).all(axis=1))


def _own_azimuth(x: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """``x`` turned about +z to where its own atoms say."""
    across = np.hypot(x[:, 0], x[:, 1])
    off = np.flatnonzero(across > OFF_AXIS_A)
    if not len(off):
        return x
    lead = off[_leading(np.column_stack([across, x[:, 2], radii])[off])]
    return _first((x @ rotation_about(_UP, -np.arctan2(x[i, 1], x[i, 0])).T for i in lead),
                  radii)


def _own_frame(x: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """``x`` turned about the origin to where its own atoms say."""
    away = np.linalg.norm(x, axis=1)
    off = np.flatnonzero(away > OFF_AXIS_A)
    if not len(off):
        return x
    lead = off[_leading(np.column_stack([away, radii])[off])]
    return _first((_own_azimuth(x @ rotation_onto(x[i], _UP).T, radii) for i in lead), radii)


def _whole(molecule: Atoms) -> Atoms:
    """``molecule`` in one piece, when a periodic boundary cuts it."""
    if not np.any(molecule.pbc):
        return molecule
    x = whole_piece(molecule.get_positions(), range(len(molecule)), molecule_bonds(molecule),
                    molecule.cell[:], molecule.pbc)
    if x is None:
        raise ValueError("this is bonded to its own periodic image, and no molecule")
    out = molecule.copy()
    out.set_constraint()
    out.positions[:] = x
    out.pbc = False
    return out


def _radii(symbols: Iterable[str], contact_scale: float) -> np.ndarray:
    check_settings(positive=dict(contact_scale=contact_scale))
    return contact_scale * np.array([contact_radius(s) for s in symbols])


# ---- the room a molecule takes -----------------------------------------------------------

def adsorption_footprint(molecule: Atoms, binding: int | tuple = 0, *,
                         normal: ArrayLike | None = None,
                         contact_scale: float = CONTACT_SCALE) -> FootprintMetrics:
    """The shadow of ``molecule`` on the surface it is bound to by atom ``binding``, or by
    two or more atoms, whose middle is then the anchor.

    ``normal`` -- the outward normal of the surface in the frame of ``molecule``: +z for
    atoms taken from a slab.  By default the molecule stands on its binding atom, the
    rest away from the surface, as :class:`~srxnkit.surfaces.steric_fit.Body` has it.
    ``contact_scale`` -- times the van der Waals radii; 1 for the full shadow, the default
    for how near other molecules come.
    """
    molecule = _whole(molecule)
    if normal is None:
        x = Body.of(molecule, binding).x
    else:
        x = molecule.get_positions()
        x = x - x[list(binding_indices(binding, len(x)))].mean(axis=0)
        x = x @ rotation_onto(np.asarray(normal, float), _UP).T
    radii = _radii(molecule.get_chemical_symbols(), contact_scale)
    shadow = union_of_disks(x[:, :2], radii)
    short, long = np.linalg.eigvalsh(shadow.second_moments)
    return FootprintMetrics(
        swept_radius_A=float((np.hypot(x[:, 0], x[:, 1]) + radii).max()),
        projected_area_A2=shadow.area,
        area_equivalent_radius_A=float(np.sqrt(shadow.area / np.pi)),
        height_A=float((x[:, 2] + radii).max() - (x[:, 2] - radii).min()),
        aspect_ratio=float(np.sqrt(long / short)))


def mean_projected_area(molecule: Atoms, *, contact_scale: float = 1.0,
                        n_directions: int = 64) -> float:
    """The shadow of ``molecule`` averaged over the directions it is looked at from, A^2:
    its collision cross section with a point, in the projection approximation.  A sphere
    of the same shadow has the diameter ``2 * sqrt(area / pi)``."""
    molecule = _whole(molecule)
    radii = _radii(molecule.get_chemical_symbols(), contact_scale)
    x = molecule.get_positions()
    x = _own_frame(x - x.mean(axis=0), radii)
    return float(np.mean([union_of_disks((x @ rotation_onto(u, _UP).T)[:, :2], radii).area
                          for u in hemisphere_directions(n_directions)]))


def _clashes(first: np.ndarray, second: np.ndarray, reach: np.ndarray) -> tuple:
    """Where two bodies clash as the second moves out along +x: for each pair of poses
    the intervals of the distance, joined, ``(pair, start, end)``, all from 0 up.

    Atoms ``p`` and ``q`` nearer than ``d`` are so for ``(r + q_x - p_x)**2 < d**2`` less
    the squares of what lies between them in y and z: an interval of ``r``, known exactly.
    """
    apart = (second[:, None] - first[:, :, None]).reshape(len(first), -1, 3)
    half = reach.ravel() ** 2 - apart[..., 1] ** 2 - apart[..., 2] ** 2
    width = np.sqrt(np.maximum(half, 0.0))
    start = np.maximum(-apart[..., 0] - width, 0.0)
    end = np.where(half > 0.0, np.maximum(-apart[..., 0] + width, 0.0), 0.0)
    start = np.where(end > 0.0, start, np.inf)            # no clash: after all others
    order = np.argsort(start, axis=1)
    start, end = np.take_along_axis(start, order, 1), np.take_along_axis(end, order, 1)
    reached = np.maximum.accumulate(end, axis=1)
    opens = np.isfinite(start)
    opens[:, 1:] &= start[:, 1:] > reached[:, :-1]
    last = np.ones_like(opens)                            # the last before the next opens
    last[:, :-1] = opens[:, 1:] | ~np.isfinite(start[:, 1:])
    last &= np.isfinite(start)
    pair, at = np.nonzero(opens)
    ends = np.nonzero(last & (np.cumsum(last, axis=1) <= opens.sum(axis=1)[:, None]))
    return pair, start[pair, at], reached[ends]


def _exclusion_verdicts(excluded: np.ndarray, distances: np.ndarray,
                        clear: np.ndarray) -> GuardReport:
    """Whether enough orientations were tried, and whether the profile is fine enough."""
    b2 = excluded.mean()
    spread = float(excluded.std() / np.sqrt(len(excluded)) / (2.0 * b2)) if b2 > 0.0 else 0.0
    from_grid = np.pi * trapezoid((1.0 - clear) * distances, distances)
    grid = float(abs(from_grid / b2 - 1.0)) if b2 > 0.0 else 0.0
    limit = f"below {RADIUS_TOLERANCE}"
    return GuardReport("exclusion radius").extend([
        Verdict("sterics.orientations",
                Severity.PASS if spread <= RADIUS_TOLERANCE else Severity.WARN,
                "relative standard error of the effective radius over the orientations",
                spread, limit,
                blind_to="the two distances are the extremes of the orientations tried: more "
                         "of them bring the first down and the second up"),
        Verdict("sterics.radial_grid",
                Severity.PASS if grid <= RADIUS_TOLERANCE else Severity.WARN,
                "B_2 from the profile against the exact radial integral", grid, limit,
                interpretation="B_2 and the radius do not use the profile; raise n_distances "
                               "to integrate it yourself",
                blind_to="other conformers, and surfaces that hold the two at an angle")])


def pairwise_exclusion_radius(species_a: Atoms, species_b: Atoms | None = None, *,
                              binding_a: int | tuple = 0, binding_b: int | tuple = 0,
                              axis_a: ArrayLike | None = None,
                              axis_b: ArrayLike | None = None, height_offset_A: float = 0.0,
                              contact_scale: float = CONTACT_SCALE,
                              max_tilt_deg: float = 15.0, n_orientations: int = 2000,
                              n_distances: int = 201, seed: int = 0) -> ExclusionRadiusMetrics:
    """How near two adsorbates come: ``species_a`` and ``species_b``, or two of the first.

    Each is what is there: the fragment that is bound, or the whole molecule on its way
    in.  It stands on its atom ``binding_a`` or ``binding_b``, or on two, with ``axis_a``
    or ``axis_b``, a direction in the molecule, away from the surface (default: the rest
    of the molecule).  Both spin freely and tilt by up to ``max_tilt_deg``, uniformly and
    independently, ``n_orientations`` pairs of them.  ``height_offset_A`` -- how much
    higher the binding atom of the second is, as that of a molecule not bound yet.

    For each pair of orientations the distances at which they clash are found exactly;
    ``n_distances`` is the grid of the profile and no part of the radius.  The convention
    of the radius is in the module docstring.  A species that lies over the other's
    binding atom and leaves room beneath counts as clear there.
    """
    check_settings(not_negative=dict(max_tilt_deg=max_tilt_deg),
                   positive=dict(n_orientations=n_orientations, n_distances=n_distances - 1))
    if not np.isfinite(height_offset_A):
        raise ValueError("height_offset_A must be finite")
    bodies = [Body.of(_whole(species_a), binding_a, axis_a)]
    bodies.append(bodies[0] if species_b is None and (binding_b, axis_b) == (0, None)
                  else Body.of(_whole(species_a if species_b is None else species_b),
                               binding_b, axis_b))
    radii = [_radii(b.symbols, contact_scale) for b in bodies]
    x = [_own_azimuth(b.x, r) for b, r in zip(bodies, radii)]
    rng = np.random.default_rng(seed)
    turns = [random_turns(rng, int(n_orientations), max_tilt_deg) for _ in bodies]
    reach = radii[0][:, None] + radii[1]
    pairs, starts, ends = [], [], []
    for k in range(0, int(n_orientations), _CHUNK):
        first, second = (y @ t[k:k + _CHUNK].transpose(0, 2, 1) for y, t in zip(x, turns))
        pair, start, end = _clashes(first, second + [0.0, 0.0, height_offset_A], reach)
        pairs.append(pair + k)
        starts.append(start)
        ends.append(end)
    pair, start, end = (np.concatenate(a) for a in (pairs, starts, ends))
    n = int(n_orientations)
    excluded = 0.5 * np.pi * np.bincount(pair, end**2 - start**2, minlength=n)
    opening = np.zeros(n)                       # where each first has room
    touching = start == 0.0
    opening[pair[touching]] = end[touching]
    free = float(end.max(initial=0.0))
    distances = np.linspace(0.0, free if free > 0.0 else 1.0, int(n_distances))
    clear = 1.0 - (np.searchsorted(np.sort(start), distances, side="left")
                   - np.searchsorted(np.sort(end), distances, side="right")) / n
    clear[0] = 1.0 - touching.sum() / n
    b2 = float(excluded.mean())
    return ExclusionRadiusMetrics(
        float(opening.min()), free, b2, float(np.sqrt(b2 / (2.0 * np.pi))),
        tuple(distances.tolist()), tuple(clear.tolist()),
        _exclusion_verdicts(excluded, distances, clear))


# ---- the room a place has ----------------------------------------------------------------

def _place(atoms: Atoms, where: Any) -> tuple:
    """``(position, outward direction, the atom that is there or None)``."""
    if isinstance(where, (int, np.integer)) and not isinstance(where, bool):
        if not 0 <= where < len(atoms):
            raise ValueError(f"there is no atom {where}")
        return atoms.get_positions()[where], _UP, int(where)
    if isinstance(where, (np.ndarray, list, tuple)) and np.shape(where) == (3,):
        at = np.asarray(where, float)
        if not np.isfinite(at).all():
            raise ValueError("a place must be finite")
        return at, _UP, None
    site = as_site(where, atoms)
    return site.position, site.direction, None


def _around(atoms: Atoms, at: np.ndarray, radii: np.ndarray, cutoff: float,
            exclude: Iterable[int], center: int | None) -> tuple:
    """``(from at, radii)`` of the atoms within ``cutoff`` of ``at``, every image, without
    those of ``exclude`` and without the atom ``center`` itself."""
    n = len(atoms)
    left_out = np.array(sorted({int(i) for i in exclude}), int)
    if len(left_out) and not 0 <= left_out[0] <= left_out[-1] < n:
        raise ValueError(f"exclude must be of the {n} atoms given")
    x = np.vstack([atoms.get_positions(), at])
    _, j, shift = neighbors_within(x, cutoff, cell=atoms.cell[:] if any(atoms.pbc) else None,
                                   pbc=atoms.pbc, of=[n])
    y = x[j] + shift - at
    keep = (j != n) & ~np.isin(j, left_out)
    if center is not None:
        keep &= (j != center) | (np.linalg.norm(y, axis=1) > OFF_AXIS_A)
    return y[keep], radii[j[keep]]


def buried_volume(atoms: Atoms, center: Any, *, radius_A: float = 3.5,
                  exclude: Iterable[int] = (), contact_scale: float = 1.0,
                  grid_spacing_A: float = 0.1, z_axis: ArrayLike | None = None,
                  x_axis: ArrayLike | None = None) -> BuriedVolumeResult:
    """The part of a sphere of ``radius_A`` about ``center`` that atoms fill, in percent,
    as L. Falivene, L. Cavallo and others define it (Nat. Chem. 11, 872, 2019,
    doi:10.1038/s41557-019-0319-5).

    ``center`` -- an atom, which is not counted itself, a point, or a record of a site.
    ``exclude`` -- atoms to leave out, such as the metal's other ligands.  Published
    numbers are mostly without hydrogen and with radii widened by 1.17: exclude the
    hydrogens and pass ``contact_scale=1.17`` to compare.  ``grid_spacing_A`` -- of the
    points that are counted.  ``z_axis`` -- also give the four quarters around this
    direction, +x along ``x_axis`` or, without it, along the x axis of ``atoms``.
    """
    check_settings(positive=dict(radius_A=radius_A, grid_spacing_A=grid_spacing_A))
    if grid_spacing_A > radius_A / 5.0:
        raise ValueError("grid_spacing_A is too coarse for the sphere")
    if x_axis is not None and z_axis is None:
        raise ValueError("x_axis needs a z_axis")
    radii = _radii(atoms.get_chemical_symbols(), contact_scale)
    at, _, atom = _place(atoms, center)
    y, r = _around(atoms, at, radii, radius_A + float(radii.max(initial=0.1)), exclude, atom)
    near = np.linalg.norm(y, axis=1) < radius_A + r
    y, r = y[near], r[near]
    ticks = (np.arange(np.ceil(radius_A / grid_spacing_A)) + 0.5) * grid_spacing_A
    ticks = np.concatenate([-ticks[::-1], ticks])
    grid = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[(grid**2).sum(axis=1) < radius_A**2]
    filled = np.zeros(len(grid), bool)
    own = _own_frame(y, r)
    for a, radius in zip(own, r):                 # a point just on a sphere is outside
        filled |= ((grid - a) ** 2).sum(axis=1) < radius**2 - 1e-9
    quadrants = None
    if z_axis is not None:
        up = unit_vector(z_axis, "z_axis")
        side = perpendicular_to(up, np.asarray([1.0, 0.0, 0.0] if x_axis is None else x_axis,
                                               float))
        quadrants = _quarters(grid, filled, _back(own, y), up, side)
    return BuriedVolumeResult(100.0 * float(filled.mean()), quadrants, float(radius_A), len(y))


def _back(own: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The proper rotation that takes ``own`` to ``y``."""
    return kabsch_rotation(own, y)[0] if len(y) else np.eye(3)


def _quarters(grid: np.ndarray, filled: np.ndarray, back: np.ndarray, up: np.ndarray,
              side: np.ndarray) -> tuple:
    """Percent filled of the points in each quarter around ``up``."""
    x, y = grid @ (back.T @ side), grid @ (back.T @ np.cross(up, side))
    quarters = [(x >= 0) & (y >= 0), (x < 0) & (y >= 0), (x < 0) & (y < 0), (x >= 0) & (y < 0)]
    return tuple(100.0 * float(filled[q].mean()) for q in quarters)


def approach_solid_angle(atoms: Atoms, site: Any, *, probe_radius_A: float = 1.5,
                         n_rays: int = 256, contact_scale: float = CONTACT_SCALE,
                         normal: ArrayLike | None = None, exclude: Iterable[int] = (),
                         reach_A: float = 10.0) -> ApproachConeResult:
    """From which directions above ``site`` a ball of ``probe_radius_A`` gets to it in a
    straight line.

    ``site`` -- an atom, on which the ball then rests; or a point or a record of a site,
    where the center of the ball is, so give a place it can be at.  The outward normal is
    the direction of the record, and +z for the others, unless ``normal`` is given.
    ``n_rays`` directions share the half space above evenly.  One is closed when the ball
    on its way passes an atom nearer than ``probe_radius_A`` plus ``contact_scale`` times
    the radius of the atom.  Only atoms ahead count: what the ball touches at the start and
    moves away from, the atom that holds it and the surface below, closes nothing.
    Atoms whose centers are beyond ``reach_A`` are left out, so that a flat surface does not
    close every low angle.
    """
    check_settings(positive=dict(reach_A=reach_A), not_negative=dict(probe_radius_A=probe_radius_A))
    radii = _radii(atoms.get_chemical_symbols(), contact_scale)
    at, up, atom = _place(atoms, site)
    up = unit_vector(up if normal is None else normal, "the normal")
    if atom is not None:
        at = at + (radii[atom] + probe_radius_A) * up
    y, r = _around(atoms, at, radii, reach_A, exclude, None)
    y = _own_azimuth(y @ rotation_onto(up, _UP).T, r)
    rays = np.vstack([_UP, hemisphere_directions(n_rays)])
    ahead = rays @ y.T
    beside = (y**2).sum(axis=1) - ahead**2
    closed = ((ahead > 1e-9) & (beside < (r + probe_radius_A) ** 2 - 1e-9)).any(axis=1)
    open_fraction = float((~closed[1:]).mean())
    tilts = np.degrees(np.arccos(np.clip(rays[~closed, 2], -1.0, 1.0)))
    return ApproachConeResult(open_fraction, 2.0 * np.pi * open_fraction,
                              float(tilts.min()) if len(tilts) else None)


def exposed_atoms(atoms: Atoms, among: Sequence[int] | None = None, *,
                  above_A: float = 0.5, contact_scale: float = 1.0) -> np.ndarray:
    """Which atoms of a slab are seen from above (+z), as indices: no other whose center is
    more than ``above_A`` higher covers their center with its disk.  ``among`` -- look at
    these only, as if the others were not there; default: all."""
    check_settings(not_negative=dict(above_A=above_A))
    index = np.arange(len(atoms)) if among is None else np.array(sorted(set(among)), int)
    if not len(index):
        return index
    x = atoms.get_positions()[index]
    symbols = np.array(atoms.get_chemical_symbols())[index]
    radii = _radii(symbols, contact_scale)
    flat, pbc = x * [1.0, 1.0, 0.0], (*atoms.pbc[:2], False)
    i, j, shift = neighbors_within(flat, float(radii.max()), cell=atoms.cell[:], pbc=pbc)
    apart = np.linalg.norm(flat[j] + shift - flat[i], axis=1)
    hidden = np.zeros(len(index), bool)
    for low, high in ((i, j), (j, i)):
        hidden[low[(x[high, 2] > x[low, 2] + above_A) & (apart < radii[high])]] = True
    return index[~hidden]
