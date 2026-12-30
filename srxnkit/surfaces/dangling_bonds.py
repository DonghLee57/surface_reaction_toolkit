"""Dangling bonds of a covalent surface: which atoms lack bonds, and where
the missing bonds point.

On a metal the places a molecule binds are the top, bridge and hollow
positions of the outer layer (:mod:`.adsorption_sites`); on a hydroxylated oxide
they are bonded groups (:mod:`.functional_groups`).  On a covalent surface
that has been cut and not yet terminated -- Si(100), Ge, GaAs, a nitride, an
oxide before hydroxylation -- they are the bonds the cut broke: an atom with
fewer bonds than its valence has a *direction* in which the missing bond
points, and that direction, not a height above the layer, is where a
terminating atom or a precursor goes.

**Directions.**  An atom with ``k`` bonds and ``m`` missing has ``k + m``
electron domains.  The ideal arrangement of that many domains -- linear,
trigonal planar, tetrahedral, trigonal bipyramidal, octahedral -- is rotated
onto the ``k`` bonds that exist (Kabsch, over every assignment of bonds to
vertices), and the ``m`` vertices left over are the dangling bonds.  This is
one rule for every case, where hand-written cases ("one missing: opposite the
others", "two missing on two bonds: tetrahedral") cover some and guess at the
rest.  The fit residual is returned (``misfit_deg``): a large one means the
existing bonds are far from the arrangement the valence implies -- a
reconstructed or strained site, or a valence that is wrong for this atom.

When the existing bonds lie on one line (one bond, or two opposite ones) the
rotation about that line is not fixed by them.  For an atom hanging from a
single bond the neighbor's other bonds fix it: in the diamond and
zinc-blende structures the bonds at the two ends of every bond are
*staggered* (60 degrees apart seen along the bond), which puts the dangling
bonds exactly where the missing crystal would continue; across the c-axis
bond of wurtzite they are *eclipsed*.  ``conformation`` chooses, staggered by
default.  Where nothing fixes the rotation (no neighbor bonds, two opposite
bonds) it is chosen to point the dangling bonds as far out of the surface as
possible and then deterministically.  ``azimuth`` records which of these set
it -- ``"bonds"``, ``"staggered"``, ``"eclipsed"`` or ``"convention"`` -- so a
caller knows when the azimuth is an assumption or a convention rather than a
result.

**Bonds** are the same rule as :mod:`srxnkit.graphs.bonds`, :mod:`.functional_groups`
and adsorption placement: covalent radii times ``scale``, nearest periodic
image; two metal atoms that both hold a non-metal are not bonded to each other.  **Valences** are an input.  :data:`srxnkit.graphs.elements.TYPICAL_VALENCE` holds the usual
covalent valence of main-group elements, and the elements of a tetrahedral
crystal (GaAs, InAs, GaN, ZnO) want four, as its interior shows; anything else -- a transition metal,
or a main-group element in an unusual state -- must be given, and an element
without one is refused rather than guessed.

**Symmetry.**  A layer operation maps atoms onto atoms and rotates
directions; two dangling bonds are equivalent when an operation sends one atom
onto the other *and* one direction onto the other.  An atom with two dangling
bonds can therefore carry two inequivalent ones, or one orbit of two.

ASE is imported lazily, for covalent radii only.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from math import comb
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import (
    BOND_SCALE,
    bond_lengths,
    bond_pairs,
    covalent_distance,
    covalent_radius,
    radii_of,
)
from ..graphs.elements import TYPICAL_VALENCE, is_metal
from ..numerics import (
    check_positions,
    kabsch_rotation,
    minimum_image,
    reduced_lattice,
    rotation_about,
)
from ..symmetry import orbits

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms
    from numpy.typing import ArrayLike

    from ..symmetry.operations import SymmetryOperation

__all__ = [
    "IDEAL_DOMAINS",
    "DanglingBond",
    "bond_permutations",
    "distinct_choices",
    "find_dangling_bonds",
    "passivate",
    "probe_position",
    "undercoordinated_atoms",
    "vsepr_directions",
]

_T = 1.0 / np.sqrt(3.0)
_S = np.sqrt(3.0) / 2.0

#: unit vectors of the ideal arrangement of 1-6 electron domains
IDEAL_DOMAINS = {
    1: np.array([[0.0, 0.0, 1.0]]),
    2: np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
    3: np.array([[1.0, 0.0, 0.0], [-0.5, _S, 0.0], [-0.5, -_S, 0.0]]),
    4: np.array([[_T, _T, _T], [_T, -_T, -_T], [-_T, _T, -_T], [-_T, -_T, _T]]),
    5: np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0],
                 [-0.5, _S, 0.0], [-0.5, -_S, 0.0]]),
    6: np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0],
                 [0, 0, 1.0], [0, 0, -1.0]]),
}


@dataclass
class DanglingBond:
    """One missing bond of one atom."""

    atom: int
    symbol: str
    direction: np.ndarray            # (3,) unit vector, from the atom outward
    bonded: int                      # bonds the atom has
    missing: int                     # bonds it lacks, this one included
    misfit_deg: float                # RMS angle between its bonds and the ideal arrangement
    azimuth: str                     # what fixed the rotation: bonds | staggered | eclipsed | convention
    orbit: int = -1
    multiplicity: int = 1            # equivalent dangling bonds per cell, this one included
    depth_A: float = 0.0             # below the outermost atom on its side
    label: str = field(default="")


def vsepr_directions(bonds: Sequence[ArrayLike], missing: int,
                     outward: ArrayLike = (0.0, 0.0, 1.0),
                     reference: ArrayLike = (1.0, 0.0, 0.0), *,
                     neighbor_bonds: Iterable[ArrayLike] | None = None,
                     conformation: str = "staggered") -> dict:
    """Directions of ``missing`` bonds of an atom whose existing bonds point
    along ``bonds`` (k, 3), not necessarily normalized.

    Returns ``{'directions' (missing, 3), 'misfit_deg', 'azimuth'}``.  Where the
    existing bonds leave the rotation about their line free: with one bond and
    ``neighbor_bonds`` (the bonds of the atom at its other end, that one
    excluded) the rotation is ``conformation`` -- ``"staggered"`` or
    ``"eclipsed"`` relative to them; otherwise the dangling bonds point as far
    along ``outward`` as possible, and ``reference`` (an in-plane direction)
    breaks any tie, so the result is reproducible.
    """
    if conformation not in ("staggered", "eclipsed"):
        raise ValueError("conformation must be 'staggered' or 'eclipsed'")
    b = np.asarray(bonds, float).reshape(-1, 3)
    missing = int(missing)
    if missing < 1:
        raise ValueError("missing must be at least 1")
    total = len(b) + missing
    if total > 6:
        raise ValueError(f"{len(b)} bonds and {missing} missing make {total} "
                         "domains; arrangements of more than 6 are not tabulated")
    norms = np.linalg.norm(b, axis=1) if len(b) else np.zeros(0)
    if np.any(norms < 1e-9):
        raise ValueError("a bond vector of zero length")
    u = b / norms[:, None] if len(b) else b
    ideal = IDEAL_DOMAINS[total]
    out = np.asarray(outward, float) / np.linalg.norm(outward)

    fits = []
    for chosen in itertools.permutations(range(total), len(u)):
        if len(u) == 0:
            rotation, rank_ok = np.eye(3), False
        else:
            rotation, sv = kabsch_rotation(ideal[list(chosen)], u)
            rank_ok = len(u) >= 2 and sv[1] > 1e-6 * max(sv[0], 1e-12)
        fitted = ideal[list(chosen)] @ rotation.T if len(u) else u
        residual = float(np.sum((fitted - u) ** 2)) if len(u) else 0.0
        rest = [i for i in range(total) if i not in chosen]
        outwardness = float(np.sum(ideal[rest] @ rotation.T @ out))
        fits.append((residual, -outwardness, chosen, rotation, rank_ok))
    # Equally good fits are mirror images: three coplanar bonds fit a
    # tetrahedron with its free vertex above the plane or below it.  The one
    # pointing out of the surface is the dangling bond; the other points into
    # the slab, where nothing could reach it.
    least = min(f[0] for f in fits)
    tied = [f for f in fits if f[0] <= least + 1e-8 * max(1.0, least)]
    residual, _, chosen, rotation, determined = min(tied, key=lambda f: f[1])
    rest = [i for i in range(total) if i not in chosen]
    azimuth = "bonds" if determined else "convention"
    others = (np.asarray(neighbor_bonds, float).reshape(-1, 3)
              if neighbor_bonds is not None else np.zeros((0, 3)))

    if not determined and len(u) == 1 and len(others):
        # Seen along the bond, compare the azimuths of the dangling bonds with
        # those of the neighbor's other bonds: staggered maximizes the
        # smallest separation, eclipsed minimizes it.
        axis = u[0]
        def azimuths(vectors):
            projected = vectors - np.outer(vectors @ axis, axis)
            keep = np.linalg.norm(projected, axis=1) > 1e-6
            return projected[keep] / np.linalg.norm(projected[keep], axis=1)[:, None]
        theirs = azimuths(others)
        if len(theirs):
            sign = 1.0 if conformation == "staggered" else -1.0
            candidates = []
            for step in range(720):
                spun = rotation_about(axis, np.pi * step / 360.0) @ rotation
                mine = azimuths(ideal[rest] @ spun.T)
                if not len(mine):
                    break
                separation = float(np.min(np.arccos(np.clip(mine @ theirs.T, -1, 1))))
                d = ideal[rest] @ spun.T
                candidates.append((round(sign * separation, 6),
                                   round(float(np.sum(d @ out)), 9), -step, spun))
            if candidates:
                rotation = max(candidates, key=lambda c: c[:3])[3]
                determined, azimuth = True, conformation

    if not determined:
        # The bonds fix at most an axis: spin about it to point the dangling
        # bonds out of the surface; break remaining ties with ``reference``.
        if len(u):
            axis = u[0]
        else:
            # no bonds at all: put the first domain along the normal
            rotation, _ = kabsch_rotation(ideal[[0]] if total > 1 else ideal, out[None, :])
            axis = out
            rest = list(range(total))
        ref = np.asarray(reference, float)
        candidates = []
        for step in range(720):
            spun = rotation_about(axis, np.pi * step / 360.0) @ rotation
            d = ideal[rest] @ spun.T
            candidates.append((round(float(np.sum(d @ out)), 9),
                               round(float(d[0] @ ref), 9), -step, spun))
        rotation = max(candidates, key=lambda c: c[:3])[3]

    directions = ideal[rest] @ rotation.T
    fitted = ideal[list(chosen)] @ rotation.T if len(u) else u
    if len(u):
        cosines = np.clip(np.sum(fitted * u, axis=1), -1.0, 1.0)
        misfit = float(np.degrees(np.sqrt(np.mean(np.arccos(cosines) ** 2))))
    else:
        misfit = 0.0
    return {"directions": directions, "misfit_deg": misfit, "azimuth": azimuth}


def _arrays(atoms):
    return (check_positions(atoms.get_positions()), atoms.get_chemical_symbols(),
            np.asarray(atoms.get_cell(), float), np.asarray(atoms.get_pbc(), bool))


def _neighbors(positions, symbols, cell, pbc, scale, radii):
    """``{atom: [(neighbor, vector to it)]}``, one entry per bond: in a small
    cell an atom is bonded to several images of the same neighbor."""
    n = len(symbols)
    longest = scale * bond_lengths(sorted(set(symbols)), radii=radii).max(initial=0.0)
    cell = reduced_lattice(cell, pbc)    # long vectors would ask for many copies
    repeats = [1, 1, 1]
    for k in range(3):
        if pbc[k]:
            height = abs(np.linalg.det(cell)) / np.linalg.norm(
                np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
            # wide enough that no two images of an atom are both within reach
            repeats[k] = int(np.ceil(2.0 * longest / height))
    shifts = [np.array(m) @ cell for m in itertools.product(*map(range, repeats))]
    x = np.concatenate([positions + t for t in shifts])
    wide = cell * np.array(repeats)[:, None]
    found = {i: [] for i in range(n)}
    for i, j in bond_pairs(x, list(symbols) * len(shifts), wide, pbc, scale=scale,
                           radii=radii):
        d = minimum_image(x[j] - x[i], wide, pbc)
        if i < n:
            found[i].append((j % n, d))
        if j < n:
            found[j].append((i % n, -d))
    # the metal atoms of an oxide are near each other, by their radii, but
    # bonded through the oxygen
    held = {i for i in range(n) if is_metal(symbols[i])
            and any(not is_metal(symbols[j]) and symbols[j] != "H" for j, _ in found[i])}
    return {i: [(j, d) for j, d in some if i not in held or j not in held]
            for i, some in found.items()}


def _bonds_wanted(symbols, found, valences) -> dict:
    """``{element: bonds}``: the usual valences, four for the elements of a
    tetrahedral crystal, then what the caller gives.

    In GaAs or ZnO each atom has four bonds, one of them or more dative, so
    an atom with three has lost one although its valence is met.  The slab
    shows which case it is: an element belongs to such a crystal when its
    most-bonded atoms have four neighbors, hydrogen left out, and so do those
    of every element it is bonded to.  Silica (O has two), alumina (Al has
    six) and hexagonal BN (three) do not.
    """
    most, partners = {}, {}
    for i, s in enumerate(symbols):
        heavy = [symbols[j] for j, _ in found[i] if symbols[j] != "H"]
        most[s] = max(most.get(s, 0), len(heavy))
        partners.setdefault(s, set()).update(heavy)
    four = {s: 4 for s, count in most.items()
            if s != "H" and count == 4 and all(most[t] == 4 for t in partners[s])}
    return {**TYPICAL_VALENCE, **four, **(valences or {})}


def undercoordinated_atoms(atoms: Atoms, *, valences: Mapping[str, int] | None = None,
                           scale: float = BOND_SCALE,
                           radii: dict | None = None) -> list:
    """Every atom with fewer bonds than its valence, on either side and at any
    depth: ``[(index, symbol, bonded, missing, depth_A, side)]``.

    ``depth_A`` is below the outermost atom on the atom's own side of the
    slab's midplane.  Elements without a valence are left out; this is the
    inventory a check of subsurface undercoordination reads, not a selection
    of sites.
    """
    x, symbols, cell, pbc = _arrays(atoms)
    found = _neighbors(x, symbols, cell, pbc, scale, radii)
    table = _bonds_wanted(symbols, found, valences)
    mid = float(x[:, 2].mean())
    top, bottom = float(x[:, 2].max()), float(x[:, 2].min())
    out = []
    for i, s in enumerate(symbols):
        if s not in table:
            continue
        missing = int(table[s]) - len(found[i])
        if missing > 0:
            side = "top" if x[i, 2] >= mid else "bottom"
            depth = top - x[i, 2] if side == "top" else x[i, 2] - bottom
            out.append((i, s, len(found[i]), missing, float(depth), side))
    return out


def find_dangling_bonds(atoms: Atoms, *, valences: Mapping[str, int] | None = None,
                        side: str = "top", depth_A: float = 2.0,
                        elements: Iterable[str] | None = None,
                        operations: Iterable[SymmetryOperation] | None = None,
                        scale: float = BOND_SCALE, radii: dict | None = None,
                        min_outward: float = 0.0, tol_deg: float = 5.0,
                        conformation: str = "staggered") -> list:
    """Dangling bonds of the atoms within ``depth_A`` of the outermost atom on
    ``side`` (``"top"``, ``"bottom"`` or ``"both"``).

    ``valences`` overrides or extends :data:`srxnkit.graphs.elements.TYPICAL_VALENCE` and the four
    bonds of a tetrahedral crystal's elements; an element in
    that layer with no valence raises, naming it.  ``elements`` restricts the
    search to those elements.  A dangling bond whose component along the
    outward normal is not above ``min_outward`` points into the slab and is
    dropped: nothing can reach it from the gas.  ``conformation`` fixes the
    azimuth of an atom hanging from one bond (:func:`vsepr_directions`):
    ``"staggered"`` for diamond and zinc-blende, ``"eclipsed"`` across the
    c-axis bond of wurtzite.  Equivalent bonds share an orbit under
    ``operations`` (:func:`srxnkit.symmetry.layer_operations` of the slab),
    found from the slab when not given; ``()`` makes each bond its own.
    """
    if side not in ("top", "bottom", "both"):
        raise ValueError("side must be top, bottom or both")
    x, symbols, cell, pbc = _arrays(atoms)
    wanted = None if elements is None else set(elements)
    found = _neighbors(x, symbols, cell, pbc, scale, radii)
    table = _bonds_wanted(symbols, found, valences)
    mid = float(x[:, 2].mean())
    top, bottom = float(x[:, 2].max()), float(x[:, 2].min())
    sides = ("top", "bottom") if side == "both" else (side,)

    candidates, unknown = [], set()
    for i, s in enumerate(symbols):
        if wanted is not None and s not in wanted:
            continue
        here = "top" if x[i, 2] >= mid else "bottom"
        if here not in sides:
            continue
        depth = top - x[i, 2] if here == "top" else x[i, 2] - bottom
        if depth > depth_A:
            continue
        if s not in table:
            unknown.add(s)
            continue
        candidates.append((i, s, here, float(depth)))
    if unknown:
        raise ValueError(f"no valence for {sorted(unknown)} in the surface layer; "
                         "pass valences={element: n} or restrict elements=")

    bonds = []
    for i, s, here, depth in candidates:
        have = [d for _, d in found[i]]
        missing = int(table[s]) - len(have)
        if missing <= 0:
            continue
        normal = np.array([0.0, 0.0, 1.0 if here == "top" else -1.0])
        neighbor_bonds = None
        if len(found[i]) == 1:
            j = found[i][0][0]
            neighbor_bonds = [d for k, d in found[j] if k != i]
        fit = vsepr_directions(have, missing, outward=normal,
                               neighbor_bonds=neighbor_bonds,
                               conformation=conformation)
        for direction in fit["directions"]:
            if float(direction @ normal) <= min_outward:
                continue
            bonds.append(DanglingBond(
                atom=i, symbol=s, direction=direction, bonded=len(have),
                missing=missing, misfit_deg=fit["misfit_deg"],
                azimuth=fit["azimuth"], depth_A=depth))

    labels = np.arange(len(bonds))
    if operations is None and bonds:
        from ..symmetry import surface_operations
        operations = surface_operations(atoms)
    if operations and bonds:
        permutations = bond_permutations(bonds, operations, tol_deg=tol_deg)
        labels = orbits([_Perm(p) for p in permutations], len(bonds))
    counts = {int(o): int(np.sum(labels == o)) for o in set(labels.tolist())}
    for bond, o in zip(bonds, labels):
        bond.orbit = int(o) + 1
        bond.multiplicity = counts[int(o)]
        bond.label = f"{bond.symbol}*#{bond.orbit}"
    return bonds


@dataclass
class _Perm:
    permutation: np.ndarray


def bond_permutations(bonds: Iterable[DanglingBond],
                      operations: Iterable[SymmetryOperation],
                      tol_deg: float = 5.0) -> list:
    """The permutation each operation induces on ``bonds``.

    Bond ``b`` on atom ``a`` along ``d`` goes to the bond on atom
    ``permutation[a]`` whose direction is within ``tol_deg`` of ``R d``.  An
    operation under which some bond has no image is not a symmetry of the set
    -- the directions break it -- and is left out.
    """
    cos_tol = np.cos(np.radians(tol_deg))
    by_atom = {}
    for k, bond in enumerate(bonds):
        by_atom.setdefault(bond.atom, []).append(k)
    found = []
    for op in operations:
        rotation = np.asarray(op.rotation, float)
        mapping = np.empty(len(bonds), int)
        ok = True
        for k, bond in enumerate(bonds):
            target_atom = int(op.permutation[bond.atom])
            image = rotation @ bond.direction
            best, best_cos = None, cos_tol
            for j in by_atom.get(target_atom, []):
                c = float(bonds[j].direction @ image)
                if c >= best_cos:
                    best, best_cos = j, c
            if best is None:
                ok = False
                break
            mapping[k] = best
        if ok and len(set(mapping.tolist())) == len(bonds):
            found.append(mapping)
    return found


def probe_position(atoms: Atoms, bond: DanglingBond, element: str = "H",
                   length_A: float | None = None) -> np.ndarray:
    """Where an atom of ``element`` bonded along ``bond`` sits: the sum of
    covalent radii from the parent atom unless ``length_A`` is given."""
    if length_A is None:
        length_A = covalent_distance(bond.symbol, element)
    return np.asarray(atoms.get_positions()[bond.atom], float) + length_A * bond.direction


def passivate(atoms: Atoms, bonds: Iterable[DanglingBond], element: str = "H", *,
              length_A: float | None = None, clearance: float = 0.75) -> Atoms:
    """``atoms`` with an ``element`` atom capping each of ``bonds``, appended last.

    Refuses -- rather than returning a structure with two atoms on top of each
    other -- when a capping atom comes within ``clearance`` times the sum of
    covalent radii of any atom other than its parent, including another cap.
    The slab's constraints are kept.
    """
    from ase import Atoms

    result = atoms.copy()
    result.calc = None
    constraints = result.constraints
    result.set_constraint()
    r_new = covalent_radius(element)
    cell = np.asarray(atoms.get_cell(), float)
    pbc = np.asarray(atoms.get_pbc(), bool)
    for bond in bonds:
        position = probe_position(result, bond, element, length_A)
        x = result.get_positions()
        r = radii_of(result.get_atomic_numbers())
        d = np.linalg.norm(minimum_image(x - position, cell, pbc), axis=1)
        limit = clearance * (r + r_new)
        limit[bond.atom] = 0.0
        clash = np.flatnonzero(d < limit)
        if clash.size:
            raise ValueError(f"a {element} on {bond.label or bond.atom} would sit "
                             f"{d[clash[0]]:.2f} A from atom {int(clash[0])} "
                             f"({result[int(clash[0])].symbol})")
        result += Atoms(element, positions=[position])
    result.set_constraint(constraints)
    return result


def distinct_choices(n_bonds: int, count: int,
                     permutations: Iterable[Sequence[int]] = (),
                     limit: int = 20000) -> list:
    """Symmetry-distinct ways to choose ``count`` of ``n_bonds`` dangling bonds:
    ``[(indices, multiplicity)]``, multiplicity the number of equivalent
    choices per cell.

    For candidate terminations at partial coverage -- which bonds to cap --
    each distinct choice is one structure to compute.  Refuses when the number
    of raw choices exceeds ``limit`` instead of enumerating for hours.
    """
    if not 0 <= count <= n_bonds:
        raise ValueError(f"cannot choose {count} of {n_bonds} bonds")
    total = comb(n_bonds, count)
    if total > limit:
        raise ValueError(f"{total} choices of {count} of {n_bonds} bonds exceed "
                         f"limit={limit}; use a smaller cell or a larger limit")
    perms = [np.asarray(p, int) for p in permutations] or [np.arange(n_bonds)]
    seen, out = {}, []
    for choice in itertools.combinations(range(n_bonds), count):
        key = min(tuple(sorted(int(p[i]) for i in choice)) for p in perms)
        if key in seen:
            out[seen[key]][1] += 1
            continue
        seen[key] = len(out)
        out.append([key, 1])
    return [(tuple(key), multiplicity) for key, multiplicity in out]
