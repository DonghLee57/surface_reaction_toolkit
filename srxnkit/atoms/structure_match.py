"""Are two structures the same one, moved, turned and renumbered -- and if not,
why not.

:func:`match_structures` looks for the motion and the numbering that lay one
structure on the other: a rigid motion of a molecule; for a slab, a motion of
the plane that keeps its lattice, with the upper face left up; for a crystal,
any that keeps its lattice.  Bulk matchers treat a slab as a crystal with a
large hole in it, turn it upside down when that fits, and answer yes or no.
Here the two faces are different surfaces, and every refusal has its reason:
the composition, the lattice, the bonds, or how far off the atoms are.

The lattices are compared, not the cells: other vectors of the same lattice,
atoms in other periodic images and another origin change nothing.  The motions
of a periodic structure are found without its symmetry: those that take one
reduced lattice onto the other, each with every shift that lays one atom of the
rarest element on an atom of that element.  With ``operations`` -- the layer
operations of the clean slab, say -- only those are tried, as they stand, and
the match says which one it was: that is the question "is this adsorbate on an
equivalent site".

Atoms are then paired by least motion, like with like.  With the atoms on each
other to within a fraction of a bond that pairing is the right one, and the
bonds are compared through it afterwards.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import bond_pairs, bonded_neighbors
from ..numerics import (
    check_cell,
    check_positions,
    check_settings,
    kabsch_rotation,
    minimum_image,
    reduced_lattice,
)
from ..validation.verdicts import GuardReport, Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation

__all__ = ["StructureMatch", "match_structures"]

#: a cell periodic along z with a gap this wide between its atoms holds a slab, A
SLAB_GAP_A = 5.0
#: motions compared atom by atom, after a first look at a few atoms of each
_LOOKED_AT = 24
#: atoms of that first look
_PROBES = 8


@dataclass
class StructureMatch:
    """Whether two structures are one, how far apart they are when laid on each
    other as well as they go, and by what motion."""

    matched: bool
    rmsd_A: float                        # inf when nothing could be laid on the other
    max_disp_A: float
    operation_index: int | None = None   # which of ``operations``; None without
    permutation: tuple | None = None     # atom i of the first is permutation[i] of the second
    rotation: np.ndarray | None = field(default=None, repr=False)
    translation: np.ndarray | None = field(default=None, repr=False)
    guards: GuardReport = field(default_factory=GuardReport, repr=False)

    @property
    def reason(self) -> str:
        """Why they do not match, in one line; empty when they do."""
        return "; ".join(f"{v.summary} ({v.detail})" if v.detail else v.summary
                         for v in self.guards.verdicts if v.severity >= Severity.FAIL)


@dataclass
class _Structure:
    symbols: list
    x: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    kind: str                            # molecule | slab | crystal
    bonds: set


def _read(atoms) -> _Structure:
    symbols = atoms.get_chemical_symbols()
    x = check_positions(atoms.get_positions(), len(symbols))
    cell = np.asarray(atoms.get_cell(), float)
    pbc = np.asarray(atoms.get_pbc(), bool) & (np.linalg.norm(cell, axis=1) > 1e-9)
    kind = {0: "molecule", 2: "slab", 3: "crystal"}.get(int(pbc.sum()))
    if kind is None or (kind == "slab" and pbc[2]):
        raise ValueError("a molecule, a slab periodic along its first two vectors or a "
                         f"crystal is compared, not pbc = {pbc.tolist()}")
    if kind != "molecule":
        check_cell(cell, pbc)
    upright = np.abs(np.r_[cell[0, 2], cell[1, 2], cell[2, :2]]).max() < 1e-6
    if kind == "crystal" and upright:
        z = np.sort(x[:, 2] % cell[2, 2])
        if np.diff(z, append=z[0] + abs(cell[2, 2])).max() > SLAB_GAP_A:
            kind, pbc = "slab", np.array([True, True, False])
            # in one piece along the normal, whatever image an atom was in
            k = int(np.argmax(np.diff(z, append=z[0] + abs(cell[2, 2]))))
            floor = z[(k + 1) % len(z)]
            x = x.copy()
            x[:, 2] = floor + (x[:, 2] - floor + 1e-9) % abs(cell[2, 2]) - 1e-9
    if kind == "slab" and np.abs(cell[:2, 2]).max() > 1e-6:
        raise ValueError("a slab needs a1 and a2 in the xy plane; rotate it first")
    bonds = {tuple(p) for p in bond_pairs(x, symbols, cell if pbc.any() else None, pbc)}
    return _Structure(symbols, x, cell, pbc, kind, bonds)


def _frame(s: _Structure) -> np.ndarray:
    """The reduced lattice as rows; the normal for the third of a slab."""
    a = reduced_lattice(s.cell, s.pbc)
    if s.kind == "slab":
        a = np.array([[*a[0, :2], 0.0], [*a[1, :2], 0.0], [0.0, 0.0, 1.0]])
    return a


def _lattice_motions(first, second, slab, tolerance, mirror, turn_over) -> list:
    """The bases of lattice ``first`` that ``second`` goes onto, vector for
    vector, with lengths and angles kept within ``tolerance``."""
    k = 2 if slab else 3
    steps = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=k)))
    vectors = steps @ first[:k]
    gram = second[:k] @ second[:k].T
    length = np.sqrt(np.diag(gram))
    choices = [np.flatnonzero(np.abs(np.linalg.norm(vectors, axis=1) - length[i])
                              <= tolerance * length[i]) for i in range(k)]
    normals = [first[2], -first[2]] if slab and turn_over else [first[2]]
    out = []
    for pick in itertools.product(*choices):
        v = vectors[list(pick)]
        if (np.abs(v @ v.T - gram) > 2 * tolerance * np.outer(length, length)).any():
            continue
        if abs(round(np.linalg.det(steps[list(pick)].astype(float)))) != 1:
            continue
        for normal in normals if slab else [None]:
            onto = np.vstack([v, normal]) if slab else v
            if mirror or np.linalg.det(onto) * np.linalg.det(second) > 0:
                out.append(onto)
    return out


def _paired(first: _Structure, y, same, shift: bool):
    """``y`` paired atom by atom with ``first``: ``(rmsd, largest displacement,
    partner of each atom of first, shift)``; with ``shift``, moved as a whole to
    the least."""
    from scipy.optimize import linear_sum_assignment

    def displacements(moved):
        d = moved[None] - first.x[:, None]
        return minimum_image(d, first.cell, first.pbc) if first.pbc.any() else d

    moved_by = np.zeros(3)
    for _ in range(3 if shift else 1):
        d = displacements(y + moved_by)
        square = (d**2).sum(axis=-1)
        partner = linear_sum_assignment(np.where(same, square, 1e6))[1]
        d = d[np.arange(len(y)), partner]
        if not shift or np.abs(d.mean(axis=0)).max() < 1e-12:
            break
        moved_by = moved_by - d.mean(axis=0)
    if shift:
        d = displacements(y + moved_by)[np.arange(len(y)), partner]
    r = np.linalg.norm(d, axis=1)
    return float(np.sqrt((r**2).mean())), float(r.max()), partner, moved_by


def _match_periodic(first: _Structure, second: _Structure, motions, operations):
    """The best of the motions: ``(rmsd, max, partner, R, t, index)``."""
    same = np.array(first.symbols)[:, None] == np.array(second.symbols)[None]
    trials = []                                  # moved positions, R, t, index
    if operations is not None:
        for index, op in enumerate(operations):
            trials.append((op.apply(second.x), np.asarray(op.rotation, float),
                           np.asarray(op.translation, float), index))
    else:
        rare = min(Counter(first.symbols).items(), key=lambda c: (c[1], c[0]))[0]
        on = [i for i, s in enumerate(first.symbols) if s == rare]
        anchor = second.symbols.index(rare)
        inverse = np.linalg.inv(_frame(second))
        for onto in motions:
            m = (inverse @ onto).T
            y = second.x @ m.T
            trials += [(y + (first.x[i] - y[anchor]), m, first.x[i] - y[anchor], None)
                       for i in on]
    if len(trials) > _LOOKED_AT:
        # a first look: how far a few atoms are from any atom like them
        center = second.x[second.symbols.index(min(
            Counter(second.symbols).items(), key=lambda c: (c[1], c[0]))[0])]
        away = minimum_image(second.x - center, second.cell, second.pbc)
        probe = np.argsort(np.linalg.norm(away, axis=1), kind="stable")[:_PROBES]
        spread = np.linspace(0, len(second.x) - 1, _PROBES).astype(int)
        probe = np.unique(np.r_[probe, spread])
        moved = np.array([t[0][probe] for t in trials])
        far = np.empty(moved.shape[:2])
        for k, p in enumerate(probe):
            like = first.x[same[:, p]]
            d = minimum_image(moved[:, k, None] - like[None], first.cell, first.pbc)
            far[:, k] = np.linalg.norm(d, axis=-1).min(axis=1)
        trials = [trials[i] for i in np.argsort((far**2).sum(axis=1),
                                                kind="stable")[:_LOOKED_AT]]
    best = None
    for y, rotation, t, index in trials:
        rmsd, most, partner, by = _paired(first, y, same, shift=operations is None)
        if best is None or rmsd < best[0] - 1e-9:
            best = (rmsd, most, partner, rotation, t + by, index)
        if best[0] < 1e-9:
            break
    return best


def _colors(structures) -> list:
    """A color per atom, the same for atoms with the same surroundings in the
    bond graph three bonds out."""
    out = [list(s.symbols) for s in structures]
    near = [bonded_neighbors(range(len(s.symbols)), s.bonds) for s in structures]
    for _ in range(3):
        names: dict = {}
        out = [[names.setdefault((c[i], tuple(sorted(map(str, (c[j] for j in nb[i]))))),
                                 len(names)) for i in range(len(c))]
               for c, nb in zip(out, near)]
    return out


def _match_molecule(first: _Structure, second: _Structure, mirror: bool, reach: float):
    """The best rigid motion: found from three atoms and the triples of the other
    that are as far apart, then fitted to all."""
    ca, cb = _colors([first, second])
    if sorted(ca) != sorted(cb):
        return None
    same = np.array(ca)[:, None] == np.array(cb)[None]
    a, b = first.x - first.x.mean(axis=0), second.x - second.x.mean(axis=0)
    # three atoms wide apart, of colors with few atoms
    count = Counter(cb)
    order = sorted(range(len(cb)), key=lambda i: (count[cb[i]], -np.linalg.norm(b[i])))[:12]
    corner = max(itertools.combinations(order, min(3, len(order))),
                 key=lambda c: (_spread(b[list(c)])
                                / math.prod(count[cb[i]] for i in c)))
    span = [np.linalg.norm(b[i] - b[j]) for i, j in itertools.combinations(corner, 2)]
    likes = [np.flatnonzero(same[:, i]) for i in corner]
    best = None
    for flip in ([1.0, -1.0] if mirror else [1.0]):
        c = b * [flip, 1.0, 1.0]
        for picked in itertools.product(*likes):
            if len(set(picked)) < len(picked) or any(
                    abs(np.linalg.norm(a[i] - a[j]) - s) > 2 * reach
                    for (i, j), s in zip(itertools.combinations(picked, 2), span)):
                continue
            p, q = c[list(corner)], a[list(picked)]
            rotation = kabsch_rotation(p - p.mean(axis=0), q - q.mean(axis=0))[0]
            t = q.mean(axis=0) - rotation @ p.mean(axis=0)
            for _ in range(4):
                rmsd, most, partner, _ = _paired(
                    _Structure(first.symbols, a, first.cell, first.pbc, "molecule", set()),
                    c @ rotation.T + t, same, shift=False)
                if best is None or rmsd < best[0] - 1e-9:
                    turned = rotation @ np.diag([flip, 1.0, 1.0])
                    best = (rmsd, most, partner, turned, first.x.mean(axis=0) + t
                            - turned @ second.x.mean(axis=0), None)
                r = kabsch_rotation(c[partner], a)[0]         # both about their centers
                if np.allclose(r, rotation, atol=1e-12) and np.abs(t).max() < 1e-12:
                    break
                rotation, t = r, np.zeros(3)
            if best[0] < 1e-9:
                return best
    return best


def _spread(points) -> float:
    if len(points) < 3:
        return float(np.linalg.norm(points[-1] - points[0])) + 1e-9
    return float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0]))) + 1e-9


def _bond_kinds(s: _Structure) -> Counter:
    return Counter("-".join(sorted((s.symbols[i], s.symbols[j]))) for i, j in s.bonds)


def _difference(one: Counter, other: Counter) -> str:
    return ", ".join(f"{k} {one[k]} and {other[k]}" for k in sorted(one | other)
                     if one[k] != other[k])


def match_structures(first: Atoms, second: Atoms, *,
                     operations: Iterable[SymmetryOperation] | None = None,
                     rmsd_tol_A: float = 0.1, max_tol_A: float = 0.3,
                     cell_tolerance: float = 0.02, mirror: bool | None = None,
                     turn_over: bool = False) -> StructureMatch:
    """Lay ``second`` on ``first`` (ASE ``Atoms``) as well as it goes, and say
    whether they are one structure, as :class:`StructureMatch`.

    They are when the root-mean-square displacement is at most ``rmsd_tol_A``,
    no atom is farther than ``max_tol_A`` from its partner (in a large slab the
    first alone would let an adsorbate go to another site), and the bonds are
    the same.  ``x_first = rotation @ x_second + translation``.

    ``operations`` are motions to try in place of the search, each with a
    ``rotation`` and a ``translation``
    (:class:`~srxnkit.symmetry.SymmetryOperation`); nothing is shifted beyond
    them, and the identity is tried only when it is one of them.  Lattice
    vectors may differ by ``cell_tolerance`` in length and angle; positions are
    then compared with that strain taken out.

    ``mirror`` admits improper motions: by default for a slab or a crystal, where
    a mirror image has the same energy on the same surface, and not for a
    molecule, whose mirror image may be another one.  ``turn_over`` admits those
    that exchange the faces of a slab.  A cell periodic along z with a wide gap in
    it is a slab.
    """
    check_settings(positive=dict(rmsd_tol_A=rmsd_tol_A, max_tol_A=max_tol_A,
                                 cell_tolerance=cell_tolerance))
    a, b = _read(first), _read(second)
    out = StructureMatch(False, math.inf, math.inf)
    out.guards.label = "structure match"
    counts = Counter(a.symbols), Counter(b.symbols)
    alike = counts[0] == counts[1]
    # appended, not added: that two structures differ is an answer, not a failure
    # of a calculation, and is not for the log
    out.guards.verdicts.append(Verdict(
        "match.composition", Severity.PASS if alike else Severity.FAIL,
        "the same elements" if alike else "not the same elements",
        detail="" if alike else _difference(*counts)))
    if not alike:
        return out
    motions = None
    if a.kind != b.kind:
        fits, why = False, f"a {a.kind} and a {b.kind}"
    elif a.kind == "molecule":
        fits, why = True, ""
    else:
        frames = _frame(a), _frame(b)
        motions = _lattice_motions(*frames, a.kind == "slab", cell_tolerance,
                                   mirror is not False, turn_over)
        k = 2 if a.kind == "slab" else 3
        lengths = [", ".join(f"{v:.3f}" for v in sorted(np.linalg.norm(f[:k], axis=1)))
                   for f in frames]
        fits, why = bool(motions), f"shortest vectors {lengths[0]} A and {lengths[1]} A"
        if fits and operations is not None:
            inverse = np.linalg.inv(frames[0])
            steps = [(frames[1][:k] @ np.asarray(op.rotation, float).T @ inverse)[:, :k]
                     for op in operations]
            fits = any(np.abs(s - np.round(s)).max() < 3 * cell_tolerance for s in steps)
            why = "no operation takes one lattice onto the other"
    out.guards.verdicts.append(Verdict(
        "match.cell", Severity.PASS if fits else Severity.FAIL,
        "one lattice" if fits else "not one lattice", detail="" if fits else why,
        interpretation="" if fits else
        "a supercell is not reduced: compare cells that hold as many atoms"))
    if not fits:
        return out
    if a.kind == "molecule" and operations is None:
        best = _match_molecule(a, b, bool(mirror), max_tol_A)
    else:
        best = _match_periodic(a, b, motions, operations)
    kinds = _bond_kinds(a), _bond_kinds(b)
    bonded, why = kinds[0] == kinds[1], _difference(*kinds)
    if best is not None:
        rmsd, most, partner, rotation, t, index = best
        out.rmsd_A, out.max_disp_A = rmsd, most
        out.permutation = tuple(int(p) for p in partner)
        out.rotation, out.translation, out.operation_index = rotation, t, index
    near = out.rmsd_A <= rmsd_tol_A and out.max_disp_A <= max_tol_A
    if near and bonded:
        own = {tuple(sorted((out.permutation[i], out.permutation[j]))) for i, j in a.bonds}
        bonded = own == b.bonds
        why = f"{len(own ^ b.bonds)} bonds of one are not in the other"
    elif bonded and best is None:
        bonded, why = _colors([a, b]), ""
        bonded = sorted(bonded[0]) == sorted(bonded[1])
        why = "" if bonded else "the same bonds, joined another way"
    out.guards.verdicts.append(Verdict(
        "match.bonds", Severity.PASS if bonded else Severity.FAIL,
        "the same bonds" if bonded else "not the same bonds", detail="" if bonded else why,
        blind_to="" if near else "which atom has which: the atoms could not be paired"))
    worst = "" if math.isinf(out.max_disp_A) else (
        f"rmsd {out.rmsd_A:.3g} A, farthest atom {out.max_disp_A:.3g} A"
        + ("" if near else f": {a.symbols[_farthest(a, b, out)]} "
                           f"{_farthest(a, b, out)} of the first"))
    out.guards.verdicts.append(Verdict(
        "match.positions", Severity.PASS if near else Severity.FAIL,
        "every atom on one of the other" if near else "the atoms do not lie on each other",
        value=None if math.isinf(out.rmsd_A) else out.rmsd_A,
        expected=f"rmsd {rmsd_tol_A:g} A or less, no atom beyond {max_tol_A:g} A",
        detail=worst,
        interpretation="" if near else
        "another site, conformer, face or, for a molecule, the mirror image",
        blind_to="" if operations is None else "a motion that is not among the operations"))
    out.matched = out.guards.trusted
    return out


def _farthest(a: _Structure, b: _Structure, match: StructureMatch) -> int:
    d = b.x[list(match.permutation)] @ match.rotation.T + match.translation - a.x
    if a.pbc.any():
        d = minimum_image(d, a.cell, a.pbc)
    return int(np.argmax(np.linalg.norm(d, axis=1)))
