"""Symmetry-reduced finite displacements: compute few columns, rotate the rest.

A Hessian column is the force response of the whole structure to one atom
moving along one direction.  A symmetry operation ``g`` -- rotation ``R``,
atom permutation ``p`` -- turns the response to atom ``i`` moving along ``u``
into the response to atom ``p(i)`` moving along ``R u``:

    D_{p(i), R u}[p(k)] = R D_{i, u}[k] .

So only one atom per orbit of the active region needs displacing, and for it
only the Cartesian directions whose images under its site symmetry do not
already span space -- an adatom in a three-fold hollow needs ``x`` and ``z``,
since the three-fold rotation of ``x`` supplies ``y``.  Every other column is
a linear combination of rotated computed ones; the response is linear in the
displacement to the order a central difference measures it.

The operations are any objects with a Cartesian ``rotation`` and an atom
``permutation`` over the whole structure, as
the layer group of a slab gives them.  They must
be symmetries of the *relaxed* structure, frozen atoms included: an operation
of the ideal geometry that the relaxation broke reconstructs columns of a
structure that was not computed.  The workflow checks one reconstructed
column against a computed one for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .modes import DisplacementPlan
from .verdicts import Severity, Verdict

if TYPE_CHECKING:
    from collections.abc import Iterable


__all__ = ["ReducedPlan", "complete_forces", "reconstruction_error", "reduce_plan"]

_E = np.eye(3)


@dataclass(frozen=True, eq=False)
class ReducedPlan:
    """The displacements that symmetry leaves to compute, and how the others follow."""

    plan: DisplacementPlan             # the full plan the forces complete
    steps: tuple                       # (atom, cart, sign) actually computed
    rotations: tuple                   # of the operations that keep the region
    permutations: tuple
    representative: dict               # active atom -> its orbit representative
    directions: dict                   # representative -> computed Cartesian axes

    @property
    def n_force_evaluations(self) -> int:
        """The undisplaced structure counted."""
        return 1 + len(self.steps)

    @property
    def omitted(self) -> tuple:
        """The steps of the full plan that symmetry gives."""
        have = set(self.steps)
        return tuple(s for s in self.plan.steps if s not in have)

    def verdict(self) -> Verdict:
        """What was reduced, by how many operations."""
        full = self.plan.n_force_evaluations
        return Verdict(
            "vib.symmetry_reduction", Severity.INFO,
            "displacements reduced by the structure's symmetry",
            float(self.n_force_evaluations),
            f"{full} without symmetry",
            f"{len(self.rotations)} operations keep the active region; "
            f"{len(set(self.representative.values()))} atom orbit(s) of "
            f"{self.plan.n_active}; {self.n_force_evaluations} of {full} force "
            "evaluations",
            blind_to="whether the operations are symmetries of the relaxed "
                     "structure -- that is what reconstruction_error measures")


def _rank(m):
    return 0 if len(m) == 0 else int(np.linalg.matrix_rank(np.asarray(m), tol=1e-8))


def reduce_plan(plan: DisplacementPlan, operations: Iterable,
                closed: bool = True) -> ReducedPlan:
    """The displacements a symmetric structure needs.  Operations that do not
    map the active region onto itself are dropped -- they relate an active
    atom to a frozen one and cannot be used.

    ``closed=False`` keeps every operation.  That is for a periodic crystal
    whose displaced atoms are one primitive cell of a supercell: no atom is
    frozen, an operation that carries a displaced atom into another cell is as
    good a symmetry as one that does not, and the lattice translations among
    the operations bring every image back.
    """
    active = set(plan.active)
    rots, perms = [], []
    for op in operations:
        p = np.asarray(op.permutation, int)
        if p.size != plan.natoms:
            raise ValueError(f"a permutation covers {p.size} atoms, "
                             f"the plan {plan.natoms}")
        if not closed or {int(p[a]) for a in active} == active:
            rots.append(np.asarray(op.rotation, float))
            perms.append(p)
    if not rots:
        rots, perms = [_E], [np.arange(plan.natoms)]
    rep = {}
    for a in plan.active:
        if a in rep:
            continue
        for p in perms:
            rep.setdefault(int(p[a]), a)
    directions = {}
    for i in sorted(set(rep.values())):
        stab = [r for r, p in zip(rots, perms) if p[i] == i]
        span, chosen = [], []
        for c in range(3):
            if _rank(span + [_E[c]]) > _rank(span):
                chosen.append(c)
                span += [r @ _E[c] for r in stab]
        directions[i] = tuple(chosen)
    steps = tuple((i, c, s) for i in sorted(directions) for c in directions[i]
                  for s in (+1, -1))
    return ReducedPlan(plan, steps, tuple(rots), tuple(perms), rep, directions)


def _response(reduced, forces, i, c):
    fp = np.asarray(forces[(i, c, +1)], float).reshape(-1, 3)
    fm = np.asarray(forces[(i, c, -1)], float).reshape(-1, 3)
    return (fp - fm) / (2.0 * reduced.plan.delta_A)


def _column(reduced, base, j, c_target):
    """The response to atom ``j`` along axis ``c_target`` from the computed
    responses ``base[(i, c)]`` of its representative."""
    i = reduced.representative[j]
    us, ds = [], []
    for r, p in zip(reduced.rotations, reduced.permutations):
        if p[i] != j:
            continue
        for c in reduced.directions[i]:
            d = np.empty_like(base[i, c])
            d[p] = base[i, c] @ r.T
            us.append(r @ _E[c])
            ds.append(d)
    u = np.array(us).T
    alpha, *_ = np.linalg.lstsq(u, _E[c_target], rcond=None)
    if np.abs(u @ alpha - _E[c_target]).max() > 1e-8:
        raise ValueError(f"atom {j}: the computed directions do not span "
                         f"{'xyz'[c_target]}")
    return np.tensordot(alpha, np.array(ds), axes=1)


def complete_forces(reduced: ReducedPlan, forces: dict) -> dict:
    """Forces for every step of the full plan, from those of the reduced one,
    in the form :func:`.modes.hessian_from_forces` takes.  Computed steps
    are passed through unchanged, so the asymmetry of the raw Hessian still
    measures their finite-difference error."""
    missing = [s for s in reduced.steps if s not in forces]
    if missing:
        raise ValueError(f"no forces for {missing[:6]}")
    base = {(i, c): _response(reduced, forces, i, c)
            for i in reduced.directions for c in reduced.directions[i]}
    delta = reduced.plan.delta_A
    out = {}
    for atom, cart, sign in reduced.plan.steps:
        if (atom, cart, sign) in forces:
            out[atom, cart, sign] = np.asarray(forces[atom, cart, sign], float)
        else:
            out[atom, cart, sign] = sign * delta * _column(reduced, base, atom, cart)
    return out


def reconstruction_error(reduced: ReducedPlan, forces: dict, check_forces: dict,
                         tolerance_eV_per_A2: float = 0.05) -> Verdict:
    """Compare reconstructed columns with ones computed directly.

    ``check_forces`` holds ``(atom, cart, +-1)`` forces for steps the reduced
    plan omitted.  A mismatch says the operations are not symmetries of the
    structure that was computed -- the relaxation broke them, or the
    tolerance they were found at was too loose.
    """
    base = {(i, c): _response(reduced, forces, i, c)
            for i in reduced.directions for c in reduced.directions[i]}
    worst, scale = 0.0, 0.0
    pairs = {(a, c) for a, c, _ in check_forces}
    for a, c in pairs:
        direct = _response(reduced, check_forces, a, c)
        worst = max(worst, float(np.abs(direct - _column(reduced, base, a, c)).max()))
        scale = max(scale, float(np.abs(direct).max()))
    ok = worst <= tolerance_eV_per_A2
    return Verdict(
        "vib.symmetry_reconstruction",
        Severity.PASS if ok else Severity.FAIL,
        "columns rebuilt by symmetry match columns computed directly", worst,
        f"<= {tolerance_eV_per_A2:g} eV/A^2 (largest element {scale:.3g})",
        f"{len(pairs)} column(s) checked",
        interpretation=None if ok else
        "The operations used are not symmetries of the structure whose forces "
        "were computed. Find them on the relaxed structure at a tolerance "
        "below its residual distortion, or run without symmetry.")
