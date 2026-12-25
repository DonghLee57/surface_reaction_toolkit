"""Molecular geometry and rotational symmetry number, from the coordinates.

The rotational partition function of an ideal-gas molecule divides by the
symmetry number ``sigma``, the number of proper rotations that map the molecule
onto itself -- and ``sigma`` is the one input to gas thermochemistry that is
most often typed in by hand and least often checked.  Getting it wrong is not
a small error: ``S`` moves by ``R ln sigma``, 20.7 J/mol K for methane
(``sigma = 12``) and ``kT ln sigma`` in ``G``, 0.14 eV at 600 K.

So it is computed here, and a declared value is compared against it rather
than trusted.  The geometry decides the rest of the energy definition:

==============  =================  ================  ========================
geometry        rotational dof     vibrational dof   rotational partition fn
==============  =================  ================  ========================
``monatomic``   0                  0                 1
``linear``      2                  3N - 5            T / (sigma theta_rot)
``nonlinear``   3                  3N - 6            ~ T^{3/2} / sigma
==============  =================  ================  ========================

**Algorithm.**  Work in the center-of-mass frame.  A linear molecule has
``sigma = 2`` if it is centrosymmetric and 1 otherwise -- the continuous
rotations about its axis are not counted.  An asymmetric top -- three
principal moments further apart than displacing every atom by the tolerance
could close -- can only have C2 axes, and only along its principal axes, so
those three are all that is tested; this is the common case for a large
precursor, and it skips the pair search below.  For anything else, test ``C_n``
(``n = 2..8``) about every axis that can carry one: the principal axes, the
direction to each atom, and the bisector and normal of every pair of like atoms.
Any symmetry axis of a finite point group passes through at least one of those.

A rotation that maps the molecule onto itself is kept as the permutation of
atoms it induces, not as a matrix.  In a relaxed structure one axis arrives
from several candidates (an atom on it, the bisector of a pair) a fraction of
a degree apart; the rotations about them differ as matrices but move every
atom to the same image, so they are one element.  The permutations are closed
under composition, which is exact, and a product is kept only if a proper
rotation realizes it within the tolerance (fitted by the Kabsch method) --
so an axis the candidate list misses is still recovered as a product of two
it did not, and ``sigma``, the order of the group, is at most 60.
Comparing matrices instead let two copies of one axis generate their small
relative rotation and its powers, and returned orders in the hundreds for
water perturbed by 0.002 A.

Checked against methane (12), benzene (12), ammonia (3), water (2), ethylene
(4), BF3 (6), SF6 (24) and the diatomics, on those perturbed by a few
thousandths of an angstrom.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import check_positions, check_settings, on_one_line, rotation_about

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

__all__ = ["analyze_molecule"]


def _image_distances(op, pos, same):
    """``d[i, j]``: distance from atom i moved by ``op`` to atom j, infinite
    where the two are different elements."""
    moved = pos @ op.T
    d = np.linalg.norm(moved[:, None, :] - pos[None, :, :], axis=2)
    return np.where(same, d, np.inf)


def _maps_onto_itself(op, pos, same, tol):
    return bool(_image_distances(op, pos, same).min(axis=1).max() <= tol)


def _permutation(op, pos, same, tol):
    """The atom each atom is taken to by ``op``, or None if one lands on none
    or two land on the same."""
    d = _image_distances(op, pos, same)
    image = d.argmin(axis=1)
    if d[np.arange(len(image)), image].max() > tol:
        return None
    return tuple(int(j) for j in image) if len(set(image.tolist())) == len(image) else None


def _symmetry_image(op, pos, same, tol, guess):
    """The permutation ``op`` induces, if it is a symmetry within ``tol``.

    Kept if ``op`` itself takes every atom within ``tol`` of its image, or if
    ``op`` suggests a permutation within the looser ``guess`` and the
    best-fitting proper rotation realizes it within ``tol``.  The candidate
    axis is only a guess at the symmetry axis, and the fitted rotation, which
    minimizes the rms rather than the largest displacement, can miss by a
    little where the axis itself does not; either one passing is enough.
    """
    image = _permutation(op, pos, same, tol)
    if image is not None:
        return image
    image = _permutation(op, pos, same, guess)
    if image is not None and _proper_rotation_realizes(image, pos, tol):
        return image
    return None


def _distinct_moments(moments, m, pos, tol) -> bool:
    """Whether the three principal moments differ by more than moving every
    atom by up to ``tol`` could explain.

    Moving atom i by ``delta <= tol`` changes any moment by at most
    ``m_i (2 |r_i| tol + tol^2)``; a difference between two moments by at most
    twice that sum.  Above the bound the molecule is an asymmetric top even
    for a structure that is symmetric only within ``tol``, and every
    rotation that maps it onto itself is a C2 about a principal axis.
    """
    r = np.linalg.norm(pos, axis=1)
    bound = 2.0 * float((m * (2.0 * r * tol + tol * tol)).sum()) + 1e-9
    gaps = np.diff(np.sort(moments))
    return bool(gaps.min() > bound)


def _proper_rotation_realizes(image, pos, tol) -> bool:
    """Whether a proper rotation takes every atom to ``pos[image]`` within ``tol``."""
    target = pos[list(image)]
    u, _, vt = np.linalg.svd(pos.T @ target)
    flip = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
    return bool(np.linalg.norm(pos @ rotation.T - target, axis=1).max() <= tol)


def analyze_molecule(symbols: Sequence[str], positions: ArrayLike, masses: ArrayLike,
                     tolerance_A: float = 0.02) -> dict:
    """``{geometry, symmetry_number, n_rotations, moments_amu_A2, ...}``.

    ``tolerance_A`` is how far an atom may land from its image and still count:
    loose enough for a DFT- or MLIP-relaxed structure, tight enough that a
    slightly distorted molecule is not promoted to a higher symmetry.  A
    distorted relaxation that *should* be symmetric is worth knowing about, and
    this is where it shows.
    """
    species = np.asarray(list(symbols))
    m = np.asarray(masses, float)
    x = check_positions(positions, species.size)
    if m.size != species.size:
        raise ValueError("symbols, positions and masses must have one entry per atom")
    check_settings(positive=dict(tolerance_A=tolerance_A,
                                 **{"the lightest mass": np.min(m)}))
    apart = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.eye(len(x))
    if apart.min() < 1e-6:
        raise ValueError("two atoms are at one point")
    pos = x - (m[:, None] * x).sum(axis=0) / m.sum()

    inertia = np.einsum("i,ij,ik->jk", m, pos, pos)
    tensor = np.trace(inertia) * np.eye(3) - inertia
    moments, axes = np.linalg.eigh(tensor)

    if m.size == 1:
        return dict(geometry="monatomic", symmetry_number=1, n_rotations=1,
                    moments_amu_A2=[0.0, 0.0, 0.0], centrosymmetric=True)

    same = species[:, None] == species[None, :]
    if on_one_line(pos, tolerance_A):
        centro = _maps_onto_itself(-np.eye(3), pos, same, tolerance_A)
        return dict(geometry="linear", symmetry_number=2 if centro else 1,
                    n_rotations=2 if centro else 1,
                    moments_amu_A2=moments.tolist(), centrosymmetric=centro)

    # A candidate axis only guesses the permutation, at a looser distance; the
    # permutation is kept if a proper rotation realizes it within the
    # tolerance.  In a structure symmetric only within the tolerance every
    # candidate axis -- principal axis, atom direction, bisector -- tilts off
    # the symmetry axis, which can move far atoms by more than the tolerance.
    guess = max(5.0 * tolerance_A, 0.25)
    if _distinct_moments(moments, m, pos, tolerance_A):
        # asymmetric top: at most D2, its axes the principal axes
        group = {tuple(range(m.size))}
        for k in range(3):
            image = _symmetry_image(rotation_about(axes[:, k], math.pi), pos, same,
                                    tolerance_A, guess)
            if image is not None:
                group.add(image)
        if len(group) == 3:     # two C2s found; their product is the third
            a, b = sorted(group - {tuple(range(m.size))})
            product = tuple(a[k] for k in b)
            if _proper_rotation_realizes(product, pos, tolerance_A):
                group.add(product)
        centro = _maps_onto_itself(-np.eye(3), pos, same, tolerance_A)
        return dict(geometry="nonlinear", symmetry_number=len(group),
                    n_rotations=len(group), moments_amu_A2=moments.tolist(),
                    centrosymmetric=centro)

    candidates = [axes[:, k] for k in range(3)]
    candidates += [p for p in pos if np.linalg.norm(p) > 1e-3]
    for i, j in itertools.combinations(range(m.size), 2):
        if species[i] != species[j]:
            continue
        for v in (pos[i] + pos[j], np.cross(pos[i], pos[j])):
            if np.linalg.norm(v) > 1e-3:
                candidates.append(v)
    unique = []
    for v in candidates:
        u = v / np.linalg.norm(v)
        if all(abs(abs(u @ w) - 1.0) > 1e-6 for w in unique):
            unique.append(u)

    group = {tuple(range(m.size))}
    for u in unique:
        for n in range(2, 9):
            image = _symmetry_image(rotation_about(u, 2.0 * math.pi / n), pos, same,
                                    tolerance_A, guess)
            if image is not None:
                group.add(image)
    grew = True
    while grew:
        grew = False
        for a, b in itertools.product(list(group), repeat=2):
            product = tuple(a[k] for k in b)
            if product not in group and _proper_rotation_realizes(product, pos,
                                                                  tolerance_A):
                group.add(product)
                grew = True

    centro = _maps_onto_itself(-np.eye(3), pos, same, tolerance_A)
    return dict(geometry="nonlinear", symmetry_number=len(group),
                n_rotations=len(group), moments_amu_A2=moments.tolist(),
                centrosymmetric=centro)
