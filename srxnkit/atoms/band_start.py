"""A band's first images from the bond graph.

A nudged elastic band starts from images interpolated between its endpoints,
and the interpolation sees only Cartesian positions.  A ligand that turns
about the metal holding it by a large angle moves on a straight line
through, or past, the metal.  The image-dependent pair potential (IDPP)
keeps atoms apart but not bonds whole: on a turn near 180 degrees it pulls a
methyl's hydrogens off, and on an exact half turn, a flip, or two ligands
exchanged it divides by a zero distance and returns NaN coordinates without
an error.  (Endpoints numbered differently are the other way a band tears
bonds; :mod:`.endpoints` renumbers them first.)

**Images** (:func:`rigid_fragment_images`).  The fragments are the
connected pieces of the bonds both endpoints share, so a ligand losing an H
splits into the ligand and the H.  A fragment bound to the same metal at
both ends turns about it: the atom bound to the metal moves on a sphere
about the metal (direction by spherical interpolation, distance linearly)
and the fragment turns rigidly by the spherical interpolation of its own
rotation, plus the linear share of whatever its internal geometry changes.
A fragment not held by one metal throughout turns rigidly about its own
centroid.  Everything else -- the metal, single atoms, the substrate -- is
interpolated linearly.  The images can then be polished by IDPP.

**Start check** (:func:`start_geometry`).  What the images do to the atoms:
NaN coordinates, the closest contact, and the most a shared bond is
stretched; :func:`~srxnkit.evidence.transitions.band_start_sound` judges it.
"""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import BOND_SCALE, radii_of
from ..graphs.relabeling import connected_pieces, metal_centers_and_fragments
from ..numerics import minimum_image
from .endpoints import _global_bonds

__all__ = ["rigid_fragment_images", "start_geometry"]


def _slerp_unit(u1, u2, t, prefer):
    """Unit vector a fraction ``t`` of the way from ``u1`` to ``u2`` on the
    great circle; at an exact reversal, the circle through ``prefer``."""
    cos = float(np.clip(u1 @ u2, -1.0, 1.0))
    omega = np.arccos(cos)
    if omega < 1.0e-8:
        return u1
    if np.pi - omega < 1.0e-6:
        p = prefer - (prefer @ u1) * u1
        if np.linalg.norm(p) < 1.0e-6:
            helper = np.eye(3)[int(np.argmin(np.abs(u1)))]
            p = helper - (helper @ u1) * u1
        p /= np.linalg.norm(p)
        return np.cos(omega * t) * u1 + np.sin(omega * t) * p
    return (np.sin((1 - t) * omega) * u1 + np.sin(t * omega) * u2) / np.sin(omega)


def _rigid_turn(pa, pb):
    """``(rotations, residual)``: the rotation taking ``pa`` onto ``pb`` (both
    relative to a pivot) as a slerp-able pair, and what is left of ``pb``
    after undoing it -- the fragment's own change of shape."""
    from scipy.spatial.transform import Rotation, Slerp
    if len(pa) < 2 or np.allclose(pa, 0.0):
        rot = Rotation.identity()
    else:
        rot, _ = Rotation.align_vectors(pb, pa)
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([Rotation.identity(), rot]))
    residual = rot.inv().apply(pb) - pa
    return slerp, residual


def rigid_fragment_images(initial, final, n_images: int, movable, *,
                          scale: float = BOND_SCALE, away=(0.0, 0.0, 1.0)) -> list:
    """``n_images + 2`` images from ``initial`` to ``final`` (both ends
    included; ``final`` labeled and unwrapped onto ``initial``), with the
    fragments of ``movable`` turned as rigid bodies (module docstring).
    ``away`` is the side a fragment turned by exactly half a turn about its
    metal passes on -- off the surface, for a slab with vacuum along z."""
    movable = sorted(int(i) for i in movable)
    symbols = initial.get_chemical_symbols()
    xa, x_end = initial.get_positions(), final.get_positions()
    shared = _global_bonds(initial, movable, scale) & _global_bonds(final, movable, scale)
    # Each molecule (a connected piece of the shared bonds, metal included)
    # first turns as a whole about its centroid; the fragments then move in
    # the frame that turns with it.  Turned one by one, the ligands of a
    # molecule that turns by half a turn would all pass through the same
    # point above the metal.
    molecules = []
    xb = x_end.copy()
    for group in connected_pieces(movable, shared):
        if len(group) < 2:
            continue
        ca, cb = xa[group].mean(axis=0), x_end[group].mean(axis=0)
        whole, _ = _rigid_turn(xa[group] - ca, x_end[group] - cb)
        xb[group] = whole([1.0])[0].inv().apply(x_end[group] - cb) + ca
        molecules.append((group, ca, cb, whole))
    centers, frags = metal_centers_and_fragments(symbols, movable, shared)
    away = np.asarray(away, float) / np.linalg.norm(away)
    plans = []
    for piece in frags:
        if len(piece) < 2:
            continue
        holders = [(c, k) for k in piece for c in centers
                   if tuple(sorted((c, k))) in shared]
        if holders:
            center, anchor = holders[0]
            pa = xa[piece] - xa[anchor]
            pb = xb[piece] - xb[anchor]
            plans.append(("held", piece, center, anchor, *_rigid_turn(pa, pb), pa))
        else:
            ca, cb = xa[piece].mean(axis=0), xb[piece].mean(axis=0)
            pa, pb = xa[piece] - ca, xb[piece] - cb
            plans.append(("free", piece, ca, cb, *_rigid_turn(pa, pb), pa))
    images = []
    for t in np.linspace(0.0, 1.0, int(n_images) + 2):
        x = (1.0 - t) * xa + t * xb
        for plan in plans:
            kind, piece = plan[0], plan[1]
            slerp, residual, pa = plan[4], plan[5], plan[6]
            shape = pa + t * residual
            turned = slerp([t])[0].apply(shape)
            if kind == "held":
                center, anchor = plan[2], plan[3]
                ua, ub = xa[anchor] - xa[center], xb[anchor] - xb[center]
                ra, rb = np.linalg.norm(ua), np.linalg.norm(ub)
                u = _slerp_unit(ua / ra, ub / rb, t, away)
                origin = x[center] + ((1.0 - t) * ra + t * rb) * u
            else:
                origin = (1.0 - t) * plan[2] + t * plan[3]
            x[piece] = origin + turned
        for group, ca, cb, whole in molecules:
            x[group] = (1.0 - t) * ca + t * cb + whole([t])[0].apply(x[group] - ca)
        image = initial.copy()
        image.set_positions(x)
        images.append(image)
    images[0].set_positions(xa)
    images[-1].set_positions(x_end)
    return images


def start_geometry(images, *, scale: float = BOND_SCALE) -> dict:
    """What a band's first images do to the atoms: whether any coordinate is
    NaN, the closest contact over the interior images as a fraction of the
    two covalent radii, and the most a bond both endpoints share is
    stretched, as a fraction of its longer endpoint length."""
    first, last = images[0], images[-1]
    if any(not np.all(np.isfinite(im.get_positions())) for im in images):
        return dict(nan=True, closest_contact=None, contact_pair=None,
                    largest_stretch=None, stretched_bond=None)
    r = np.asarray(radii_of(first.get_chemical_symbols()), float)
    shared = sorted(_global_bonds(first, range(len(first)), scale)
                    & _global_bonds(last, range(len(last)), scale))
    cell, pbc = first.get_cell(), np.asarray(first.pbc, bool)

    def lengths(x, pairs):
        if not pairs:
            return np.zeros(0)
        i, j = np.array(pairs).T
        d = x[j] - x[i]
        if np.any(pbc):
            d = minimum_image(d, np.asarray(cell, float), pbc)
        return np.linalg.norm(d, axis=1)

    ends = np.maximum(lengths(first.get_positions(), shared),
                      lengths(last.get_positions(), shared))
    closest, pair, stretch, bond = np.inf, None, 1.0, None
    iu = np.triu_indices(len(first), 1)
    for im in images[1:-1] if len(first) > 1 else ():      # one atom has no contact
        d = im.get_all_distances(mic=bool(np.any(pbc)))[iu] / (r[iu[0]] + r[iu[1]])
        k = int(np.argmin(d))
        if d[k] < closest:
            closest, pair = float(d[k]), (int(iu[0][k]), int(iu[1][k]))
        if shared:
            ratio = lengths(im.get_positions(), shared) / ends
            k = int(np.argmax(ratio))
            if ratio[k] > stretch:
                stretch, bond = float(ratio[k]), shared[k]
    return dict(nan=False, closest_contact=None if pair is None else closest,
                contact_pair=pair, largest_stretch=stretch, stretched_bond=bond)
