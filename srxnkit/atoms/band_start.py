"""A band's first images from the bond graph, and what images do to the atoms.

A nudged elastic band starts from images interpolated between its endpoints,
and the interpolation sees only Cartesian positions.  A ligand that turns
about the metal holding it by a large angle moves on a straight line
through, or past, the metal.  The image-dependent pair potential (IDPP)
keeps atoms apart but not bonds whole: on a turn near 180 degrees it pulls a
methyl's hydrogens off, and on an exact half turn, a flip, or two ligands
exchanged it divides by a zero distance and returns NaN coordinates without
an error.  (Endpoints numbered differently are the other way a band tears
bonds; :mod:`.endpoints` renumbers them first.)

**Images** (:func:`fragment_images`).  The molecule and each ligand turn about
the metal and past each other and the substrate:
:func:`srxnkit.paths.ligand_motion.ligand_images` on a structure's own bonds.
The images can then be polished by IDPP.

**Start check** (:func:`start_geometry`).  What the images do to the atoms:
NaN coordinates, the closest contact, and the most a shared bond is
stretched and shortened; :func:`~srxnkit.evidence.transitions.band_start_sound`
judges it.
"""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import BOND_SCALE, radii_of
from ..numerics import minimum_image
from ..paths.ligand_motion import ligand_images
from .endpoints import _global_bonds

__all__ = ["fragment_images", "start_geometry"]


def fragment_images(initial, final, n_images: int, movable, *,
                    scale: float = BOND_SCALE) -> list:
    """``n_images + 2`` images from ``initial`` to ``final`` (both ends
    included; ``final`` labeled and unwrapped onto ``initial``), in which the
    ligands of ``movable`` go around their metal; every other atom is
    substrate."""
    movable = {int(i) for i in movable}
    x = ligand_images(
        initial.get_positions(), final.get_positions(), initial.get_chemical_symbols(),
        _global_bonds(initial, movable, scale), _global_bonds(final, movable, scale),
        n_images=int(n_images), held=[i for i in range(len(initial)) if i not in movable],
        cell=np.asarray(initial.get_cell(), float), pbc=initial.pbc, unwrap=False)
    images = []
    for positions in x:
        image = initial.copy()
        image.set_positions(positions, apply_constraint=False)
        images.append(image)
    return images


def start_geometry(images, *, scale: float = BOND_SCALE) -> dict:
    """What a band's first images do to the atoms: whether any coordinate is
    NaN; the closest contact as a fraction of the two covalent radii, over the
    interior images and between all images, where atoms are taken to move in
    straight lines; and the most a bond both endpoints share is stretched, as
    a fraction of its longer endpoint length, and shortened, of its shorter
    one, at the images."""
    first, last = images[0], images[-1]
    if any(not np.all(np.isfinite(im.get_positions())) for im in images):
        return dict(nan=True, closest_contact=None, contact_pair=None,
                    largest_stretch=None, stretched_bond=None,
                    smallest_shrink=None, shrunk_bond=None)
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

    at_ends = lengths(first.get_positions(), shared), lengths(last.get_positions(), shared)
    ends, short_ends = np.maximum(*at_ends), np.minimum(*at_ends)
    closest, pair, stretch, bond = np.inf, None, 1.0, None
    shrink, shrunk = 1.0, None
    iu = np.triu_indices(len(first), 1)
    # one atom has no contact, and pairs that move alike keep their distance
    if len(first) > 1 and len(images) > 2:
        x = np.array([im.get_positions() for im in images])
        reach = r[iu[0]] + r[iu[1]]
        for k0 in range(len(images) - 1):
            step = x[k0 + 1] - x[k0]
            d = x[k0][iu[1]] - x[k0][iu[0]]
            if np.any(pbc):
                d = minimum_image(d, np.asarray(cell, float), pbc)
            v = step[iu[1]] - step[iu[0]]
            t = np.clip(-(d * v).sum(-1) / np.maximum((v**2).sum(-1), 1e-12), 0, 1)
            near = np.linalg.norm(d + t[:, None] * v, axis=1) / reach
            k = int(np.argmin(near))
            if near[k] < closest:
                closest, pair = float(near[k]), (int(iu[0][k]), int(iu[1][k]))
    for im in images[1:-1]:
        if shared:
            ratio = lengths(im.get_positions(), shared) / short_ends
            k = int(np.argmin(ratio))
            if ratio[k] < shrink:
                shrink, shrunk = float(ratio[k]), shared[k]
            ratio = lengths(im.get_positions(), shared) / ends
            k = int(np.argmax(ratio))
            if ratio[k] > stretch:
                stretch, bond = float(ratio[k]), shared[k]
    return dict(nan=False, closest_contact=None if pair is None else closest,
                contact_pair=pair, largest_stretch=stretch, stretched_bond=bond,
                smallest_shrink=shrink, shrunk_bond=shrunk)
