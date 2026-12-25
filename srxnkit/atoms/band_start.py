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

**Start check** (:func:`start_report`).  What the images do to the atoms, by
:func:`~srxnkit.paths.image_report`;
:func:`~srxnkit.validation.transition_checks.band_start_sound` judges it.
"""

from __future__ import annotations

import numpy as np

from ..graphs.bonds import BOND_SCALE
from ..paths.ligand_motion import ImageReport, image_report, ligand_images
from .endpoints import bonds_among

__all__ = ["fragment_images", "start_report", "with_stored_ends"]


def fragment_images(initial, final, n_images: int, movable, *,
                    scale: float = BOND_SCALE) -> list:
    """``n_images + 2`` images from ``initial`` to ``final`` (both ends
    included; ``final`` labeled and unwrapped onto ``initial``), in which the
    ligands of ``movable`` go around their metal; every other atom is
    substrate."""
    movable = {int(i) for i in movable}
    x = ligand_images(
        initial.get_positions(), final.get_positions(), initial.get_chemical_symbols(),
        bonds_among(initial, movable, scale), bonds_among(final, movable, scale),
        n_images=int(n_images), held=[i for i in range(len(initial)) if i not in movable],
        cell=np.asarray(initial.get_cell(), float), pbc=initial.pbc, unwrap=False)
    images = []
    for positions in x:
        image = initial.copy()
        image.set_positions(positions, apply_constraint=False)
        images.append(image)
    return images


def start_report(images, *, scale: float = BOND_SCALE) -> ImageReport:
    """What a band's first images do to the atoms
    (:func:`~srxnkit.paths.image_report`), by the bonds of its two ends."""
    first, last = images[0], images[-1]
    x = np.array([image.get_positions() for image in images])
    return image_report(
        x, first.get_chemical_symbols(), bonds_among(first, range(len(first)), scale),
        bonds_among(last, range(len(last)), scale),
        cell=np.asarray(first.get_cell(), float), pbc=first.pbc)


def with_stored_ends(images, calculator=None) -> list:
    """``images`` with the energy and forces of the first and the last stored
    in place of their calculator (``calculator`` when they have none).

    For a band run by ASE's own ``NEB``.  The ends do not move, but with one
    calculator shared by all images it forgets each end at every step and
    computes it again: ``N + 2`` force calls for ``N`` images instead of ``N``.
    The bands of this library compute an end once and need none of this.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    out = list(images)
    for k in (0, -1):
        end = out[k].copy()
        end.calc = calculator if out[k].calc is None else out[k].calc
        energy = end.get_potential_energy()
        forces = end.get_forces(apply_constraint=False)
        end.calc = SinglePointCalculator(end, energy=energy, forces=forces)
        out[k] = end
    return out
