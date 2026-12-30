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

**The first images** (:func:`band_start_images`).  IDPP where that is sound,
otherwise the above; :func:`starting_images` also takes given ones, a straight
line or a string grown on the potential.

**Start check** (:func:`start_report`).  What the images do to the atoms, by
:func:`~srxnkit.paths.image_report`;
:func:`~srxnkit.validation.transition_checks.band_start_sound` judges it.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from ..graphs.bonds import BOND_SCALE
from ..graphs.roles import read_roles
from ..paths.ligand_motion import ImageReport, image_report, ligand_images
from ..paths.neb import NEBSettings
from ..paths.strings import StringSettings, string_path
from ..validation import transition_checks as transition_guards
from ..validation.verdicts import Severity
from .endpoints import bonds_among, molecule_atoms
from .path_settings import INTERPOLATIONS

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles.objective import CountedObjective
    from .objective import AtomsObjective

__all__ = [
    "band_start_images",
    "fragment_images",
    "idpp_images",
    "start_report",
    "starting_images",
    "with_stored_ends",
]


def fragment_images(initial: Atoms, final: Atoms, n_images: int, movable: Iterable[int],
                    *, scale: float = BOND_SCALE) -> list:
    """``n_images + 2`` images from ``initial`` to ``final`` (both ends
    included; ``final`` labeled and unwrapped onto ``initial``), in which the
    ligands of ``movable`` go around their metal; every other atom is
    substrate, and goes straight.  Roles kept with ``initial`` say which piece is a ligand and what
    is in the way (:func:`~srxnkit.graphs.roles.read_roles`)."""
    movable = {int(i) for i in movable}
    x = ligand_images(
        initial.get_positions(), final.get_positions(), initial.get_chemical_symbols(),
        bonds_among(initial, movable, scale), bonds_among(final, movable, scale),
        n_images=int(n_images), held=[i for i in range(len(initial)) if i not in movable],
        cell=np.asarray(initial.get_cell(), float), pbc=initial.pbc, unwrap=False,
        roles=read_roles(initial))
    images = []
    for positions in x:
        image = initial.copy()
        image.set_positions(positions, apply_constraint=False)
        images.append(image)
    return images


def start_report(images: Sequence[Atoms], *, scale: float = BOND_SCALE) -> ImageReport:
    """What a band's first images do to the atoms
    (:func:`~srxnkit.paths.image_report`), by the bonds of its two ends."""
    first, last = images[0], images[-1]
    x = np.array([image.get_positions() for image in images])
    return image_report(
        x, first.get_chemical_symbols(), bonds_among(first, range(len(first)), scale),
        bonds_among(last, range(len(last)), scale),
        cell=np.asarray(first.get_cell(), float), pbc=first.pbc)


def with_stored_ends(images: Sequence[Atoms],
                     calculator: Calculator | None = None) -> list:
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


def idpp_images(initial: Atoms, final: Atoms, n_images: int) -> list:
    """``n_images`` interior images between ``initial`` and ``final`` by the
    image-dependent pair potential (ASE), with both ends: ``n_images + 2``."""
    try:
        from ase.mep import NEB
    except ImportError:                                  # ASE < 3.23
        from ase.neb import NEB
    images = [initial.copy() for _ in range(n_images + 1)] + [final.copy()]
    NEB(images, method="improvedtangent").interpolate(method="idpp", mic=False)
    return images


def _start_check(images, start: str, report_label: str) -> dict:
    report = start_report(images)
    verdict = transition_guards.band_start_sound(report, start, report_label)
    return dict(method=start, geometry=asdict(report), verdict=verdict)


def _polished(images):
    """``images`` relaxed on the image-dependent pair potential, ends fixed."""
    try:
        from ase.mep.neb import NEB, idpp_interpolate
    except ImportError:                                  # ASE < 3.23
        from ase.neb import NEB, idpp_interpolate
    out = [image.copy() for image in images]
    idpp_interpolate(NEB(out, method="improvedtangent"),
                     traj=None, log=None, mic=False)
    return out


def band_start_images(initial: Atoms, final: Atoms, n_images: int,
                      movable: Iterable[int], *, prefer: str = "idpp",
                      tag: str = "path") -> tuple:
    """``(images, record)``: the band's first images, both ends included.

    ``prefer="idpp"`` keeps the IDPP images when they pass
    :func:`~srxnkit.validation.transition_checks.band_start_sound`, and otherwise
    takes the images from the bond graph (:mod:`.band_start`), polished by IDPP
    when that keeps them sound.  ``prefer="fragments"`` starts from the
    images from the bond graph.  The record names what was used and why, with the
    verdict of the images used under ``verdict``.
    """
    tried = []
    if prefer == "idpp":
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # NaN is checked below
            idpp = idpp_images(initial, final, n_images)
        check = _start_check(idpp, "idpp", tag)
        if check["verdict"].severity is Severity.PASS:
            return idpp, check
        tried.append(dict(method="idpp", geometry=check["geometry"],
                          detail=check["verdict"].detail))
    rigid = fragment_images(initial, final, n_images, movable)
    check = _start_check(rigid, "fragments", tag)
    try:
        polished = _polished(rigid)
        polished_check = _start_check(polished, "fragments+idpp", tag)
    except Exception:                                     # noqa: BLE001 - kept unpolished
        polished_check = None
    if polished_check is not None and \
            polished_check["verdict"].severity is Severity.PASS:
        rigid, check = polished, polished_check
    check["replaced"] = tried
    return rigid, check


def starting_images(objective: AtomsObjective, counted: CountedObjective, kind: str,
                    initial: Atoms, final_aligned: Atoms, x_initial: np.ndarray,
                    x_final: np.ndarray, settings: NEBSettings, *,
                    interpolation: str = "idpp", images: Sequence[Atoms] | None = None,
                    string_settings: StringSettings | None = None,
                    movable: Iterable[int] | None = None, tag: str = "path") -> tuple:
    """``(images, string_record, start_record)``: the band's first images,
    endpoints included; the record of the string that grew them (``None``
    unless ``interpolation`` is fsm/gsm); and the check of the images built
    from the endpoints or given (:func:`band_start_images`; ``None`` for the
    others).  ``None`` images mean the band's own straight line.  ``movable``
    are the active atoms that are not substrate (default: found from the
    endpoints)."""
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    if images is not None:
        return ([objective.x_of(image) for image in images], None,
                _start_check(list(images), "given", tag))
    if interpolation in ("idpp", "fragments"):
        if movable is None:
            movable = molecule_atoms(initial, final_aligned, objective.active)
        chosen, start_record = band_start_images(
            initial, final_aligned, settings.n_images, movable,
            prefer=interpolation, tag=tag)
        return [objective.x_of(image) for image in chosen], None, start_record
    if interpolation == "linear":
        return None, None, None
    string_settings = StringSettings(**{
        **(asdict(string_settings) if string_settings is not None else {}),
        "method": "freezing" if interpolation == "fsm" else "growing",
        "n_images": settings.n_images})
    grown = string_path(counted, x_initial, x_final, string_settings, rigid=kind)
    return grown.images, dict(method=string_settings.method,
                              settings=asdict(string_settings),
                              converged=grown.converged, force_calls=grown.force_calls,
                              highest_node_eV=float(grown.energies_eV[1:-1].max()),
                              forward_barrier_eV=grown.forward_barrier_eV), None
