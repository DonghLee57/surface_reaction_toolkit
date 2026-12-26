"""Adsorption candidates before anything is relaxed: one start per
symmetry-distinct arrangement of a molecule on a slab, with how many
arrangements of the cell each one stands for.

:func:`adsorption_candidates` finds the slab's sites, keeps one site per
symmetry orbit, and on each places every conformer, binding atom or group and
orientation (:mod:`.starts`).  Two starts that an operation of the site maps
onto each other, like atoms exchanged, are one candidate; two sites of one
orbit are one site.  A candidate's ``multiplicity`` is the number of
arrangements in the cell it stands for: the size of its site's orbit times
the number of distinct images its site's operations make of it.  Summed over
the candidates it counts every arrangement the starts reach, so nothing is
lost by the reduction, only repeated work.

Each candidate is named by where it points: ``t2b`` lies over a top with its
reference axis toward the nearest bridge on both sides, ``h2t-b`` over a
hollow toward a top on one side and a bridge on the other, ``upright`` with
that axis along the site's direction.  The reference axis is the line of a
binding group on one line (H2 side-on), so the names are the ones studies
of H2 on metals use (``t2b``, ``b2h``, ``h2t``).  Any other binding has no
line of its own and is named by how it was turned (``g-tilt0-az30``).

:func:`write_candidates` keeps the result as extxyz files and a table;
:mod:`.figures` draws it.  Works on any slab and any molecule; nothing here
knows which metal or which adsorbate it was given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .orientations import (
    Orientation,
    in_plane_images,
    on_one_line,
    same_arrangement,
    site_rotations,
)
from .placement import METAL_SITE_KINDS, site_axis, slab_sites
from .starts import binding_alternatives, enumerate_starts

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from typing import Any

    from ase import Atoms

    from ..symmetry.operations import SymmetryOperation
    from .sites import Site

__all__ = ["AdsorptionCandidate", "AdsorptionCandidates", "adsorption_candidates",
           "write_candidates"]

#: one letter per site kind in a candidate's name
KIND_LETTER = {"top": "t", "bridge": "b", "hollow": "h", "dangling": "d", "group": "g"}
#: half-angle (degrees) of the cone along which a candidate's axis points at a site
POINTING_CONE_DEG = 2.0
#: an axis this close to the site's direction (cosine) stands upright
UPRIGHT_COSINE = 0.99


@dataclass
class AdsorptionCandidate:
    """One symmetry-distinct start: the slab with the molecule appended last."""

    label: str
    name: str
    site: object
    conformer: int
    binding: object
    orientation: Orientation
    structure: object
    axis_deg: float | None
    site_multiplicity: int
    images: list = field(repr=False)

    @property
    def orientation_multiplicity(self) -> int:
        """Distinct arrangements its site's operations make of it."""
        return len(self.images)

    @property
    def multiplicity(self) -> int:
        """Arrangements in the cell it stands for."""
        return self.site_multiplicity * self.orientation_multiplicity

    def record(self, site_names: Mapping[str, str] | None = None) -> dict:
        """The candidate as a row of a table; ``site_names`` -- ``{label: name}`` to show."""
        names = site_names or {}
        o = self.orientation
        return dict(label=self.label, name=self.name, site=self.site.label,
                    site_name=names.get(self.site.label, self.site.label),
                    site_kind=self.site.kind, conformer=self.conformer,
                    binding=(list(self.binding) if isinstance(self.binding, tuple)
                             else self.binding),
                    tilt_deg=o.tilt_deg, azimuth_deg=round(o.azimuth_deg, 4),
                    spin_deg=o.spin_deg, axis_deg=self.axis_deg,
                    site_multiplicity=self.site_multiplicity,
                    orientation_multiplicity=self.orientation_multiplicity,
                    multiplicity=self.multiplicity)


@dataclass
class AdsorptionCandidates:
    """The slab's sites and the candidates on one representative of each orbit."""

    slab: object
    molecule_atoms: int
    representatives: list
    every_site: list
    candidates: list
    n_tried: int

    def on(self, site: Site) -> list:
        """The candidates on one representative site."""
        return [c for c in self.candidates if c.site is site]

    @property
    def arrangements(self) -> int:
        """Arrangements in the cell the candidates stand for."""
        return sum(c.multiplicity for c in self.candidates)

    def table(self, site_names: Mapping[str, str] | None = None) -> str:
        """The candidates as a Markdown table."""
        return _table(self, site_names)


def _toward(site, every_site, cell, u) -> str:
    """The kind of the nearest site along the in-plane unit vector ``u``."""
    cone = math.cos(math.radians(POINTING_CONE_DEG))
    best = None
    for other in every_site:
        d = in_plane_images(other.position[:2] - site.position[:2], cell)
        lengths = np.linalg.norm(d, axis=1)
        along = lengths[(lengths >= 0.1) & (d @ u >= lengths * cone)]
        if len(along) and (best is None or along.min() < best[0]):
            best = (float(along.min()), other.kind)
    return KIND_LETTER.get(best[1], best[1]) if best else "x"


def _axis(site, orientation) -> np.ndarray:
    """The reference axis of the placed molecule, in the lab frame."""
    return site_axis(site) @ orientation.rotation() @ np.array([1.0, 0.0, 0.0])


def _name(site, every_site, cell, axis) -> tuple[str, float | None]:
    """``(name, in-plane angle of the axis mod 180)``; see the module docstring."""
    head = KIND_LETTER.get(site.kind, site.kind)
    if abs(float(axis @ site.direction)) > UPRIGHT_COSINE:
        return f"{head}-upright", None
    u = np.asarray(axis[:2], float)
    u = u / np.linalg.norm(u)
    angle = round(math.degrees(math.atan2(u[1], u[0])) % 180.0, 2)
    angle = 0.0 if angle >= 180.0 else angle
    ends = [_toward(site, every_site, cell, s * u) for s in (1.0, -1.0)]
    tail = ends[0] if ends[0] == ends[1] else "-".join(sorted(ends))
    return f"{head}2{tail}", angle


def _images(x, symbols, rotations) -> list:
    """The distinct arrangements the site's rotations make of ``x``."""
    identity = [np.eye(3)]
    out = []
    for w in rotations:
        y = x @ np.asarray(w).T
        if not any(same_arrangement(z, y, symbols, identity) for z in out):
            out.append(y)
    return out


def adsorption_candidates(slab: Atoms, molecule: Atoms,
                          binding: int | str | Sequence[int] = 0, *,
                          conformers: Sequence | None = None,
                          kinds: Iterable[str] = METAL_SITE_KINDS,
                          operations: Iterable[SymmetryOperation] | None = None,
                          tilts_deg: Sequence[float] = (0.0, 90.0),
                          azimuth_step_deg: float | str = "sites",
                          height_A: float | str = "bonded",
                          bond_length_A: float | None = None,
                          valences: Mapping[str, int] | None = None,
                          groups: str = "O-H",
                          n_workers: int = 1) -> AdsorptionCandidates:
    """Every symmetry-distinct start of ``molecule`` on the sites of ``slab``.

    ``binding`` is an atom index, a tuple of indices for a group bound
    eta-n (``(0, 1)`` for H2 side-on), a list of such alternatives, or
    ``"all"``.  ``conformers`` are other gas geometries of the same molecule
    to try too.  The orientations are the ``tilts_deg`` from the site's
    direction and, about it, ``azimuth_step_deg``: ``"sites"`` (default)
    turns the molecule toward the nearest site of every orbit, a number is a
    fixed step, ``None`` one azimuth.  ``height_A="bonded"`` starts a single
    binding atom a covalent bond length from its site's atoms; a group needs
    a height in A.  ``kinds`` are the site kinds of
    :func:`.placement.slab_sites`; ``"group"`` puts the binding atom a
    hydrogen bond beyond the H of every surface group ``groups`` (``"O-H"``,
    a silanol), ``bond_length_A`` when given.  ``operations`` are the slab's
    layer operations, found when not given.  ``n_workers`` processes share out
    the sites, to the same result.
    """
    from ..symmetry import surface_operations

    if operations is None:
        operations = surface_operations(slab)
    representatives, every = slab_sites(slab, kinds=kinds, operations=operations,
                                        valences=valences, groups=groups)
    gas = [molecule, *(conformers or [])]
    choices = binding_alternatives(binding, len(molecule))
    if (isinstance(height_A, str) and any(isinstance(b, tuple) for b in choices)
            and set(kinds) & set(METAL_SITE_KINDS)):
        raise ValueError("a binding group sits a height over its site: give height_A in A")
    starts, n_tried = enumerate_starts(
        slab, representatives, operations, list(enumerate(gas)), choices,
        tilts_deg=tilts_deg, azimuth_step_deg=azimuth_step_deg, height_A=height_A,
        bond_length_A=bond_length_A, every_site=every, n_workers=n_workers)

    n = len(molecule)
    candidates = []
    for start in starts:
        site = start["site"]
        structure = start["structure"]
        symbols = structure.get_chemical_symbols()[-n:]
        x = structure.positions[-n:] - site.position
        rotations = site_rotations(site, operations, slab.cell)
        b = start["binding"]
        o = start["orientation"]
        if isinstance(b, tuple) and on_one_line(gas[0].positions[list(b)]):
            name, angle = _name(site, every, slab.cell, _axis(site, o))
        else:                      # no line of its own: say how it was turned
            name = (f"{KIND_LETTER.get(site.kind, site.kind)}-tilt{o.tilt_deg:g}"
                    f"-az{o.azimuth_deg:.4g}"
                    + (f"-spin{o.spin_deg:g}" if o.tilt_deg else ""))
            angle = None
        candidates.append(AdsorptionCandidate(
            label=start["label"], name=name, site=site,
            conformer=start["conformer"], binding=start["binding"],
            orientation=start["orientation"], structure=structure, axis_deg=angle,
            site_multiplicity=int(site.multiplicity),
            images=_images(x, symbols, rotations)))
    _tell_apart(candidates, len(gas) > 1, len(choices) > 1)
    return AdsorptionCandidates(slab=slab, molecule_atoms=n,
                                representatives=representatives, every_site=every,
                                candidates=candidates, n_tried=n_tried)


def _tell_apart(candidates, by_conformer, by_binding):
    """Candidates of one name on one site get their conformer, binding and,
    still alike, their axis angle (Fe(110): ``t2b`` along a row and along
    [001])."""
    def key(c):
        return (c.site.label, c.name)
    for c in candidates:
        if by_conformer:
            c.name = f"{c.name}_c{c.conformer}"
        if by_binding:
            b = c.binding
            c.name += "_" + ("eta" + ".".join(map(str, b)) if isinstance(b, tuple)
                             else f"at{b}")
    counts = {}
    for c in candidates:
        counts[key(c)] = counts.get(key(c), 0) + 1
    seen = {}
    for c in candidates:
        if counts[key(c)] < 2:
            continue
        suffix = (f"{c.axis_deg:.0f}deg" if c.axis_deg is not None
                  else f"t{c.orientation.tilt_deg:g}")
        name = f"{c.name}-{suffix}"
        here = (c.site.label, name)
        seen[here] = seen.get(here, 0) + 1
        c.name = name if seen[here] == 1 else f"{name}-{seen[here]}"


def write_candidates(result: Any, directory: str | Path,
                     site_names: Mapping[str, str] | None = None) -> dict:
    """Write the slab and the candidates under ``directory``.

    ``slab.extxyz`` is the clean slab; ``candidates/NN_<site>_<name>.extxyz``
    one file per candidate, its ``info`` carrying the candidate's
    ``record()``; ``candidates.extxyz`` all of them as frames;
    ``candidates.md`` the result's ``table()``.  ``result`` is
    :func:`adsorption_candidates`'s or
    :func:`.dissociated.dissociated_candidates`'s.  ``site_names`` maps a site
    label to the name to show (``{"hollow3-L2": "fcc hollow"}``).  Returns
    the paths.
    """
    from ase.io import write

    out = Path(directory)
    each = out / "candidates"
    each.mkdir(parents=True, exist_ok=True)
    for old in each.glob("*.extxyz"):
        old.unlink()
    clean = result.slab.copy()
    clean.info = {}
    write(out / "slab.extxyz", clean, format="extxyz")
    frames = []
    for k, c in enumerate(result.candidates):
        record = c.record(site_names)
        atoms = c.structure.copy()
        atoms.calc = None
        atoms.info = {key: (-1.0 if value is None else
                            ",".join(map(str, value)) if isinstance(value, list) else value)
                      for key, value in record.items()}
        atoms.info["index"] = k
        site = record["site_name"].replace(" ", "-")
        write(each / f"{k:02d}_{site}_{c.name}.extxyz", atoms, format="extxyz")
        frames.append(atoms)
    write(out / "candidates.extxyz", frames, format="extxyz")
    (out / "candidates.md").write_text(result.table(site_names), encoding="utf-8")
    return dict(slab=out / "slab.extxyz", candidates=each,
                frames=out / "candidates.extxyz", table=out / "candidates.md")


def _table(result, site_names=None) -> str:
    names = site_names or {}
    lines = [(f"{result.n_tried} placements tried, {len(result.candidates)} "
              f"symmetry-distinct, standing for {result.arrangements} arrangements "
              f"in the cell."), "",
             ("| # | site | candidate | tilt (deg) | axis (deg) | "
              "site x orientation = arrangements |"),
             "|---|---|---|---|---|---|"]
    for k, c in enumerate(result.candidates):
        axis = "normal" if c.axis_deg is None else f"{c.axis_deg:.2f}"
        site = names.get(c.site.label, c.site.label)
        lines.append(f"| {k:02d} | {site} ({c.site.label}) | {c.name} | "
                     f"{c.orientation.tilt_deg:g} | {axis} | {c.site_multiplicity} x "
                     f"{c.orientation_multiplicity} = {c.multiplicity} |")
    return "\n".join(lines) + "\n"
