"""Candidates relaxed to the minima they lead to, and read back: the end
states a transition-state search starts and ends at.

:func:`relax_candidates` takes the result of
:func:`.candidates.adsorption_candidates`,
:func:`.dissociated.dissociated_candidates`,
:func:`.bidentate.bidentate_candidates` or
:func:`.coverage.coverage_candidates` -- any :class:`CandidateSet` -- and, for
every candidate:

1. scales it to the calculator's lattice (``scale``, the ratio of the
   lattice constant the calculator holds to the one the slab was built
   with), so the relaxed surface is not under strain;
2. relaxes every atom free to move to a minimum
   (:func:`~srxnkit.atoms.relax_to_minimum`,
   eigenmode following, so a start on a saddle is pushed off it);
3. verifies the minimum of what is adsorbed, one molecule or several, by its
   partial Hessian, the surface held: no imaginary mode above the floor;
4. reads it back: the site each adsorbate atom ended nearest
   (:func:`.placement.nearest_site`), its height, and the adsorbate's bond
   graph -- whole (H2) or in pieces (H + H), cut at :data:`PIECE_BOND_SCALE`
   -- and how far apart the pieces are, and names the end state by them;
5. marks a state reached before, by the same pieces on the same sites, the
   pieces as far apart within :data:`SAME_SEPARATION_A`, an energy
   within :data:`SAME_ENERGY_EV`, and every atom on one of the other within
   :data:`SAME_DISPLACEMENT_A` once the two are laid on each other
   (:func:`~srxnkit.atoms.match_structures`), as the same minimum.  Without the
   last, a molecule turned about its own axis, or two sites given one name, whose
   energies happen to be near would be one.

Each relaxed structure is written under ``directory`` as it is done and
read back on the next call, so a long run is resumed rather than repeated.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .placement import nearest_site

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles.following import FollowingSettings

__all__ = ["PIECE_BOND_SCALE", "SAME_DISPLACEMENT_A", "SAME_ENERGY_EV",
           "SAME_SEPARATION_A", "CandidateSet", "RelaxedCandidate", "relax_candidates",
           "write_relaxed"]

#: two relaxed candidates with the same end state and energies this close are
#: one minimum, eV.  Symmetry-equivalent copies of one state, reached from
#: different starts, came out up to 4.4 meV apart (H pairs on Cu(111),
#: 3x3x4, 7net-omni, fmax 0.02 eV/A): the soft modes of the slab settle a
#: little differently each time.  The bar sits above that, and at half the
#: 20 meV a slab size is converged to.
SAME_ENERGY_EV = 0.010
#: ... and their pieces as far apart within this, A
SAME_SEPARATION_A = 0.1
#: ... and no atom farther from its partner than this, A, when one structure is
#: laid on the other.  Copies of one state came out up to 0.31 A apart (H pairs on
#: Cu(111), EMT, fmax 0.02 eV/A); CO flat over two hollows of Pt(111) and the same
#: turned end for end, 0.6 meV apart, are 1.5 A apart
SAME_DISPLACEMENT_A = 0.5
#: the bond cut that tells a whole adsorbate from its pieces, in units of the
#: covalent radii's sum: looser than the rule new bonds are built by
#: (:data:`~srxnkit.graphs.bonds.BOND_SCALE`, 1.2), because an adsorbed
#: molecule stretches its bonds and is still whole -- H2 is 0.75 A in the gas
#: on 7net-omni (1.21 x 0.62 A, past the building rule), 0.95 A on Fe(110)
#: top (an elongated dihydrogen, 1.53 x); the H of a split H2 sit 1.5 A apart
#: or more.  1.6 x cuts H-H at 0.99 A.
PIECE_BOND_SCALE = 1.6
#: characters of a candidate's name in its file's name: the name of a crowded
#: arrangement lists every site, and paths have a length limit
FILE_NAME_LENGTH = 80


class CandidateSet(Protocol):
    """What :func:`relax_candidates` reads of a set of candidates.  Each of
    ``candidates`` has a ``label``, a ``name``, a ``record()`` with its
    ``site_name``, and a ``structure``: the atoms of ``slab``, then what is
    adsorbed."""

    slab: Atoms
    every_site: Sequence
    candidates: Sequence


@dataclass
class RelaxedCandidate:
    """One candidate after relaxation, read back."""

    index: int
    label: str
    name: str
    start: str
    structure: object = field(repr=False)
    energy_eV: float
    converged: bool
    force_calls: int
    escaped_saddles: int
    imaginary_meV: list
    end_sites: tuple
    heights_A: tuple
    pieces: tuple
    separations_A: tuple = ()
    same_as: int | None = None

    @property
    def end_state(self) -> str:
        """The pieces the adsorbate is in, the sites they ended on and, split,
        how far apart they are."""
        apart = (f", {'/'.join(f'{d:.2f}' for d in self.separations_A)} A apart"
                 if self.separations_A else "")
        return f"{self.sites_state}{apart}"

    @property
    def sites_state(self) -> str:
        """The pieces it ended as, and the sites they are on."""
        return f"{'+'.join(self.pieces)} @ {'+'.join(self.end_sites)}"

    def same_state(self, other: RelaxedCandidate) -> bool:
        """The same pieces on the same sites, as far apart."""
        a, b = self.separations_A, other.separations_A
        return (self.sites_state == other.sites_state and len(a) == len(b)
                and all(abs(x - y) <= SAME_SEPARATION_A for x, y in zip(a, b)))

    @property
    def is_minimum(self) -> bool:
        """Whether it converged and no mode is imaginary."""
        return self.converged and not self.imaginary_meV

    def record(self) -> dict:
        """The result as a row of a table."""
        return dict(index=self.index, label=self.label, name=self.name,
                    start=self.start, energy_eV=self.energy_eV,
                    converged=self.converged, force_calls=self.force_calls,
                    escaped_saddles=self.escaped_saddles,
                    imaginary_meV=",".join(f"{v:.2f}" for v in self.imaginary_meV) or "none",
                    end_state=self.end_state,
                    heights_A=",".join(f"{h:.3f}" for h in self.heights_A),
                    same_as=-1 if self.same_as is None else self.same_as)


def _scaled(atoms, scale: float):
    out = atoms.copy()
    out.set_cell(np.asarray(atoms.cell) * scale, scale_atoms=True)
    return out


def _pieces(symbols, x, cell=None, pbc=(False, False, False),
            scale: float = PIECE_BOND_SCALE) -> tuple:
    """The formulas of the bonded pieces, sorted -- ``("H2",)`` whole,
    ``("H", "H")`` split -- and the shortest distance between every two
    pieces (periodic images counted), sorted."""
    from ..graphs.bonds import bond_pairs, connected_pieces
    from ..numerics import minimum_image
    from ..reactions import hill_formula
    x = np.asarray(x, float)
    members = connected_pieces(range(len(symbols)),
                               bond_pairs(x, list(symbols), cell, pbc, scale=scale))
    d = x[:, None, :] - x[None, :, :]
    if np.asarray(pbc, bool).any():
        d = minimum_image(d, cell, pbc)
    dist = np.linalg.norm(d, axis=2)
    apart = sorted(float(dist[np.ix_(a, b)].min())
                   for k, a in enumerate(members) for b in members[k + 1:])
    return (tuple(sorted(hill_formula([symbols[i] for i in g]) for g in members)),
            tuple(apart))


def _read_back(structure, n_adsorbate, sites, site_names,
               scale: float = PIECE_BOND_SCALE) -> tuple:
    names = site_names or {}
    x = structure.positions[-n_adsorbate:]
    symbols = structure.get_chemical_symbols()[-n_adsorbate:]
    top = structure.positions[:-n_adsorbate, 2].max()
    ends = []
    for p in x:
        site, _ = nearest_site(sites, p, structure.cell)
        ends.append(names.get(site.label, site.label))
    pieces, apart = _pieces(symbols, x, np.asarray(structure.cell), structure.pbc, scale)
    return tuple(sorted(ends)), tuple(float(z - top) for z in x[:, 2]), pieces, apart


def _file_name(index: int, name: str) -> str:
    """The file of a relaxed candidate.  ``@`` is replaced: ASE reads what
    follows it in a file's name as the number of a structure in the file."""
    return f"{index:02d}_{name.replace('@', '-')[:FILE_NAME_LENGTH]}.extxyz"


def relax_candidates(result: CandidateSet, calculator: Calculator | None, directory: str | Path,
                     *, scale: float = 1.0, settings: FollowingSettings | None = None,
                     site_names: Mapping[str, str] | None = None,
                     floor_meV: float = 1.0, indices: Iterable[int] | None = None,
                     bond_scale: float = PIECE_BOND_SCALE,
                     same_energy_eV: float = SAME_ENERGY_EV,
                     same_displacement_A: float | None = SAME_DISPLACEMENT_A) -> list:
    """Relax and read back the candidates of ``result``; see the module
    docstring.  ``directory`` keeps one ``NN_<name>.extxyz`` per relaxed
    candidate (a long name cut short, ``@`` replaced), reused when present; ``indices`` relaxes only those
    candidates; ``bond_scale`` is the cut of the read-back's pieces,
    ``same_energy_eV`` the energy two equal end states may differ by, and
    ``same_displacement_A`` how far an atom may be from its partner in the
    other (``None``: end state and energy alone decide).
    ``settings`` are the
    :class:`~srxnkit.saddles.FollowingSettings` of the relaxation.
    Returns the :class:`RelaxedCandidate` records in candidate order."""
    from ase.io import read, write

    from ..atoms import match_structures, relax_to_minimum
    from ..saddles import FollowingSettings

    settings = settings or FollowingSettings(fmax=0.02, curvature_method="lanczos")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    sites = [replace(s, position=np.asarray(s.position) * scale)   # with the lattice
             for s in result.every_site]
    records = []
    for k, c in enumerate(result.candidates):
        if indices is not None and k not in indices:
            continue
        n_ads = len(c.structure) - len(result.slab)
        path = out / _file_name(k, c.name)
        if path.exists():
            relaxed = read(path)
            info = relaxed.info
            energy, converged = float(info["energy_eV"]), bool(info["converged"])
            calls, escaped = int(info["force_calls"]), int(info["escaped_saddles"])
            # extxyz reads "a,b" back as an array, "a" as a float
            value = info["imaginary_meV"]
            imaginary = ([] if isinstance(value, str) and value in ("", "none")
                         else [float(v) for v in np.atleast_1d(value)])
        else:
            start = _scaled(c.structure, scale)
            run = relax_to_minimum(start, calculator, settings=settings, verify=False,
                                   tag=f"{c.label} {c.name}")
            relaxed = run["atoms"]
            adsorbate = list(range(len(relaxed) - n_ads, len(relaxed)))
            check = relax_to_minimum(relaxed, calculator, active=adsorbate,
                                     settings=settings, floor_meV=floor_meV,
                                     tag=f"{c.label} {c.name} adsorbate")
            relaxed = check["atoms"]
            energy = float(check["energy_eV"])
            converged = bool(run["converged"] and check["converged"])
            calls = int(run["force_calls"] + check["force_calls"]
                        + check["verification"]["force_calls"])
            escaped = int(run["escaped_saddles"] + check["escaped_saddles"])
            imaginary = [v for v in check["verification"]["imaginary_meV"]
                         if v > floor_meV]
        ends, heights, pieces, apart = _read_back(relaxed, n_ads, sites, site_names,
                                                  bond_scale)
        record = RelaxedCandidate(k, c.label, c.name, c.record(site_names)["site_name"],
                                  relaxed, energy, converged, calls, escaped,
                                  imaginary, ends, heights, pieces, apart)
        if not path.exists():
            relaxed = relaxed.copy()
            relaxed.calc = None
            relaxed.info = record.record()
            write(path, relaxed, format="extxyz")
        records.append(record)
    for r in records:              # the first of a set of equal minima stands
        for q in records:
            if q.index >= r.index:
                break
            if (q.same_as is None and q.same_state(r)
                    and abs(q.energy_eV - r.energy_eV) < same_energy_eV
                    and (same_displacement_A is None
                         or match_structures(q.structure, r.structure).max_disp_A
                         <= same_displacement_A)):
                r.same_as = q.index
                break
    return records


def write_relaxed(records: Iterable[RelaxedCandidate], path: str | Path, title: str,
                  reference_eV: float | None = None) -> Path:
    """A Markdown table of ``records``: energies (relative to
    ``reference_eV``, or to the lowest), the end states, the distinct minima."""
    zero = (reference_eV if reference_eV is not None
            else min(r.energy_eV for r in records))
    distinct = [r for r in records if r.same_as is None]
    count = Counter(r.end_state for r in distinct)
    lines = [f"# {title}", "",
             (f"{len(records)} candidates relaxed -> {len(distinct)} distinct minima "
             f"({sum(r.is_minimum for r in records)} verified: converged, no imaginary "
             f"mode of the adsorbate).  Energies relative to "
             f"{'the reference' if reference_eV is not None else 'the lowest'}, eV."),
             "",
             ("| # | start | end state | E (eV) | heights (A) | imaginary (meV) | "
             "force calls | same as |"),
             "|---|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(
            f"| {r.index:02d} | {r.start}: {r.name} | {r.end_state} | "
            f"{r.energy_eV - zero:+.3f} | {', '.join(f'{h:.2f}' for h in r.heights_A)} | "
            f"{', '.join(f'{v:.1f}' for v in r.imaginary_meV) or '-'} | "
            f"{r.force_calls} | {'' if r.same_as is None else f'{r.same_as:02d}'} |")
    lines += ["", "Distinct end states: "
              + "; ".join(f"{s} (x{n})" for s, n in count.most_common())]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)
