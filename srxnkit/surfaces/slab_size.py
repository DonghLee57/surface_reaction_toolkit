"""How thick and how wide a slab an adsorption calculation needs: the
smallest that holds the adsorption energy, against what each size costs.

A slab model has three sizes, and each errs in its own way:

* **thickness** -- too few layers and the adsorbate feels the slab's other
  face, the relaxed layers have no bulk under them;
* **lateral cell** -- too small and the adsorbate meets its periodic images:
  one H per 2x2 cell is a quarter monolayer, not an isolated H;
* **vacuum** -- too thin and the slab meets its image across the gap.

What each costs differs too.  A force call of a machine-learned potential
(or of a local-orbital code) costs in proportion to the atoms, so the
thickness and the lateral cell set the cost and the vacuum costs nothing;
plane waves pay for the vacuum as well.

The decision here:

1. **vacuum** is not converged but checked: a potential that builds its
   energy from neighbors within a ``cutoff_A`` -- a message-passing network
   included, whose messages travel only along edges shorter than the cutoff
   -- has no edge across a gap wider than the cutoff, so its energy does not
   depend on the vacuum once the gap is wider (:func:`vacuum_gap`).  Taller
   adsorbates, a molecule standing up, need the gap above them.
2. **thickness**, then **lateral cell**, are each scanned at the other's
   current value: the adsorption energy of a probe (one adsorbate on its
   preferred site) relaxed on each size, ``E(slab + adsorbate) - E(slab) -
   E(gas)``.
3. a size is **converged** when its adsorption energy is within
   ``tolerance_eV`` of every larger size tried (:func:`smallest_converged`):
   the largest one tried is the reference, so it is never itself accepted,
   and at least three sizes are needed for the comparison to mean
   anything.  The tolerance belongs below the error of the method itself --
   a finite-size error that matters no more than the potential's own.
4. of the sizes that pass, the **cheapest** is taken; its cost is the
   measured time of one force call, which with the force calls per
   candidate and the number of candidates gives the cost of the campaign.

Nothing here knows a material or an adsorbate: the slab comes from
``build(layers, size)``, the probe from ``place(slab)``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics import reduced_lattice

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from ase import Atoms
    from ase.calculators.calculator import Calculator

    from ..saddles.following import FollowingSettings

__all__ = ["SizePoint", "scan_slab_size", "smallest_converged", "vacuum_gap",
           "wide_enough", "write_size_scan"]


@dataclass
class SizePoint:
    """One slab size, its probe's adsorption energy and its cost."""

    layers: int
    size: tuple
    n_atoms: int
    adsorption_eV: float
    seconds_per_call: float
    force_calls: int
    cell_length_A: float = 0.0

    @property
    def image_distance_A(self) -> float:
        """The probe's distance to its nearest periodic image: the shortest
        in-plane lattice vector."""
        return self.cell_length_A

    @property
    def label(self) -> str:
        """Cells along each side and layers: ``3x3x4``."""
        return f"{self.size[0]}x{self.size[1]}x{self.layers}"


def vacuum_gap(atoms: Atoms) -> float:
    """The empty height between the highest atom and the periodic image of
    the lowest, A (the cell's third vector taken along z)."""
    z = atoms.positions[:, 2]
    return float(np.asarray(atoms.cell)[2, 2] - (z.max() - z.min()))


def _relax(atoms, calculator, settings, tag):
    from ..atoms import relax_to_minimum
    run = relax_to_minimum(atoms, calculator, settings=settings, verify=False, tag=tag)
    return float(run["energy_eV"]), int(run["force_calls"]), run["atoms"]


def _seconds_per_call(atoms, calculator, repeats: int = 3) -> float:
    a = atoms.copy()
    a.calc = calculator
    a.get_forces()                     # the first call builds the graph
    start = time.perf_counter()
    for _ in range(repeats):
        a.positions[-1, 2] += 1e-3
        a.get_forces()
    return (time.perf_counter() - start) / repeats


def scan_slab_size(build: Callable, place: Callable, calculator: Calculator,
                   gas_energy_eV: float, *, layers: Sequence[int],
                   sizes: Sequence[tuple[int, int]],
                   settings: FollowingSettings | None = None,
                   directory: str | Path | None = None) -> list:
    """The probe's adsorption energy on every ``(layers, size)`` pair of the
    scan: ``layers`` thicknesses at ``sizes[0]``... -- pass a single size to
    scan thickness, a single thickness to scan the cell.  ``build(layers,
    size)`` returns the clean slab with its constraints, ``place(slab)`` the
    slab with the adsorbate on it.  ``directory``, when given, keeps each
    relaxed adsorbed slab as ``<label>.extxyz``.  Returns :class:`SizePoint` s."""
    from ..saddles import FollowingSettings
    settings = settings or FollowingSettings(fmax=0.02, curvature_method="lanczos")
    points = []
    for n in layers:
        for size in sizes:
            clean = build(n, tuple(size))
            e_clean, calls_clean, _ = _relax(clean, calculator, settings,
                                            f"{size} x {n} clean")
            adsorbed = place(clean)
            e_ads, calls_ads, relaxed = _relax(adsorbed, calculator, settings,
                                        f"{size} x {n} adsorbed")
            a = np.asarray(adsorbed.cell)[:2, :2]
            shortest = float(np.linalg.norm(
                reduced_lattice(a, (True, True)), axis=1).min())
            point = SizePoint(n, tuple(size), len(adsorbed),
                              e_ads - e_clean - gas_energy_eV,
                              _seconds_per_call(adsorbed, calculator),
                              calls_clean + calls_ads, shortest)
            if directory is not None:
                from pathlib import Path

                from ase.io import write
                Path(directory).mkdir(parents=True, exist_ok=True)
                relaxed.calc = None
                write(Path(directory) / f"{point.label}.extxyz", relaxed)
            points.append(point)
    return points


def carry_adsorbate(adsorbed: Atoms, n_slab: int, slab: Atoms,
                    scale: float = 1.0) -> Atoms:
    """``slab`` with the adsorbate of ``adsorbed`` (its atoms past the first
    ``n_slab``) put where it sat: in-plane from the first atom of the top
    layer, height from the top layer, both times ``scale`` (the ratio of the two slabs'
    lattice constants).  A candidate made on one cell is checked on a wider
    or thicker one of the same lattice this way -- the lattice repeats from
    the same origin, so the sites keep their place."""
    def first_on_top(positions):
        z = positions[:, 2]
        return positions[int(np.flatnonzero(z > z.max() - 0.1)[0])]

    source = np.asarray(adsorbed.positions)
    target = np.asarray(slab.positions)
    origin, anchor = first_on_top(source[:n_slab]), first_on_top(target)
    moved = source[n_slab:].copy()
    moved = anchor + scale * (moved - origin)
    out = slab.copy()
    extra = adsorbed[n_slab:].copy()
    extra.set_constraint()
    extra.positions = moved
    out += extra
    return out


def smallest_converged(points: Iterable[SizePoint], key: Callable,
                       tolerance_eV: float) -> SizePoint | None:
    """The cheapest point whose adsorption energy is within ``tolerance_eV``
    of every larger one along ``key`` (``lambda p: p.layers``), or ``None``
    when none is, or fewer than three were tried."""
    ordered = sorted(points, key=key)
    if len(ordered) < 3:
        return None
    for k, p in enumerate(ordered[:-1]):
        if all(abs(q.adsorption_eV - p.adsorption_eV) <= tolerance_eV
               for q in ordered[k + 1:]):
            return p
    return None


def wide_enough(points: Iterable[SizePoint], converged: SizePoint,
                extent_A: float) -> SizePoint | None:
    """The cheapest point whose cell keeps an adsorbate ``extent_A`` across
    -- the two H of a split H2 -- as far from its images as the probe was
    at ``converged``: image distance at least ``converged``'s plus
    ``extent_A``.  ``None`` when no point tried is that wide."""
    need = converged.image_distance_A + extent_A
    wide = [p for p in points if p.image_distance_A >= need - 1e-6]
    return min(wide, key=lambda p: p.n_atoms) if wide else None


def write_size_scan(thickness: Iterable[SizePoint], lateral: Iterable[SizePoint],
                    path: str | Path, *, tolerance_eV: float, title: str,
                    cutoff_A: float | None = None, gap_A: float | None = None,
                    force_calls_per_candidate: int | None = None,
                    n_candidates: int | None = None, current: str | None = None,
                    extent_A: float = 0.0) -> tuple:
    """The scans as a Markdown table, each size's difference from the
    largest, the decision and its reasons; returns ``(thickness choice,
    lateral choice)``."""
    from pathlib import Path
    lines = [f"# {title}", ""]
    if cutoff_A is not None and gap_A is not None:
        lines += [f"**Vacuum.** The gap above the slab is {gap_A:.1f} A against the "
                  f"potential's {cutoff_A:g} A cutoff: "
                  + ("no neighbor across it, so the energy does not depend on it."
                     if gap_A > cutoff_A else "neighbors across it -- widen the vacuum."),
                  ""]
    chosen = []
    for name, points, key in (("Thickness", thickness, lambda p: p.layers),
                              ("Lateral cell", lateral, lambda p: p.image_distance_A)):
        best = smallest_converged(points, key, tolerance_eV)
        probe_best = best
        if name == "Lateral cell" and best is not None and extent_A > 0:
            best = wide_enough(points, best, extent_A)
        chosen.append(best)
        ordered = sorted(points, key=key)
        ref = ordered[-1]
        lines += [(f"**{name}** (tolerance {tolerance_eV * 1000:g} meV, reference "
                  f"{ref.label}):"), "",
                  ("| slab | atoms | image distance (A) | E_ads (eV) | - largest (meV) "
                  "| max to any larger (meV) | s / force call | |"),
                  "|---|---|---|---|---|---|---|---|"]
        for k, p in enumerate(ordered):
            larger = [abs(q.adsorption_eV - p.adsorption_eV) for q in ordered[k + 1:]]
            spread = f"{max(larger) * 1000:.1f}" if larger else "-"
            mark = ", ".join(m for m, on in (
                ("**chosen**", p is best),
                ("probe converged", p is probe_best and p is not best),
                ("current", bool(current) and p.label == current)) if on)
            lines.append(f"| {p.label} | {p.n_atoms} | {p.image_distance_A:.2f} | "
                         f"{p.adsorption_eV:.4f} | "
                         f"{(p.adsorption_eV - ref.adsorption_eV) * 1000:+.1f} | {spread} | "
                         f"{p.seconds_per_call:.2f} | {mark} |")
        if name == "Lateral cell" and probe_best is not None and extent_A > 0:
            why = (f"The probe is within the tolerance from {probe_best.label} on (its "
                   f"image {probe_best.image_distance_A:.2f} A away); an adsorbate "
                   f"{extent_A:g} A across needs {probe_best.image_distance_A + extent_A:.2f}"
                   f" A to keep its far atom as far from the image: "
                   + (f"{best.label}." if best else "wider than any cell tried."))
        else:
            why = (f"Chosen: {best.label}, the smallest within the tolerance of every "
                   f"larger one." if best else "None within the tolerance: scan further.")
        lines += ["", why, ""]
    if all(chosen) and force_calls_per_candidate and n_candidates:
        t = chosen[1].seconds_per_call * force_calls_per_candidate * n_candidates
        lines += [(f"**Cost.** {n_candidates} candidates x about "
                  f"{force_calls_per_candidate} force calls x "
                  f"{chosen[1].seconds_per_call:.2f} s = {t / 3600:.1f} h on one "
                  f"process."), ""]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tuple(chosen)
