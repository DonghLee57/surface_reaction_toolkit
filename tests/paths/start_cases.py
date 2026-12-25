"""First images of a band made three ways, and what each costs.

Straight lines, the image-dependent pair potential (ASE) and
:func:`srxnkit.paths.ligand_images`, each relaxed as a band on the same
potential with the same settings.  The molecules have a force field made from
their graph: a Morse well for each bond, 4 eV deep, a spring between atoms two
bonds apart, and a wall between the others; the adatom is EMT.

``python tests/paths/start_cases.py`` prints the table of
``docs/BENCHMARKS.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from srxnkit.graphs.bonds import bonded_neighbors, molecule_bonds
from srxnkit.numerics import rotation_about
from srxnkit.paths import (
    NEBSettings,
    image_report,
    ligand_images,
    match_ligands,
    nudged_elastic_band,
)

STARTS = ("straight", "IDPP", "graph")
SETTINGS = NEBSettings(n_images=7, fmax=0.05, max_steps=400)
#: a kept bond this many times its length is torn
TORN = 1.5


@dataclass(frozen=True)
class StartCase:
    name: str
    a: np.ndarray
    b: np.ndarray
    symbols: list
    bonds: list
    potential: Callable             # flat positions of the atoms not held
    held: tuple = ()
    cell: np.ndarray | None = None
    pbc: tuple = (False, False, False)


def graph_force_field(x, bonds):
    """``f(flat positions) -> (energy, forces)`` with its minimum at ``x``."""
    n = len(x)
    near = bonded_neighbors(range(n), bonds)
    bonded = {tuple(sorted(b)) for b in bonds}
    angle = {(i, j) for c in near for i in near[c] for j in near[c] if i < j} - bonded
    i, j = np.triu_indices(n, 1)
    pairs = list(zip(i.tolist(), j.tolist()))
    r0 = np.linalg.norm(x[j] - x[i], axis=1)
    bond = np.array([p in bonded for p in pairs])
    bend = np.array([p in angle for p in pairs])
    wall = ~bond & ~bend
    reach = np.minimum(r0, 2.4)

    def potential(flat):
        y = np.reshape(flat, (-1, 3))
        d = y[j] - y[i]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        t = np.exp(-2.0 * (r - r0))
        energy = np.where(bond, 4.0 * (1 - t) ** 2, 0.0)
        slope = np.where(bond, 16.0 * (1 - t) * t, 0.0)
        energy += np.where(bend, 1.5 * (r - r0) ** 2, 0.0)
        slope += np.where(bend, 3.0 * (r - r0), 0.0)
        short = np.where(wall, np.minimum(r - reach, 0.0), 0.0)
        energy += 5.0 * short**2
        slope += 10.0 * short
        force = np.zeros_like(y)
        pull = (slope / r)[:, None] * d
        np.add.at(force, i, pull)
        np.add.at(force, j, -pull)
        return float(energy.sum()), force.ravel()
    return potential


def _turned(x, rows, center, axis, degrees):
    y = x.copy()
    y[rows] = (x[rows] - center) @ rotation_about(
        np.asarray(axis, float), np.deg2rad(degrees)).T + center
    return y


def molecules():
    from test_bridging_ligands import dimer
    from test_ligand_motion import tetramethyl
    x, symbols, bonds = tetramethyl()
    potential = graph_force_field(x, bonds)

    def case(name, y):
        return StartCase(name, x, y, symbols, bonds, potential)
    yield case("Ti(CH3)4 turned by 150 degrees",
               _turned(x, slice(None), x[0], (1, 2, 0.5), 150))
    y = x.copy()
    for c, degrees in ((1, 120), (5, -120)):
        y = _turned(y, [c + 1, c + 2, c + 3], y[c], y[c] - y[0], degrees)
    yield case("two methyls of it turned by 120", y)
    y = x.copy()
    y[1:5], y[5:9] = x[5:9], x[1:5]
    order, _ = match_ligands(x, y, symbols, bonds, bonds, exchange_ligands=False)
    yield case("two methyls of it exchanged", y[order])
    x, symbols, bonds = dimer()
    yield StartCase("[Al(CH3)2(OCH3)]2 turned by 150", x,
                    _turned(x, slice(None), np.zeros(3), (0, 1, 0), 150),
                    symbols, bonds, graph_force_field(x, bonds))


def on_copper():
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS

    def case(name, slab, final_of):
        slab.set_constraint(FixAtoms(mask=[a.tag > 0 for a in slab]))
        ends = [slab, final_of(slab)]
        for end in ends:
            end.calc = EMT()
            BFGS(end, logfile=None).run(fmax=0.01, steps=200)
        held = tuple(i for i, a in enumerate(slab) if a.tag > 0)
        free = [i for i in range(len(slab)) if i not in held]

        def potential(flat):
            atoms = slab.copy()
            atoms.positions[free] = np.reshape(flat, (-1, 3))
            atoms.calc = EMT()
            return atoms.get_potential_energy(), atoms.get_forces()[free].ravel()
        bonds = [b for b in molecule_bonds(slab) if set(b) <= set(free)]
        return StartCase(name, ends[0].positions, ends[1].positions,
                         slab.get_chemical_symbols(), bonds, potential, held,
                         slab.cell[:], tuple(slab.pbc))

    slab = fcc100("Cu", (2, 2, 2), vacuum=6.0)
    add_adsorbate(slab, "Cu", 1.8, "hollow")

    def next_hollow(atoms):
        out = atoms.copy()
        out.positions[-1, 0] += atoms.cell[0, 0] / 2
        return out
    yield case("Cu adatom on Cu(100), hop", slab, next_hollow)


def first_images(case, how):
    n = SETTINGS.n_images
    if how == "graph":
        return ligand_images(case.a, case.b, case.symbols, case.bonds, n_images=n,
                             held=case.held, cell=case.cell, pbc=case.pbc)
    straight = case.a + np.linspace(0, 1, n + 2)[:, None, None] * (case.b - case.a)
    if how == "straight":
        return straight
    from ase import Atoms
    from ase.mep import NEB
    images = [Atoms(case.symbols, x, cell=case.cell, pbc=case.pbc) for x in straight]
    with np.errstate(all="ignore"):             # not finite when two atoms coincide
        NEB(images, method="improvedtangent").interpolate("idpp")
    return np.array([image.positions for image in images])


def measured(case, how) -> dict:
    """Of the start: the closest contact and the shortest bond; of the band
    run from it: converged or not, force calls, bonds torn, highest energy."""
    start = first_images(case, how)
    setting = dict(held=case.held, cell=case.cell, pbc=case.pbc)
    before = image_report(start, case.symbols, case.bonds, **setting)
    if not before.finite:
        return dict(contact=np.nan, bond=np.nan, converged=False, calls=0, torn=0,
                    bonds=len(case.bonds), top=np.nan)
    free = [i for i in range(len(case.a)) if i not in case.held]
    flat = start[:, free].reshape(len(start), -1)
    band = nudged_elastic_band(case.potential, flat[0], flat[-1], SETTINGS, images=flat)
    x = np.repeat(case.a[None], len(start), axis=0)
    x[:, free] = np.reshape(band.images, (len(start), -1, 3))
    torn = 0
    for i, j in case.bonds:
        r = np.linalg.norm(x[:, j] - x[:, i], axis=1)
        torn += bool(r.max() > TORN * max(r[0], r[-1]))
    return dict(contact=before.contact, bond=before.squeeze, converged=band.converged,
                calls=band.force_calls, torn=torn, bonds=len(case.bonds),
                top=float(np.max(band.energies_eV) - band.energies_eV[0]))


def cases():
    return [*molecules(), *on_copper()]


if __name__ == "__main__":
    print("| Path | Start | Closest contact | Shortest bond | Force calls | Bonds torn "
          "| Highest, eV |\n|---|---|---|---|---|---|---|")
    for case_ in cases():
        for how_ in STARTS:
            m = measured(case_, how_)
            if not np.isfinite(m["contact"]):
                print(f"| {case_.name} | {how_} | no images: atoms coincide | | | | |")
                continue
            print(f"| {case_.name} | {how_} | {m['contact']:.2f} | {m['bond']:.2f} | "
                  f"{m['calls']}{'' if m['converged'] else ' (not converged)'} | "
                  f"{m['torn']} of {m['bonds']} | {m['top']:.2f} |", flush=True)
