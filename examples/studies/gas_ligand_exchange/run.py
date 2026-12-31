"""BTBMMo + CPME in the gas: is the ligand exchange barrier lower than one band says?

    python examples/studies/gas_ligand_exchange/run.py build
    python examples/studies/gas_ligand_exchange/run.py network
    python examples/studies/gas_ligand_exchange/run.py band EDGE
    python examples/studies/gas_ligand_exchange/run.py connect EDGE [--explore N]
    python examples/studies/gas_ligand_exchange/run.py coordinate EDGE
    python examples/studies/gas_ligand_exchange/run.py connect EDGE --ends coordinated
    ... [--model omni|nano]

Mo(NtBu)2(NMe2)2 (BTBMMo) and cyclopentyl methyl ether (CPME) with SevenNet
7net-omni, ``omol25_high`` head (trained on the omega-B97M-V molecular
data, dispersion included). Each stage keeps its results under
``runs/mo_cpme/`` and the next one starts from them.  Needs SevenNet
(``sevenn``), and RDKit for ``build``.

``--model nano`` uses SevenNet 7net-nano-6.0 instead, about three times
cheaper per force call. Its results go to ``runs/mo_cpme_nano/``. Its
``band`` and ``connect`` stages start from the 7net-omni complexes of the
edge, relaxed again on the nano surface. Its barriers belong to the nano
surface; they are not the omega-B97M-V numbers. The nano checkpoint
records no training data; a single-head materials model of the PBE kind
has next to no dispersion, which the omega-B97M-V head of 7net-omni
carries. ``--model nano-d3`` adds Grimme's D3 with Becke-Johnson damping
and PBE parameters (``torch_dftd``) and writes to ``runs/mo_cpme_nano-d3/``.

Every stage writes its progress to ``<stage><edge>.log`` in its folder, one
line per band step, ARTn push and step, dimer step, exploration search and
connection cycle. Follow it with ``Get-Content -Wait`` or ``tail -f``.

* ``build``: both molecules from bond geometry, relaxed alone.
* ``network``: the gas network at depth 1 (adduct, sigma-bond
  metathesis), every molecule relaxed alone; prints the edges with their
  reaction energies.
* ``band EDGE``: one climbing band between the reactant and product
  complexes of that edge (:func:`gas_network_bands`), the barrier a single
  NEB gives.
* ``connect EDGE``: :func:`connected_path` between the same two complexes,
  ARTn exploration from both ends, lower routes, early stopping.
* ``coordinate EDGE``: the exchange in two steps. The complexes of ``band``
  hold the ether 6 A from Mo, so a band between them breaks both bonds
  before it makes any. Here the ether oxygen first binds Mo (the adduct),
  then the methyl moves from O to the amido N it faces (the transferred
  complex). Both are relaxed; one band joins them. ``connect EDGE --ends
  coordinated`` then explores between these two. ``--reuse`` keeps the two
  complexes already relaxed and reruns only the band.

``saddle EDGE --start band-top|no-vdw-top``: the methyl-transfer saddle by
eigenvector following on a finite-difference Hessian, from the band's
climbing image or from the D3-free nano band's (where C-O and C-N are equal),
checked by its modes and descended both ways.

``migrate EDGE --start no-vdw-top``: the second step of the route that
saddle found, the methyl from the metal onto the nitrogen: a band from the
intermediate the saddle descended to (methyl on the metal) to the
transferred complex, then eigenvector following from its climbing image.

Every band keeps all its images: ``<name>_images.extxyz`` for the bands of
``band`` and ``coordinate`` (their profile, with the Mo-O, Mo-N, C-O and C-N
distances per image, in the stage's json), and
``<tag>_cycle<n>_band.extxyz`` for each band of ``connect``.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "runs"
OMNI = RUNS / "mo_cpme"
OUT = OMNI
MODAL = "omol25_high"
MODEL = "omni"


def calculator():
    from sevenn.calculator import SevenNetCalculator
    if MODEL == "nano":
        return SevenNetCalculator("7net-nano-6.0")
    if MODEL == "nano-d3":
        from ase.calculators.mixing import SumCalculator
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        return SumCalculator([SevenNetCalculator("7net-nano-6.0"),
                              TorchDFTD3Calculator(xc="pbe", damping="bj", device="cpu")])
    return SevenNetCalculator("7net-omni", modal=MODAL)


def _bonds(atoms) -> set:
    """Bonded pairs by covalent radii (natural cutoffs, 1.2 times, no skin)."""
    from ase.neighborlist import NeighborList, natural_cutoffs
    nl = NeighborList(natural_cutoffs(atoms, mult=1.2), self_interaction=False,
                      bothways=False, skin=0.0)
    nl.update(atoms)
    return {tuple(sorted((i, int(j)))) for i in range(len(atoms))
            for j in nl.get_neighbors(i)[0]}


def _omni_complexes(edge: int):
    """The 7net-omni complexes of ``edge``, relaxed again with this model."""
    from ase.optimize import BFGS
    out, kept = [], []
    for side in ("initial", "final"):
        atoms = read(OMNI / f"edge{edge}_{side}.extxyz")
        atoms.info.pop("energy_eV", None)     # the 7net-omni energy, not this model's
        before = _bonds(atoms)
        atoms.calc = calculator()
        BFGS(atoms, logfile=str(OUT / f"edge{edge}_{side}_bfgs.log")).run(fmax=0.01,
                                                                          steps=2000)
        kept.append(_bonds(atoms) == before)
        out.append(atoms)
    changed = sorted({i for pair in _bonds(out[0]) ^ _bonds(out[1]) for i in pair})
    return out[0], out[1], changed, tuple(kept)


# -- geometry from bond lengths and angles -------------------------------------
def _perpendicular(u):
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    v = np.cross(u, a)
    return v / np.linalg.norm(v)


def _tetrahedral_from(axis, length, phase=0.0):
    """Three bonds at 109.5 deg to ``-axis`` (the bond already made)."""
    u = axis / np.linalg.norm(axis)
    p = _perpendicular(u)
    q = np.cross(u, p)
    c, s = np.cos(np.radians(180 - 109.47)), np.sin(np.radians(180 - 109.47))
    out = []
    for k in range(3):
        t = phase + 2 * np.pi * k / 3
        out.append(length * (c * u + s * (np.cos(t) * p + np.sin(t) * q)))
    return out


def _add_methyl(symbols, positions, carbon, axis, phase=0.0):
    for h in _tetrahedral_from(axis, 1.09, phase):
        symbols.append("H")
        positions.append(positions[carbon] + h)


def btbmmo() -> Atoms:
    """Mo(=NtBu)2(NMe2)2: tetrahedral Mo, linear imido, planar amido."""
    symbols, positions = ["Mo"], [np.zeros(3)]
    corners = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3)
    for k, u in enumerate(corners):
        if k < 2:                                   # =N-C(CH3)3
            n = 1.75 * u
            cq = n + 1.45 * u
            symbols += ["N", "C"]
            positions += [n, cq]
            iq = len(positions) - 1
            for b in _tetrahedral_from(u, 1.53):
                symbols.append("C")
                positions.append(positions[iq] + b)
                _add_methyl(symbols, positions, len(positions) - 1, b, phase=0.3)
        else:                                       # -N(CH3)2, planar
            n = 1.95 * u
            symbols.append("N")
            positions.append(n)
            i_n = len(positions) - 1
            p = _perpendicular(u)
            for sign in (1, -1):
                b = 1.46 * (np.cos(np.radians(60)) * u + sign * np.sin(np.radians(60)) * p)
                symbols.append("C")
                positions.append(positions[i_n] + b)
                _add_methyl(symbols, positions, len(positions) - 1, b)
    return Atoms(symbols, positions=positions)


def cpme() -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("COC1CCCC1"))
    AllChem.EmbedMolecule(m, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(m)
    return Atoms([a.GetSymbol() for a in m.GetAtoms()],
                 positions=m.GetConformer().GetPositions())


def _relaxed(atoms, name):
    from ase.optimize import BFGS
    out = atoms.copy()
    out.calc = calculator()
    BFGS(out, logfile=str(OUT / f"{name}_bfgs.log")).run(fmax=0.02, steps=1000)
    write(OUT / f"{name}.extxyz", out)
    return out


def build(_args):
    t = time.time()
    record = {}
    for name, atoms in (("btbmmo", btbmmo()), ("cpme", cpme())):
        out = _relaxed(atoms, name)
        out.calc = calculator()
        record[name] = dict(formula=out.get_chemical_formula(), atoms=len(out),
                            energy_eV=float(out.get_potential_energy()))
        print(name, record[name])
    record["seconds"] = time.time() - t
    (OUT / "build.json").write_text(json.dumps(record, indent=1))


def _network():
    from srxnkit.networks import gas_phase_network
    return gas_phase_network(read(OUT / "btbmmo.extxyz"), read(OUT / "cpme.extxyz"),
                             max_depth=1)


def network(_args):
    """Every molecule of every depth-1 state relaxed alone; the levels."""
    from srxnkit.networks import realize_gas_network
    from srxnkit.reactions import molecules_of

    t = time.time()
    net = _network()
    real = realize_gas_network(net, [read(OUT / "btbmmo.extxyz"), read(OUT / "cpme.extxyz")],
                               calculator())
    with open(OUT / "realized.pkl", "wb") as fh:
        pickle.dump(real["states"], fh)
    rows = []
    for k, e in enumerate(net.edges):
        rows.append(dict(edge=k, target=net.names[e.target], family=e.family,
                         products=list(molecules_of(net.states[e.target])),
                         reaction_eV=real["levels_eV"][e.target]))
        print(f"{k:2d} {net.names[e.target]:<4} {e.family:<22} "
              f"{real['levels_eV'][e.target]:8.3f} eV  {molecules_of(net.states[e.target])}")
    (OUT / "network.json").write_text(json.dumps(
        dict(edges=rows, seconds=time.time() - t), indent=1, default=str))


def _complexes(edge: int):
    """The reactant and product complexes of ``edge``, as
    :func:`gas_network_bands` builds them (:func:`band_complexes`); and the
    atoms the move changes (indices into the complexes)."""
    from srxnkit.networks.compute_gas import band_complexes, reactant_structure

    net = _network()
    e = net.edges[edge]
    if e.source == net.root:      # the reactants side by side, each relaxed already
        source_atoms = reactant_structure([read(OUT / "btbmmo.extxyz"),
                                           read(OUT / "cpme.extxyz")])
    else:
        with open(OUT / "realized.pkl", "rb") as fh:
            source_atoms = pickle.load(fh)[e.source].atoms
    _, _, _, after = net.moves(e.source, e.target)[0]
    got = band_complexes(source_atoms, net.states[e.source], after, calculator(),
                         tag=f"edge {edge}")
    index = {i: n for n, i in enumerate(got["ids"])}
    return (got["reactant"], got["product"], sorted(index[i] for i in got["changed"]),
            (got["reactant_kept"], got["product_kept"]))


def _band_images(step, name: str, roles=None) -> dict:
    """All images of the band ``barrier_between`` relaxed, endpoints included,
    to ``<name>_images.extxyz``; and its profile: each image's energy above
    the first and, given the ``roles`` of :func:`_roles`, the four distances
    of the metathesis."""
    images = step["path"]["images"]
    write(OUT / f"{name}_images.extxyz", images)
    energies = [float(a.info["energy_eV"]) for a in images]
    profile = dict(images=f"{name}_images.extxyz",
                   energy_eV=[e - energies[0] for e in energies])
    if roles is not None:
        metal, nitrogen, carbon, oxygen = roles
        for label, (i, j) in dict(metal_O=(metal, oxygen), metal_N=(metal, nitrogen),
                                  C_O=(carbon, oxygen), C_N=(carbon, nitrogen)).items():
            profile[f"{label}_A"] = [float(a.get_distance(i, j)) for a in images]
    return profile


def band(args):
    """One climbing band between the complexes: the barrier a single NEB gives."""
    from srxnkit.atoms import barrier_between
    t = time.time()
    if MODEL == "omni":
        initial, final, changed, ok = _complexes(args.edge)
    else:
        initial, final, changed, ok = _omni_complexes(args.edge)
    write(OUT / f"edge{args.edge}_initial.extxyz", initial)
    write(OUT / f"edge{args.edge}_final.extxyz", final)
    print(f"complexes keep their graphs: reactant {ok[0]}, product {ok[1]}; "
          f"reacting atoms {changed}")
    step = barrier_between(initial, final, calculator(), refine="dimer",
                           tag=f"edge{args.edge}")
    record = dict(edge=args.edge, model=MODEL, graphs_kept=ok, reacting_atoms=changed,
                  barrier_eV=step["barrier_eV"], elementary=step["elementary"],
                  converged=step["converged"],
                  reaction_eV=float(final.get_potential_energy()
                                    - initial.get_potential_energy()),
                  seconds=time.time() - t)
    if step["ts_atoms"] is not None:
        write(OUT / f"edge{args.edge}_band_ts.extxyz", step["ts_atoms"])
    try:
        roles = _roles(initial, final)
    except ValueError:              # not an M-N + C-O metathesis
        roles = None
    record["band"] = _band_images(step, f"edge{args.edge}_band", roles)
    print(json.dumps(record, indent=1, default=str))
    (OUT / f"edge{args.edge}_band.json").write_text(json.dumps(record, indent=1, default=str))


def _roles(initial, final):
    """Metal, leaving N, migrating C and accepting O of a metathesis
    M-N + C-O -> M-O + C-N, from the bonds the two complexes differ in."""
    from ase.data import atomic_numbers
    lost, made = _bonds(initial) - _bonds(final), _bonds(final) - _bonds(initial)
    shared = {i for p in lost for i in p} & {i for p in made for i in p}
    symbols = initial.get_chemical_symbols()
    metal = max(shared, key=lambda i: atomic_numbers[symbols[i]])
    (nitrogen,) = [j for p in lost if metal in p for j in p if j != metal]
    (oxygen,) = [j for p in made if metal in p for j in p if j != metal]
    (carbon,) = [j for p in lost if oxygen in p for j in p if j != oxygen]
    return metal, nitrogen, carbon, oxygen


def _fragment(atoms, start) -> list:
    """The atoms bonded, directly or not, to ``start``."""
    bonds, seen, todo = _bonds(atoms), {start}, [start]
    while todo:
        i = todo.pop()
        for a, b in bonds:
            for j in ((b,) if a == i else (a,) if b == i else ()):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
    return sorted(seen)


def _adduct_start(atoms, metal, nitrogen, carbon, oxygen, distance=3.0,
                  reach_A=(2.6, 3.4), samples=3000, seed=0):
    """The ether moved rigidly so its oxygen sits ``distance`` from the metal,
    on a face of the coordination tetrahedron that holds ``nitrogen``, with
    its migrating carbon ``reach_A`` from that nitrogen. Of ``samples``
    random orientations per face that make no new bond, the one with the
    most room: the largest smallest distance from the ether to the rest of
    the complex (the oxygen-metal distance left out). At 2.3 A, a Mo-O bond
    length, hardly any orientation clears the tBu and NMe2 groups of
    Mo(NtBu)2(NMe2)2; from 3.0 A the relaxation decides whether the oxygen
    binds."""
    from scipy.spatial.transform import Rotation
    x = atoms.get_positions()
    ether = _fragment(atoms, oxygen)
    rest = [i for i in range(len(atoms)) if i not in ether]
    ligands = [j for a, b in _bonds(atoms) for j in (a, b)
               if metal in (a, b) and j != metal and j in rest]
    local = x[ether] - x[oxygen]
    c = ether.index(carbon)
    skip = (np.array(ether)[:, None] == oxygen) & (np.array(rest)[None] == metal)
    wanted = _bonds(atoms)
    trial = atoms.copy()
    best, clearance = None, -np.inf
    for trans in (j for j in ligands if j != nitrogen):
        u = x[metal] - x[trans]
        o = x[metal] + distance * u / np.linalg.norm(u)
        for r in Rotation.random(samples, random_state=seed + trans).as_matrix():
            y = local @ r.T + o
            if not reach_A[0] <= np.linalg.norm(y[c] - x[nitrogen]) <= reach_A[1]:
                continue
            d = np.linalg.norm(y[:, None] - x[rest][None], axis=2)
            gap = float(np.min(np.where(skip, np.inf, d)))
            if gap <= clearance:
                continue
            pos = trial.get_positions()
            pos[ether] = y
            trial.set_positions(pos)
            if _bonds(trial) == wanted:
                best, clearance = y, gap
    out = atoms.copy()
    pos = out.get_positions()
    pos[ether] = best
    out.set_positions(pos)
    return out, clearance


def _transferred_start(adduct, metal, nitrogen, carbon, oxygen, length=1.47):
    """The methyl moved from the oxygen onto the nitrogen, its hydrogens
    turned to point away from the nitrogen. The amido nitrogen is planar;
    the new bond leaves its plane on the side the methyl came from, at the
    tetrahedral angle to the metal-nitrogen bond."""
    x = adduct.get_positions()
    bonds = _bonds(adduct)
    methyl = [carbon] + [j for a, b in bonds for j in (a, b)
                         if carbon in (a, b) and j != carbon
                         and adduct[j].symbol == "H"]
    partners = [j for a, b in bonds for j in (a, b)
                if nitrogen in (a, b) and j != nitrogen and j != carbon]
    a, b, c = (x[j] - x[nitrogen] for j in partners[:3])
    u = np.cross(b - a, c - a)
    u /= np.linalg.norm(u)
    if u @ (x[carbon] - x[nitrogen]) < 0:
        u = -u
    away = x[nitrogen] - x[metal]
    away /= np.linalg.norm(away)
    tilt = np.radians(109.47 - 90.0)
    u = np.cos(tilt) * u + np.sin(tilt) * away
    from scipy.spatial.transform import Rotation
    hydrogens = x[methyl[1:]] - x[carbon]
    turn, _ = Rotation.align_vectors([u], [hydrogens.mean(axis=0)])
    out = adduct.copy()
    pos = out.get_positions()
    pos[carbon] = x[nitrogen] + length * u
    pos[methyl[1:]] = pos[carbon] + turn.apply(hydrogens)
    out.set_positions(pos)
    return out


def coordinate(args):
    """The exchange in two steps: the ether binds the metal, then the methyl
    moves from O to N. One band over the second step."""
    from ase.optimize import BFGS

    from srxnkit.atoms import barrier_between
    t = time.time()
    initial = read(OUT / f"edge{args.edge}_initial.extxyz")
    final = read(OUT / f"edge{args.edge}_final.extxyz")
    metal, nitrogen, carbon, oxygen = _roles(initial, final)
    relaxed = {}
    start, clearance = _adduct_start(initial, metal, nitrogen, carbon, oxygen)
    for name, atoms in (("adduct", start), ("transferred", None)):
        kept = OUT / f"edge{args.edge}_{name}.extxyz"
        if args.reuse and kept.exists():
            relaxed[name] = read(kept)
            continue
        if atoms is None:
            atoms = _transferred_start(relaxed["adduct"], metal, nitrogen, carbon, oxygen)
        atoms.calc = calculator()
        BFGS(atoms, logfile=str(OUT / f"edge{args.edge}_{name}_bfgs.log")).run(
            fmax=0.01, steps=3000)
        write(OUT / f"edge{args.edge}_{name}.extxyz", atoms)
        relaxed[name] = atoms
    adduct, moved = relaxed["adduct"], relaxed["transferred"]
    bonded = lambda a, i, j: tuple(sorted((i, j))) in _bonds(a)
    shape = {name: dict(metal_O=bonded(a, metal, oxygen), metal_N=bonded(a, metal, nitrogen),
                        C_O=bonded(a, carbon, oxygen), C_N=bonded(a, carbon, nitrogen),
                        distances_A={k: float(a.get_distance(i, j)) for k, (i, j) in dict(
                            metal_O=(metal, oxygen), metal_N=(metal, nitrogen),
                            C_O=(carbon, oxygen), C_N=(carbon, nitrogen)).items()})
             for name, a in (("adduct", adduct), ("transferred", moved))}
    print(json.dumps(shape, indent=1))
    energy = {name: float(a.get_potential_energy()) for name, a in dict(
        separated_reactants=initial, adduct=adduct, transferred=moved,
        separated_products=final).items()}
    step = barrier_between(adduct, moved, calculator(), refine="dimer",
                           tag=f"edge{args.edge} transfer")
    if step["ts_atoms"] is not None:
        write(OUT / f"edge{args.edge}_transfer_band_ts.extxyz", step["ts_atoms"])
    record = dict(edge=args.edge, model=MODEL, roles=dict(
                      metal=metal, nitrogen=nitrogen, carbon=carbon, oxygen=oxygen),
                  reacting_atoms=sorted((metal, nitrogen, carbon, oxygen)),
                  start_clearance_A=float(clearance), shape=shape,
                  energy_from_separated_reactants_eV={
                      k: v - energy["separated_reactants"] for k, v in energy.items()},
                  barrier_eV=step["barrier_eV"], elementary=step["elementary"],
                  converged=step["converged"],
                  band=_band_images(step, f"edge{args.edge}_transfer_band",
                                    (metal, nitrogen, carbon, oxygen)),
                  seconds=time.time() - t)
    print(json.dumps(record, indent=1, default=str))
    (OUT / f"edge{args.edge}_coordinated_band.json").write_text(
        json.dumps(record, indent=1, default=str))


def saddle(args):
    """The methyl-transfer saddle by eigenvector following (P-RFO on a
    finite-difference Hessian), from a start chosen by ``--start``:

    * ``band-top``: the climbing image of this model's transfer band;
    * ``no-vdw-top``: the climbing image of the nano band without D3, which
      sits where C-O and C-N are equal.

    ``--follow lowest`` climbs the lowest Hessian mode. ``--follow transfer``
    climbs the one that overlaps most with the migrating carbon moving from the
    oxygen to the nitrogen; a single-atom hint overlaps most with that carbon's
    stiff C-H stretches, and from the D3-free top it climbed one at
    +88 eV/A^2 into a 5.6 eV wall. Converged, the saddle's modes are
    checked (one imaginary) and it is descended both ways, matched against the
    adduct and the transferred complex."""
    from srxnkit.atoms import find_saddle
    from srxnkit.saddles import EigenvectorFollowingSettings
    t = time.time()
    adduct = read(OUT / f"edge{args.edge}_adduct.extxyz")
    moved = read(OUT / f"edge{args.edge}_transferred.extxyz")
    roles = json.loads((OUT / f"edge{args.edge}_coordinated_band.json").read_text())["roles"]
    metal, nitrogen, carbon, oxygen = (roles[k] for k in ("metal", "nitrogen", "carbon",
                                                          "oxygen"))
    source = dict(band_top=OUT / f"edge{args.edge}_transfer_band_ts.extxyz",
                  no_vdw_top=HERE / "runs" / "mo_cpme_nano"
                  / f"edge{args.edge}_transfer_band_ts.extxyz")[args.start.replace("-", "_")]
    start = read(source)
    x = start.get_positions()
    direction = None
    if args.follow == "transfer":
        direction = np.zeros_like(x)
        direction[carbon] = ((x[nitrogen] - x[oxygen])
                             / np.linalg.norm(x[nitrogen] - x[oxygen]))
    tag = f"edge{args.edge}_saddle_{args.start}"
    out = find_saddle(start, calculator(), method="eigenvector", direction=direction,
                      settings=EigenvectorFollowingSettings(fmax=0.01, max_steps=300,
                                                            recompute_every=20),
                      initial=adduct, final=moved, workdir=OUT, tag=tag)
    found = out["atoms"]

    def distances(a):
        return {k: float(a.get_distance(i, j)) for k, (i, j) in dict(
            metal_O=(metal, oxygen), metal_N=(metal, nitrogen), C_O=(carbon, oxygen),
            C_N=(carbon, nitrogen)).items()}
    found_record, checked = out["saddle"], out["verification"] or {}
    record = dict(edge=args.edge, model=MODEL, start=args.start, follow=args.follow,
                  start_file=str(source),
                  start_distances_A=distances(start), converged=found_record["converged"],
                  reason=found_record["reason"], steps=found_record["steps"],
                  force_calls=found_record["force_calls"],
                  energy_above_adduct_eV=out.get("initial_barrier_eV"),
                  energy_above_transferred_eV=out.get("final_barrier_eV"),
                  saddle_distances_A=distances(found), order=checked.get("order"),
                  imaginary_meV=checked.get("imaginary_meV"),
                  descent=out["descent"], trusted=out["trusted"],
                  verdicts=[(v["id"], v["severity"]) for v in out["guards"]["verdicts"]
                            if v["severity"] in ("WARN", "FAIL")],
                  seconds=time.time() - t)
    print(json.dumps(record, indent=1, default=str))
    (OUT / f"{tag}.json").write_text(json.dumps(record, indent=1, default=str))


def migrate(args):
    """The second step of the metal-assisted route: the methyl from the metal
    onto the nitrogen. The intermediate is the minimum the ``saddle`` stage
    descended to on its far side (methyl on the metal, alkoxide bound); the
    end is the transferred complex. One band between them (all images kept),
    then eigenvector following from its climbing image on the lowest mode,
    checked by its modes and descended both ways."""
    from srxnkit.atoms import barrier_between, find_saddle
    from srxnkit.saddles import EigenvectorFollowingSettings
    t = time.time()
    adduct = read(OUT / f"edge{args.edge}_adduct.extxyz")
    moved = read(OUT / f"edge{args.edge}_transferred.extxyz")
    first = json.loads((OUT / f"edge{args.edge}_saddle_{args.start}.json").read_text())
    roles = json.loads((OUT / f"edge{args.edge}_coordinated_band.json").read_text())["roles"]
    metal, nitrogen, carbon, oxygen = (roles[k] for k in ("metal", "nitrogen", "carbon",
                                                          "oxygen"))
    sides = {side: read(OUT / f"edge{args.edge}_saddle_{args.start}_descent_{side}.extxyz")
             for side in ("plus", "minus")}
    on_metal = [side for side, a in sides.items()
                if tuple(sorted((metal, carbon))) in _bonds(a)]
    if len(on_metal) != 1:
        raise SystemExit(f"no single descent with the methyl on the metal: {on_metal}")
    middle = sides[on_metal[0]]
    middle.calc = calculator()
    tag = f"edge{args.edge}_migrate"
    step = barrier_between(middle, moved, calculator(), refine="dimer", tag=tag)
    profile = _band_images(step, f"{tag}_band", (metal, nitrogen, carbon, oxygen))
    top = step["path"]["images"][int(np.argmax(profile["energy_eV"][1:-1])) + 1]
    found = find_saddle(top, calculator(), method="eigenvector",
                        settings=EigenvectorFollowingSettings(fmax=0.01, max_steps=300,
                                                              recompute_every=20),
                        initial=middle, final=moved, workdir=OUT, tag=f"{tag}_saddle")

    def distances(a):
        return {k: float(a.get_distance(i, j)) for k, (i, j) in dict(
            metal_O=(metal, oxygen), metal_N=(metal, nitrogen), metal_C=(metal, carbon),
            C_O=(carbon, oxygen), C_N=(carbon, nitrogen)).items()}
    e_adduct = adduct.get_potential_energy()
    e_middle = middle.get_potential_energy()
    result, checked = found["saddle"], found["verification"] or {}
    record = dict(
        edge=args.edge, model=MODEL, intermediate_side=on_metal[0],
        intermediate_above_adduct_eV=e_middle - e_adduct,
        first_saddle_above_adduct_eV=first["energy_above_adduct_eV"],
        band=dict(barrier_eV=step["barrier_eV"], elementary=step["elementary"],
                  converged=step["converged"], **profile),
        saddle=dict(converged=result["converged"], reason=result["reason"],
                    steps=result["steps"], force_calls=result["force_calls"],
                    above_adduct_eV=result["energy_eV"] - e_adduct,
                    above_intermediate_eV=result["energy_eV"] - e_middle,
                    order=checked.get("order"), imaginary_meV=checked.get("imaginary_meV"),
                    distances_A=distances(found["atoms"]), descent=found["descent"]),
        intermediate_distances_A=distances(middle), transferred_distances_A=distances(moved),
        trusted=found["trusted"],
        verdicts=[(v["id"], v["severity"]) for v in found["guards"]["verdicts"]
                  if v["severity"] in ("WARN", "FAIL")],
        seconds=time.time() - t)
    print(json.dumps(record, indent=1, default=str))
    (OUT / f"{tag}.json").write_text(json.dumps(record, indent=1, default=str))


def _point_at(a, b, da, db, near):
    """The point ``da`` from ``a`` and ``db`` from ``b``, in the plane of ``a``,
    ``b`` and ``near``, on ``near``'s side; None when no such point exists."""
    ab = b - a
    d = np.linalg.norm(ab)
    if d > da + db or d < abs(da - db):
        return None
    u = ab / d
    along = (da ** 2 - db ** 2 + d ** 2) / (2 * d)
    side = (near - a) - ((near - a) @ u) * u
    if np.linalg.norm(side) < 1e-6:
        side = _perpendicular(u)
    side /= np.linalg.norm(side)
    return a + along * u + np.sqrt(max(da ** 2 - along ** 2, 0.0)) * side


def _methyl(atoms, carbon) -> list:
    return [carbon] + [j for a, b in _bonds(atoms) for j in (a, b)
                       if carbon in (a, b) and j != carbon and atoms[j].symbol == "H"]


def _move_methyl(atoms, carbon, target, group=None):
    """``atoms`` with the methyl carbon at ``target``, its hydrogens moved with it."""
    group = group or _methyl(atoms, carbon)
    out = atoms.copy()
    pos = out.get_positions()
    pos[group] += target - pos[carbon]
    out.set_positions(pos)
    return out


def _metal_methyl(args):
    """The intermediate the first saddle descended to with the methyl on the metal."""
    roles = json.loads((OUT / f"edge{args.edge}_coordinated_band.json").read_text())["roles"]
    metal, carbon = roles["metal"], roles["carbon"]
    for side in ("plus", "minus"):
        a = read(OUT / f"edge{args.edge}_saddle_{args.start}_descent_{side}.extxyz")
        if tuple(sorted((metal, carbon))) in _bonds(a):
            return a, roles
    raise SystemExit("no descent of the first saddle holds the methyl on the metal")


def shift(args):
    """The second step: the methyl from the metal onto a nitrogen bound to it,
    a 1,2-shift through a three-center metal-C-N saddle. For each target
    (``--to``: the amido N of the reaction, or an imido N), the carbon is put
    ``2.30`` A from the metal and ``1.95`` A from that nitrogen, its hydrogens
    carried along, and eigenvector following climbs the lowest Hessian mode
    from there; the saddle is checked by its modes and descended both ways.
    The imido product is also relaxed, from the methyl put on that nitrogen."""
    from ase.optimize import BFGS

    from srxnkit.atoms import find_saddle
    from srxnkit.saddles import EigenvectorFollowingSettings
    t = time.time()
    adduct = read(OUT / f"edge{args.edge}_adduct.extxyz")
    e_adduct = adduct.get_potential_energy()
    middle, roles = _metal_methyl(args)
    metal, carbon, oxygen = roles["metal"], roles["carbon"], roles["oxygen"]
    middle_e = float(middle.info["energy_eV"])
    targets = dict(amido=roles["nitrogen"], imido=args.imido)
    x = middle.get_positions()
    record = dict(edge=args.edge, model=MODEL,
                  intermediate_above_adduct_eV=middle_e - e_adduct, routes={})
    for name, nitrogen in targets.items():
        tag = f"edge{args.edge}_shift_{name}"
        guess = _move_methyl(middle, carbon,
                             _point_at(x[metal], x[nitrogen], 2.30, 1.95, x[carbon]))
        write(OUT / f"{tag}_guess.extxyz", guess)
        found = find_saddle(guess, calculator(), method="eigenvector",
                            settings=EigenvectorFollowingSettings(fmax=0.01, max_steps=300,
                                                                  recompute_every=20),
                            initial=middle, workdir=OUT, tag=tag)
        product = _move_methyl(middle, carbon,
                               _point_at(x[metal], x[nitrogen], 3.0, 1.49, x[carbon]))
        product.calc = calculator()
        BFGS(product, logfile=str(OUT / f"{tag}_product_bfgs.log")).run(fmax=0.01,
                                                                         steps=3000)
        write(OUT / f"{tag}_product.extxyz", product)
        sides = {}
        for side in ("plus", "minus"):
            f = OUT / f"{tag}_descent_{side}.extxyz"
            if f.exists():
                a = read(f)
                sides[side] = dict(
                    above_adduct_eV=float(a.info["energy_eV"]) - e_adduct,
                    methyl_on=[k for k, j in dict(metal=metal, oxygen=oxygen,
                                                  amido_N=roles["nitrogen"],
                                                  imido_N=args.imido).items()
                               if tuple(sorted((carbon, j))) in _bonds(a)])
        s, checked = found["saddle"], found["verification"] or {}
        record["routes"][name] = dict(
            nitrogen=nitrogen, converged=s["converged"], reason=s["reason"],
            steps=s["steps"], force_calls=s["force_calls"],
            saddle_above_adduct_eV=s["energy_eV"] - e_adduct,
            saddle_above_intermediate_eV=s["energy_eV"] - middle_e,
            order=checked.get("order"), imaginary_meV=(checked.get("imaginary_meV") or [])[:3],
            saddle_distances_A=dict(
                metal_C=float(found["atoms"].get_distance(metal, carbon)),
                C_N=float(found["atoms"].get_distance(carbon, nitrogen)),
                C_O=float(found["atoms"].get_distance(carbon, oxygen))),
            descents=sides,
            product_above_adduct_eV=float(product.get_potential_energy() - e_adduct),
            verdicts=[(v["id"], v["severity"]) for v in found["guards"]["verdicts"]
                      if v["severity"] in ("WARN", "FAIL")])
        print(json.dumps({name: record["routes"][name]}, indent=1, default=str), flush=True)
    record["seconds"] = time.time() - t
    (OUT / f"edge{args.edge}_shift.json").write_text(json.dumps(record, indent=1, default=str))


def _restrained(calc, pairs, lengths, k=50.0):
    """``calc`` plus a harmonic restraint ``k (d - d0)^2 / 2`` on each pair.
    ``results["restraint_energy"]`` keeps the restraint's share, so the
    potential energy alone is ``energy - restraint_energy``."""
    from ase.calculators.calculator import Calculator, all_changes

    class Restrained(Calculator):
        implemented_properties = ("energy", "forces")

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            calc.calculate(atoms, ["energy", "forces"], system_changes)
            energy = float(calc.results["energy"])
            forces = np.array(calc.results["forces"], float)
            x = atoms.get_positions()
            extra = 0.0
            for (i, j), d0 in zip(pairs, lengths):
                v = x[j] - x[i]
                d = np.linalg.norm(v)
                extra += 0.5 * k * (d - d0) ** 2
                f = k * (d - d0) * v / d
                forces[i] += f
                forces[j] -= f
            self.results = dict(energy=energy + extra, forces=forces,
                                restraint_energy=extra, free_energy=energy + extra)
    return Restrained()


def scan(args):
    """A relaxed scan of the energy over two distances of the migrating carbon
    (``--cv``: ``C-O,C-N`` or ``C-O,Mo-C``) on a coarse grid: at each point the
    two distances are held by stiff harmonic restraints (50 eV/A^2; the
    restraint's own energy is taken off; ``FixBondLengths`` on two bonds that
    share the carbon failed to converge its iterations) and everything else relaxed
    loosely (``fmax`` 0.05, 150 steps), starting from the previous point of a
    serpentine sweep that begins at the adduct. The surface it gives is the
    lowest energy reachable from that sweep, not a global one: a rough map."""
    from ase.optimize import BFGS
    roles = json.loads((OUT / f"edge{args.edge}_coordinated_band.json").read_text())["roles"]
    carbon = roles["carbon"]
    partner = dict(O=roles["oxygen"], N=roles["nitrogen"], Mo=roles["metal"])
    first, second = (k.split("-")[1] if k.startswith("C-") else k.split("-")[0]
                     for k in args.cv.split(","))
    a_ix, b_ix = partner[first], partner[second]
    lo = dict(O=1.30, N=1.40, Mo=2.05)
    hi = dict(O=3.40, N=4.40, Mo=4.30)
    grid_a = np.linspace(lo[first], hi[first], args.grid)
    grid_b = np.linspace(lo[second], hi[second], args.grid)
    current = read(OUT / f"edge{args.edge}_adduct.extxyz")
    current.info.pop("energy_eV", None)
    group = _methyl(current, carbon)
    energy = np.full((args.grid, args.grid), np.nan)
    e_adduct = read(OUT / f"edge{args.edge}_adduct.extxyz").get_potential_energy()
    tag = f"edge{args.edge}_scan_{first}_{second}"
    base = calculator()
    frames = []
    for i, da in enumerate(grid_a):
        order = range(args.grid) if i % 2 == 0 else reversed(range(args.grid))
        for j in order:
            db = grid_b[j]
            x = current.get_positions()
            target = _point_at(x[a_ix], x[b_ix], da, db, x[carbon])
            if target is None:
                continue
            trial = _move_methyl(current, carbon, target, group)
            trial.calc = _restrained(base, [(carbon, a_ix), (carbon, b_ix)], [da, db])
            BFGS(trial, logfile=None).run(fmax=0.05, steps=150)
            trial.get_potential_energy()
            held = trial.calc.results["restraint_energy"]
            energy[i, j] = trial.calc.results["energy"] - held - e_adduct
            logging.getLogger("srxnkit").info(
                "scan %s=%.2f %s=%.2f: %+.3f eV", first, da, second, db, energy[i, j])
            trial.calc = None
            trial.info.update(cv_a=float(da), cv_b=float(db), restraint_eV=float(held),
                              held_a=float(trial.get_distance(carbon, a_ix)),
                              held_b=float(trial.get_distance(carbon, b_ix)),
                              energy_eV=float(energy[i, j] + e_adduct))
            frames.append(trial.copy())
            current = trial
    write(OUT / f"{tag}.extxyz", frames)
    (OUT / f"{tag}.json").write_text(json.dumps(dict(
        edge=args.edge, model=MODEL, cv=[f"C-{first}", f"C-{second}"],
        grid_a_A=grid_a.tolist(), grid_b_A=grid_b.tolist(),
        energy_above_adduct_eV=[[None if np.isnan(v) else float(v) for v in row]
                                for row in energy]), indent=1))


def connect(args):
    """connected_path between the same complexes: ARTn from both ends
    (pushing the reacting atoms and their neighbors), lower routes, early stops."""
    from srxnkit.atoms import connected_path
    from srxnkit.saddles.artn import ARTnSettings
    t = time.time()
    if args.ends == "coordinated":
        initial = read(OUT / f"edge{args.edge}_adduct.extxyz")
        final = read(OUT / f"edge{args.edge}_transferred.extxyz")
        band_record = json.loads((OUT / f"edge{args.edge}_coordinated_band.json").read_text())
        tag = f"edge{args.edge}_coordinated_connect"
    else:
        initial = read(OUT / f"edge{args.edge}_initial.extxyz")
        final = read(OUT / f"edge{args.edge}_final.extxyz")
        band_record = json.loads((OUT / f"edge{args.edge}_band.json").read_text())
        tag = f"edge{args.edge}_connect"
    reacting = band_record["reacting_atoms"]
    x = initial.get_positions()
    near = sorted({j for i in reacting for j in range(len(initial))
                   if np.linalg.norm(x[j] - x[i]) < 2.0})
    out = connected_path(initial, final, calculator(), explore=args.explore,
                         explore_atoms=near, explore_design=args.design,
                         explore_settings=ARTnSettings(stiffening="stop", stalling="stop"),
                         lower_routes=True, permutation_invariant=True,
                         max_cycles=args.max_cycles, workdir=OUT, tag=tag,
                         resume=args.resume)
    chain = out.get("chain") or {}
    record = dict(edge=args.edge, model=MODEL, ends=args.ends, band_barrier_eV=band_record["barrier_eV"],
                  chain_barrier_eV=chain.get("barrier_eV"),
                  steps=chain.get("steps"), pushed_atoms=near,
                  minima=len(out["database"]["minima"]),
                  saddles=len(out["database"]["saddles"]),
                  exploration=[{k: r[k] for k in ("minimum", "chosen_by", "energy_eV",
                                                  "saddle", "reason", "force_calls")}
                               for r in out.get("exploration", [])],
                  force_calls=out["force_calls"], seconds=time.time() - t)
    print(json.dumps(record, indent=1, default=str))
    (OUT / f"{tag}.json").write_text(json.dumps(record, indent=1, default=str))


def _progress_log(path: Path) -> None:
    """srxnkit's progress lines to ``path``, flushed line by line."""
    logging.getLogger().addHandler(logging.NullHandler())   # nothing on the console
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s",
                                           "%H:%M:%S"))
    package = logging.getLogger("srxnkit")
    package.setLevel(logging.DEBUG)
    package.addHandler(handler)
    package.propagate = False


def main():
    global OUT, MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "network", "band", "coordinate",
                                          "saddle", "migrate", "shift", "scan",
                                          "connect"])
    parser.add_argument("edge", nargs="?", type=int)
    parser.add_argument("--explore", type=int, default=4)
    parser.add_argument("--design", choices=["random", "adaptive"], default="adaptive")
    parser.add_argument("--max-cycles", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start", choices=["band-top", "no-vdw-top"], default="band-top",
                        help="saddle: where eigenvector following starts")
    parser.add_argument("--follow", choices=["lowest", "transfer"], default="lowest",
                        help="saddle: the Hessian mode eigenvector following climbs")
    parser.add_argument("--imido", type=int, default=15,
                        help="shift: the imido nitrogen the methyl may move to")
    parser.add_argument("--cv", default="C-O,C-N", choices=["C-O,C-N", "C-O,Mo-C"],
                        help="scan: the two distances held")
    parser.add_argument("--grid", type=int, default=9, help="scan: points per distance")
    parser.add_argument("--reuse", action="store_true",
                        help="coordinate: keep the adduct and transferred complexes "
                             "already relaxed in the output folder")
    parser.add_argument("--model", choices=["omni", "nano", "nano-d3"],
                        default="omni")
    parser.add_argument("--ends", choices=["complexes", "coordinated"], default="complexes")
    args = parser.parse_args()
    MODEL = args.model
    OUT = OMNI if MODEL == "omni" else RUNS / f"mo_cpme_{MODEL}"
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = ("_coordinated" if args.stage == "connect" and args.ends == "coordinated"
              else f"_{args.start}" if args.stage == "saddle"
              else f"_{args.cv.replace(',', '_')}" if args.stage == "scan" else "")
    _progress_log(OUT / f"{args.stage}{'' if args.edge is None else args.edge}{suffix}.log")
    {"build": build, "network": network, "band": band, "coordinate": coordinate,
     "saddle": saddle, "migrate": migrate, "shift": shift, "scan": scan,
     "connect": connect}[args.stage](args)


if __name__ == "__main__":
    main()
