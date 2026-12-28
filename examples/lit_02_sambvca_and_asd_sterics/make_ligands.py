"""The gold complexes and silanes of this example, made anew: ``ligands.extxyz``.

    python examples/lit_02_sambvca_and_asd_sterics/make_ligands.py OUT.extxyz

Needs rdkit and SevenNet, which the example itself does not.  Conformers come from distance
geometry; the lowest ones by a fast potential are relaxed by an accurate one with its
molecular training set, and the lowest of those is kept, the next one too when it is
another conformer.  No buried volume is looked at here.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
from ase import Atoms
from ase.io import write
from ase.optimize import FIRE
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from srxnkit.atoms import load_umlip

MESITYL, DIPP = "c2c(C)cc(C)cc2C", "c2c(C(C)C)cccc2C(C)C"
#: the ligand on Au-Cl, as SMILES; the silanes as they are
SPECIES = {
    "PH3": "[PH3+][Au-]Cl", "PMe3": "C[P+](C)(C)[Au-]Cl", "PEt3": "CC[P+](CC)(CC)[Au-]Cl",
    "PPh3": "c1ccccc1[P+](c1ccccc1)(c1ccccc1)[Au-]Cl",
    "PtBu3": "CC(C)(C)[P+](C(C)(C)C)(C(C)(C)C)[Au-]Cl",
    "IMes": f"Cl[Au]=C1N({MESITYL})C=CN1{MESITYL}",
    "IPr": f"Cl[Au]=C1N({DIPP})C=CN1{DIPP}",
    "DMATMS": "CN(C)[Si](C)(C)C", "HMDS": "C[Si](C)(C)N[Si](C)(C)C",
    "DIPAS": "CC(C)N([SiH3])C(C)C"}
CONFORMERS, KEPT = 8, 2
SAME_EV = 2e-3


def conformers(smiles: str) -> list:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = AllChem.EmbedMultipleConfs(mol, CONFORMERS, randomSeed=7)
    if not ids:
        ids = AllChem.EmbedMultipleConfs(mol, CONFORMERS, randomSeed=7, useRandomCoords=True)
    AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=500)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    return [Atoms(symbols, mol.GetConformer(i).GetPositions()) for i in ids]


def relaxed(atoms: Atoms, calculator, fmax: float, steps: int) -> Atoms:
    atoms = atoms.copy()
    atoms.calc = calculator
    FIRE(atoms, logfile=None).run(fmax=fmax, steps=steps)
    return atoms


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    logging.disable(logging.WARNING)
    fast = load_umlip("sevennet:7net-nano").calculator
    fine = load_umlip("sevennet:7net-omni", modal="omol25_low").calculator
    names = sys.argv[2:] or list(SPECIES)
    for name in names:
        rough = sorted((relaxed(a, fast, 0.15, 120) for a in conformers(SPECIES[name])),
                       key=lambda a: a.get_potential_energy())
        distinct = []
        for a in rough:
            if all(abs(a.get_potential_energy() - b.get_potential_energy()) > SAME_EV
                   for b in distinct):
                distinct.append(a)
        done = sorted((relaxed(a, fine, 0.05, 150) for a in distinct[:KEPT]),
                      key=lambda a: a.get_potential_energy())
        lowest = done[0].get_potential_energy()
        out: list = []
        for a in done:
            above = float(a.get_potential_energy() - lowest)
            if out and above - out[-1].info["above_lowest_eV"] < SAME_EV:
                continue
            force = float(np.linalg.norm(a.get_forces(), axis=1).max())
            b = Atoms(a.symbols, a.positions - a.positions.mean(axis=0))
            b.info.update(species=name, conformer=len(out), above_lowest_eV=round(above, 4),
                          fmax_eV_A=round(force, 4), potential="7net-omni, omol25_low")
            out.append(b)
        write(sys.argv[1], out, format="extxyz", append=True)
        print(name, len(rough), [b.info["above_lowest_eV"] for b in out],
              [b.info["fmax_eV_A"] for b in out], flush=True)


if __name__ == "__main__":
    main()
