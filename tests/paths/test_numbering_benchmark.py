"""Ligands of five real complexes that would cross their metal, renumbered at
random (``examples/studies/ligand_images``).

What is known beforehand: which bonds the step changes, that nothing may pass
through a metal or another ligand, and, for a molecule that only turned, how
far its atoms have to go -- the angle times their distance from the metal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from srxnkit.paths import image_report, ligand_images, match_ligands

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "studies" / "ligand_images"
#: the turn of each case that is only one, degrees
TURN_DEG = {"mo_ntbu2_nme2_2": 180, "zr_cp_nme2_3": 160,
            "co_amidinate_2": 180, "al_acac_3": 140}
#: bonds broken and formed by the case that changes any
CHANGED = {"ti_nme2_4 on a silanol, amine released": 4}


@pytest.fixture(scope="module")
def cases():
    sys.path.insert(0, str(EXAMPLE))
    try:
        from cases import cases as build
        return build()
    finally:
        sys.path.remove(str(EXAMPLE))


#: quick enough for every run; the first case is the easiest, four equal amides
QUICK = (3,)


@pytest.mark.parametrize("k", [
    pytest.param(k, marks=() if k in QUICK else pytest.mark.slow) for k in range(1, 8)])
def test_ligands_go_around_and_no_farther_than_they_must(cases, k):
    case = cases[k]
    symbols = case.initial.get_chemical_symbols()
    x, y = case.initial.positions, case.final.positions
    order, _ = match_ligands(x, y, symbols, case.bonds, case.bonds_final, held=case.held,
                             keep=case.keep, exchange_ligands=case.renumber)
    assert sorted(order) == list(range(len(symbols)))
    assert [symbols[i] for i in order] == symbols
    back = np.argsort(order)
    after = frozenset((min(p, q), max(p, q)) for p, q in (
        (int(back[i]), int(back[j])) for i, j in case.bonds_final))
    assert len(case.bonds ^ after) == CHANGED.get(case.name, 0)

    images = ligand_images(x, y[order], symbols, case.bonds, after, n_images=9,
                           held=case.held)
    report = image_report(images, symbols, case.bonds, after, held=case.held)
    assert report.sound(), report
    t = np.linspace(0, 1, 11)[:, None, None]
    line = image_report((1 - t) * x + t * y, symbols, case.bonds, case.bonds_final,
                        held=case.held)
    assert not line.sound()                     # as it came, straight: not sound

    name, _, what = case.name.partition(", ")
    if what == "turned":
        # nothing in the way: the turn about the metal, whichever its axis
        reach = np.sqrt((np.linalg.norm(x - x[0], axis=1) ** 2).mean())
        assert report.length <= np.deg2rad(TURN_DEG[name]) * reach * 1.001
