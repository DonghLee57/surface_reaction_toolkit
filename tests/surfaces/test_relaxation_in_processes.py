"""Candidates relaxed in two processes are those of one, whatever kind they are."""

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
from ase import Atoms
from ase.build import fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from pair_morse import PairMorse

from srxnkit.numerics import parallel
from srxnkit.surfaces import (
    adsorption_candidates,
    bidentate_candidates,
    coverage_candidates,
    relax_candidates,
)

pytestmark = pytest.mark.xdist_group("relaxed in processes")
O2 = Atoms("O2", [[0, 0, 0], [1.25, 0, 0]])


def _pull():
    return PairMorse({("O", "O"): (5.0, 2.0, 1.25), ("Cu", "O"): (0.6, 1.5, 2.0)},
                     valence={}, k_valence=0.0)


@pytest.mark.parametrize("search, calculator, chosen, there, minima", [
    (lambda slab: adsorption_candidates(slab, Atoms("O")), EMT, range(3), [], 1),
    (lambda slab: bidentate_candidates(slab, O2, donors=(0, 1)), _pull, range(2), [], 1),
    (lambda slab: coverage_candidates(slab, [("O", 2)]), EMT, range(4), [0], 2),
], ids=["adsorption", "bidentate", "coverage"])
def test_two_processes_give_what_one_gives(search, calculator, chosen, there, minima,
                                                tmp_path, monkeypatch):
    slab = fcc100("Cu", (2, 2, 2), a=3.6, vacuum=7.0)
    slab.set_constraint(FixAtoms(range(len(slab))))
    found, started, real = search(slab), [], parallel._pool
    monkeypatch.setattr(parallel, "_pool", lambda *given: started.append(1) or real(*given))
    one = relax_candidates(found, calculator(), tmp_path / "one", indices=chosen)
    # what is there is not done again, and a single one starts no process
    relax_candidates(found, calculator(), tmp_path / "two", indices=there, n_workers=2)
    assert not started and len(list((tmp_path / "two").iterdir())) == len(there)
    given = calculator()
    two = relax_candidates(found, given, tmp_path / "two", indices=chosen, n_workers=2)
    assert len(started) == 1 and len(one) == len(two) == len(chosen)
    for a, b in zip(one, two):
        assert (a.index, a.end_state, a.same_as, a.is_minimum) == (
            b.index, b.end_state, b.same_as, True)
        assert abs(a.energy_eV - b.energy_eV) < 1e-7           # a file holds 8 digits
        assert np.abs(a.structure.positions - b.structure.positions).max() < 1e-7
    assert sum(r.same_as is None for r in two) == minima
    assert all(r.structure.calc is given for r in two[len(there):])
    names = [sorted(p.name for p in (tmp_path / d).iterdir()) for d in ("one", "two")]
    assert names[0] == names[1] and len(names[0]) == len(one)
