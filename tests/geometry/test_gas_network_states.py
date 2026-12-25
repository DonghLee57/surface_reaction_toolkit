"""A gas-phase network of two copies of one molecule is the network of the
molecule alone, with its states doubled."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms

from srxnkit.networks import gas_phase_network
from srxnkit.reactions import Association
from srxnkit.validation.verdicts import Severity

D = 2.2 / np.sqrt(3)


TICL4 = Atoms("TiCl4", positions=[[0, 0, 0], [D, D, D], [-D, -D, D], [-D, D, -D], [D, -D, -D]])


def test_self_bimolecular_gas_network_duplicates_single_reactant():
    net = gas_phase_network(TICL4, families=[Association()], max_depth=1,
                            self_bimolecular=True)
    assert len(net.states[net.root].components()) == 2
    assert net.verdicts[0].severity == Severity.PASS
