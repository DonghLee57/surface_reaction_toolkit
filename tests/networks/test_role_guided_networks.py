"""A network told what each atom is for: what blocks the surface is not taken
apart, and every step meant to happen is still found."""

from __future__ import annotations

import numpy as np
import pytest
from hydroxyl_ring import ether, ring_operations, ring_surface, ticl4, tma

from srxnkit.geometry import network_structures
from srxnkit.graphs.roles import (
    REACTIVE_ROLES,
    AtomRole,
    StructureRoles,
    attach_roles,
    read_roles,
)
from srxnkit.networks import (
    EnumerationSettings,
    coreactant_network,
    enumerate_network,
    half_reaction_network,
    realize_network,
)
from srxnkit.reactions import BondChange, HydrogenTransfer, NetworkState
from srxnkit.validation.verdicts import Severity

INHIBITOR = AtomRole.INHIBITOR


def _blocked_surface():
    """Four Si in a ring: two carry O-H, two the methylsilyl ether O-SiH2CH3
    that keeps a precursor off.  ``(state, roles, inhibitor atoms)``."""
    symbols = {**dict.fromkeys(range(4), "Si"), **dict.fromkeys(range(4, 8), "O"),
               8: "H", 9: "H"}
    bonds = [(i, (i + 1) % 4) for i in range(4)] + [(i, i + 4) for i in range(4)]
    bonds += [(4, 8), (5, 9)]
    inhibitor, groups = [], {"hydroxyl1": [4, 8], "hydroxyl2": [5, 9]}
    for oxygen in (6, 7):
        si = len(symbols)
        symbols.update({si: "Si", si + 1: "C", **dict.fromkeys(range(si + 2, si + 7), "H")})
        bonds += [(oxygen, si), (si, si + 1), (si, si + 2), (si, si + 3),
                  *((si + 1, k) for k in (si + 4, si + 5, si + 6))]
        groups[f"silyl{oxygen}"] = [oxygen, *range(si, si + 7)]
        inhibitor += groups[f"silyl{oxygen}"]
    roles = StructureRoles.from_atoms(
        {"substrate": range(4), "reactive_group": [4, 5, 8, 9], "inhibitor": inhibitor},
        groups=groups)
    return NetworkState.from_graph(symbols, bonds), roles, frozenset(inhibitor)


def _steps(network, atoms) -> tuple:
    """``(steps that change a bond of one of atoms, targets of the others)``."""
    touching, others = 0, set()
    root = network.states[network.root]
    for _, _, before, after in network.moves(network.root):
        if any(atoms & set(b) for b in root.bonds ^ before.bonds):
            touching += 1
        else:
            others.add(network.key(after))
    return touching, others


@pytest.mark.parametrize("precursor", [pytest.param(ticl4, marks=pytest.mark.slow),
                                       pytest.param(tma, marks=pytest.mark.slow), ether])
def test_an_inhibitor_is_not_taken_apart_and_nothing_else_is_lost(precursor):
    state, roles, inhibitor = _blocked_surface()
    protected = inhibitor | set(range(4))
    given = dict(framework=set(range(8)) | inhibitor, max_depth=1)
    steps = [BondChange(molecules=(precursor(),), reach=5)]
    free = enumerate_network(state, steps, **given)
    guided = enumerate_network(state, steps, roles=roles, **given)
    # as if it were any other adsorbate
    loose = enumerate_network(state, steps, framework=range(8), max_depth=0)
    assert sum(any(inhibitor & set(b) for b in state.bonds ^ moved.bonds)
               for _, moved in steps[0].moves(state, loose.context)) > 50
    assert _steps(guided, inhibitor)[0] == 0
    # all that touches neither inhibitor nor substrate, and only that
    _, intended = _steps(free, protected)
    assert set(guided.states) - {guided.root} == intended - {free.root}
    assert 0 < len(guided.states) < len(free.states) / 4
    assert guided.verdicts[0].ok


def test_the_inhibitor_stays_whole_to_any_depth_and_in_every_replay():
    state, roles, inhibitor = _blocked_surface()
    network = enumerate_network(state, [BondChange(molecules=(ticl4(),), reach=5)],
                                framework=range(4), roles=roles, max_depth=2)
    own = {b for b in state.bonds if inhibitor & set(b)}
    assert max(network.depth.values()) == 2 and inhibitor < network.framework
    for reached in network.states.values():
        assert {b for b in reached.bonds if inhibitor & set(b)} == own
        assert reached.roles is roles
    last = list(network.states)[-1]
    assert network.replay(network.path(last))[-1][-1].roles is roles


def test_a_role_can_be_opened():
    state, roles, inhibitor = _blocked_surface()
    move = [HydrogenTransfer(donors=("Si",), acceptors=("O",), reach=6)]
    given = dict(framework=range(4), roles=roles, max_depth=1)
    assert len(enumerate_network(state, move, **given).states) == 1
    options = EnumerationSettings(max_depth=1, reactive_roles=(*REACTIVE_ROLES, INHIBITOR))
    state, roles, _ = _blocked_surface()
    bare = state.edit(remove=[8])                         # an oxygen that takes an H
    roles = roles.renumbered({i: i for i in roles.by_atom if i != 8})
    opened = enumerate_network(bare, move, framework=range(8), roles=roles, options=options)
    assert len(opened.states) > 1 and not opened.framework & inhibitor - set(range(8))


def test_a_family_given_the_roles_by_itself():
    state, roles, inhibitor = _blocked_surface()
    given = dict(framework=set(range(8)) | inhibitor, max_depth=1)
    network = enumerate_network(state, [BondChange(reach=5, roles=roles)], **given)
    assert _steps(network, inhibitor | set(range(4)))[0] == 0
    unsaid = enumerate_network(state, [BondChange(reach=5)], **given)
    assert _steps(unsaid, inhibitor | set(range(4)))[0] > 0


def test_symmetry_that_exchanges_two_roles_is_refused():
    roles = StructureRoles.from_atoms({
        "substrate": range(4), "reactive_group": [4, 5, 6, 8, 9, 10], "spectator": [7, 11]})
    with pytest.raises(ValueError, match="another role"):
        enumerate_network(ring_surface(), [], framework=range(12), roles=roles,
                          permutations=ring_operations())
    kept = [p for p in ring_operations() if roles.kept_by(p)]
    assert len(kept) == 2                                 # and the mirror through 7
    enumerate_network(ring_surface(), [], framework=range(8), roles=roles, permutations=kept)


def test_roles_of_atoms_that_are_not_there_are_refused():
    with pytest.raises(ValueError, match="which the state has not"):
        NetworkState.from_graph({0: "H"}, [], roles=StructureRoles.from_atoms({"ligand": [1]}))


# --- from structures


def _blocked_slab():
    """Pt(111) with three O-H, and the methoxy of an inhibitor on the fourth
    atom: ``(slab, roles)``."""
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import fcc111
    from ase.constraints import FixAtoms
    slab = fcc111("Pt", (2, 2, 2), a=4.8, vacuum=9.0)
    top = slab.positions[4:].copy()
    for k in range(3):
        slab += Atoms("OH", top[k] + [[0, 0, 2.0], [0.75, 0, 2.6]])
    slab += Atoms("OCH3", top[3] + [[0, 0, 2.0], [0, 0, 3.43], [1.03, 0, 3.8],
                                    [-0.51, 0.89, 3.8], [-0.51, -0.89, 3.8]])
    slab.set_constraint(FixAtoms(range(4)))
    roles = StructureRoles.from_atoms(
        {"substrate": range(8), "reactive_group": range(8, 14), "inhibitor": range(14, 19)},
        groups={"methoxy": range(14, 19)}, frozen=range(4))
    return slab, roles


def _chloride():
    from ase import Atoms
    return Atoms("TiCl4", np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1],
                                    [-1, -1, 1]]) * 1.253)


def test_a_half_reaction_beside_an_inhibitor():
    """Roles kept with the slab are found; the structures carry their own, the
    chloride's too, and nothing is put through the inhibitor."""
    slab, roles = _blocked_slab()
    settings = dict(max_depth=2, reach_A=4.0)
    plain = half_reaction_network(slab, _chloride(), max_depth=1, reach_A=4.0)
    attach_roles(slab, roles)
    network = half_reaction_network(slab, _chloride(), **settings)
    first = [k for k in network.states if network.depth[k] <= 1]
    assert 1 < len(first) < len(plain.states)
    own = {b for b in network.states[network.root].bonds if {*range(14, 19)} & set(b)}
    assert all(own <= s.bonds for s in network.states.values())
    built = network_structures(network, slab, {"Cl4Ti": _chloride()})
    adducts = [k for k in first[1:] if len(built[k]["atoms"]) == len(slab) + 5]
    assert adducts
    for key in adducts:
        atoms = built[key]["atoms"]
        there = read_roles(atoms)
        assert there.of("precursor") == {19} and len(there.groups_of("ligand")) == 4
        assert np.array_equal(atoms.positions[14:19], slab.positions[14:19])
        away = atoms.get_distances(19, range(14, 19), mic=True)
        assert away.min() > 2.2


def test_an_inhibitor_opened_is_no_longer_framework():
    slab, roles = _blocked_slab()
    opened = half_reaction_network(slab, _chloride(), roles=roles, max_depth=1,
                                   reactive_roles=(*REACTIVE_ROLES, INHIBITOR))
    assert not opened.framework & {*range(14, 19)}
    with pytest.raises(ValueError, match="no O-H groups"):
        half_reaction_network(slab, _chloride(), max_depth=1, roles=StructureRoles.from_atoms(
            {"substrate": range(8), "spectator": range(8, 19)}))


def test_the_coreactant_takes_the_ligands_that_are_called_so():
    """Methoxy and O-H are both small pieces on Pt; only the one called a ligand
    is taken off, and the metal that holds it has to be allowed to react."""
    pytest.importorskip("ase")
    from ase.build import molecule
    slab, _ = _blocked_slab()
    roles = StructureRoles.from_atoms(
        {"substrate": [i for i in range(8) if i != 7], "precursor": [7],
         "ligand": range(14, 19), "spectator": range(8, 14)})
    network = coreactant_network(slab, molecule("H2O"), center="Pt", max_depth=2, roles=roles)
    gone = set(range(19)) - network.framework
    assert gone == {*range(14, 19)}
    assert any("CH4O" in s.gas_dict for s in network.states.values())
    held = StructureRoles.from_atoms({"substrate": range(8), "ligand": range(14, 19),
                                      "spectator": range(8, 14)})
    with pytest.raises(ValueError, match="no ligands"):
        coreactant_network(slab, molecule("H2O"), center="Pt", roles=held)


def test_relaxing_a_network_says_whether_the_inhibitor_held():
    """A calculator that pulls the methoxy apart, and one that does nothing."""
    ase = pytest.importorskip("ase")
    from ase.calculators.calculator import Calculator, all_changes

    class Still(Calculator):
        implemented_properties = ("energy", "forces")

        def calculate(self, atoms=None, properties=(), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = dict(energy=0.0, forces=np.zeros((len(atoms), 3)))

    class Torn(Still):
        """The O-C of the inhibitor wants to be 3 A long."""

        def calculate(self, atoms=None, properties=(), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if len(atoms) < 19:
                return
            z = atoms.positions[15:19, 2] - self.rest
            self.results["energy"] = float(5 * z @ z)
            self.results["forces"][15:19, 2] = -10 * z

    slab, roles = _blocked_slab()
    network = half_reaction_network(slab, _chloride(), roles=roles, max_depth=1)
    gas = {"Cl4Ti": _chloride(), "ClH": ase.Atoms("HCl", [[0, 0, 0], [0, 0, 1.29]])}
    torn = Torn()
    torn.rest = slab.positions[15:19, 2] + 1.6
    for calculator, severity in ((Still(), Severity.PASS), (torn, Severity.WARN)):
        got = realize_network(network, slab, gas, calculator)
        (said,) = [v for v in got["guards"].verdicts if v.id == "network.role_integrity"]
        assert said.severity is severity
    assert "O14-C15" in said.detail
