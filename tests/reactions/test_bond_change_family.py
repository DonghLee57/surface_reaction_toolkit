"""The template-free family on a surface: a molecule reacting on arrival, the
framework kept unless opened, contacts, and reach."""

from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace

from hydroxyl_ring import FRAMEWORK as RING_FRAMEWORK
from hydroxyl_ring import ring_operations, ring_surface, ticl4, tma

from srxnkit.networks import enumerate_network
from srxnkit.networks.keys import canonical_key
from srxnkit.reactions import BondChange
from srxnkit.reactions import bond_changes as module

SILANOL = {0: "Si", 1: "O", 2: "H", 3: "Si", 4: "O", 5: "H", 6: "O"}
BONDS = {(0, 1), (1, 2), (3, 4), (4, 5), (0, 6), (3, 6)}     # HO-Si-O-Si-OH
FRAMEWORK = frozenset({0, 1, 3, 4, 6})
CHLOROSILANE = SimpleNamespace(
    symbols=dict(enumerate(("Si", "Cl", "H", "H", "H"))),
    bonds=((0, 1), (0, 2), (0, 3), (0, 4)), formula="ClH3Si")


@dataclass
class State:
    symbols: dict
    bonds: set
    contacts: frozenset = frozenset()
    gas: tuple = ()

    @property
    def ledger(self):
        return dict(self.gas)

    @property
    def next_id(self):
        return max(self.symbols) + 1

    def edit(self, *, add_atoms, form, break_, untouch, gas):
        return State({**self.symbols, **add_atoms}, (self.bonds - set(break_)) | set(form),
                     self.contacts - set(untouch), tuple((one.formula, n) for one, n in (gas or {}).items()))


def _context(near=lambda i, j: True, reactive=(1, 2, 4, 5)):
    return SimpleNamespace(
        framework=FRAMEWORK, may_react=lambda i: i > 6 or i in reactive,
        may_break=lambda i, j: not {i, j} <= FRAMEWORK,
        distances=lambda state, i, limit: {j: 1 for j in state.symbols if near(i, j)},
        may_touch=lambda state, i, j: False, operations=())


def test_a_ligand_is_exchanged_on_arrival():
    moves = list(BondChange(molecules=(CHLOROSILANE,)).moves(
        State(SILANOL, BONDS), _context()))
    exchange = [new for label, new in moves
                if label == "b2f2: Cl-Si + H-O -> Cl-H + O-Si [ClH3Si(g)]"]
    assert len(exchange) == 2                                   # either silanol
    for new in exchange:
        assert new.gas == (("ClH3Si", -1),)
        assert {b for b in BONDS if FRAMEWORK.issuperset(b)} <= new.bonds
        assert len(new.bonds) == len(BONDS) + len(CHLOROSILANE.bonds)
    dosed = State(SILANOL, BONDS, gas=(("ClH3Si", -1),))
    assert not [m for m in BondChange(molecules=(CHLOROSILANE,)).moves(dosed, _context())
                if "(g)" in m[0]]


def test_a_framework_bond_breaks_only_when_opened():
    everything = _context(reactive=range(7))
    water = SimpleNamespace(symbols={0: "O", 1: "H", 2: "H"},
                            bonds=((0, 1), (0, 2)), formula="H2O")
    kept = BondChange(molecules=(water,)).moves(State(SILANOL, BONDS), everything)
    assert all({b for b in BONDS if FRAMEWORK.issuperset(b)} <= new.bonds
               for _, new in kept)
    opened = BondChange(molecules=(water,), framework_bonds=frozenset({(0, 6)}))
    hydrolysis = [new for label, new in opened.moves(State(SILANOL, BONDS), everything)
                  if (0, 6) not in new.bonds and (0, 7) in new.bonds]
    assert hydrolysis                             # Si-O-Si + H2O -> 2 Si-OH


def test_trading_like_atoms_does_not_undo_a_contact():
    symbols = {**SILANOL, 7: "Cl", 8: "H"}
    held = State(symbols, BONDS | {(7, 8)}, frozenset({(2, 7)}))
    for label, _ in BondChange().moves(held, _context()):
        broken, formed = label.split(": ")[1].split(" -> ")
        assert broken != formed


def test_surface_atoms_of_one_step_are_within_reach():
    apart = _context(near=lambda i, j: (i < 3) == (j < 3))
    for _, new in BondChange(molecules=(CHLOROSILANE,)).moves(
            State(SILANOL, BONDS), apart):
        bonded = {i for b in new.bonds ^ BONDS for i in b if i < 7}
        assert bonded <= {1, 2} or bonded <= {4, 5}


def test_symmetry_leaves_out_edits_but_no_path(monkeypatch):
    """From the bare ring, all eight operations, and from states that keep two or none:
    the same states by as many paths, with far fewer edits looked at."""
    looked = []
    check = module._one_closed_step
    monkeypatch.setattr(module, "_one_closed_step",
                        lambda *a, **k: looked.append(1) or check(*a, **k))
    operations = ring_operations()
    beside = [(8, 9), (9, 10), (10, 11), (11, 8)]
    for molecule, near in ((tma(), []), (ticl4(), beside)):
        family = BondChange(molecules=(molecule,), breaks=1, reach=4)
        net = enumerate_network(ring_surface(), [family], framework=RING_FRAMEWORK,
                                permutations=operations, proximity=near, max_depth=1)
        assert len(net.context.operations) == 8
        some = [net.root, *sorted(set(net.states) - {net.root})[:3]]
        for key in some:
            ways, cost = [], []
            for kept in (net.context.operations, ()):
                looked.clear()
                ways.append(Counter(
                    canonical_key(new, RING_FRAMEWORK, operations) for _, new in
                    family.moves(net.states[key], replace(net.context, operations=kept))))
                cost.append(len(looked))
            assert ways[0] == ways[1]
            assert cost[0] <= cost[1] and (key != net.root or 3 * cost[0] < cost[1])


def test_an_operation_that_changes_who_is_near_is_not_used():
    """One pair of hydroxyls near each other: only the mirror that keeps the pair."""
    net = enumerate_network(ring_surface(), [BondChange(reach=2)], framework=RING_FRAMEWORK,
                            permutations=ring_operations(), proximity=[(8, 9)], max_depth=0)
    assert len(net.context.operations) == 2 and len(net.permutations) == 8
