"""What the minima a saddle leads to are to the ends that were given: H2 on Cu(111)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")
from ase.build import add_adsorbate, fcc111

from srxnkit.atoms.end_relations import end_relations, held_operations

HELD, ACTIVE = range(18), range(18, 29)         # two layers of 3x3, one more, and H2


def _on_slab(*places, periodic_z=False):
    """Cu(111) with H at ``(site, (i, j), height)``."""
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    slab.pbc = (True, True, periodic_z)
    for site, offset, height in places:
        add_adsorbate(slab, "H", height, site, offset=offset)
    return slab


def _gas(length=0.75):
    slab = _on_slab(("ontop", (1, 1), 4.0), ("ontop", (1, 1), 4.0))
    slab.positions[-1, 0] += length
    return slab


APART_H = (("fcc", (0, 0), 0.9), ("fcc", (1, 1), 0.9))


def _related(final, side, reached=None, initial=None, other=None):
    return end_relations(
        dict(initial=_gas() if initial is None else initial, final=final),
        dict(plus=_gas() if other is None else other, minus=side),
        dict(plus="initial" if other is None else None, minus=reached), ACTIVE, tolerance_A=0.2)


@every("periodic_z", [False, True])
def test_an_end_moved_by_the_symmetry_of_the_held_atoms_is_known(periodic_z):
    final = _on_slab(*APART_H, periodic_z=periodic_z)
    operations = held_operations(final, HELD)
    assert len(operations) >= 9 * 6
    moved = next(op for op in operations if np.linalg.det(op.rotation) < 0
                 and op.rotation[2, 2] > 0.5 and np.linalg.norm(op.translation[:2]) > 1.0)
    side = final.copy()
    side.positions = moved.apply(final.positions)[[*range(27), 28, 27]]
    initial = _gas()
    initial.pbc = final.pbc
    found = _related(final, side, initial=initial)
    assert found["step"] == "yes"
    assert found["sides"]["minus"] == dict(relation="symmetric", to="final")
    assert found["sides"]["plus"] == dict(relation="same", to="initial")
    # the same state on both sides is no step, however it was moved
    both = _related(final, side, initial=initial, other=final)
    assert both["step"] == "no"
    assert {s["to"] for s in both["sides"].values()} == {"final"}


@every("places, relation", [
    ((("fcc", (0, 0), 0.9), ("hcp", (1, 1), 0.9)), "same_sites"),
    ((("fcc", (0, 0), 0.9), ("ontop", (1, 1), 1.5)), "same_bonds"),
    ((("fcc", (0, 0), 0.9), ("hcp", (0, 0), 0.9)), "same_bonds"),     # they share two Cu
])
def test_sites_of_another_kind_are_told_from_like_ones(places, relation):
    found = _related(_on_slab(*APART_H), _on_slab(*places))
    assert found["step"] == "yes"
    assert found["sides"]["minus"] == dict(relation=relation, to="final")


def _methyl_and_h(turn_deg, c=("bridge", (1, 1), 1.55), h=(("fcc", (0, 0), 0.9),)):
    """CH3 over Cu, turned about its axis, and H beside it; an H of it may touch a Cu."""
    slab = _on_slab(*h)
    add_adsorbate(slab, "C", c[2], c[0], offset=c[1])
    for k in range(3):
        angle = np.radians(turn_deg + 120 * k)
        slab.append("H")
        slab.positions[-1] = slab.positions[28] + [np.cos(angle), np.sin(angle), 0.15]
    return slab


@every("end, side, relation", [
    (_methyl_and_h(0), _methyl_and_h(40), "turned"),
    (_methyl_and_h(0), _methyl_and_h(40, h=(("fcc", (1, 0), 0.9),)), None),     # H has moved on
    (_on_slab(("ontop", (1, 1), 1.6), ("ontop", (1, 1), 2.35)),                 # H2 has no end
     _on_slab(("bridge", (1, 1), 1.5), ("bridge", (1, 1), 2.25)), "same_bonds"),
])
def test_a_methyl_that_turned_is_told_from_a_fragment_that_moved(end, side, relation):
    start = end.copy()
    start.positions[27:] += [0.0, 0.0, 2.5]                              # off the slab, all of it
    found = end_relations(dict(initial=start, final=end), dict(plus=start, minus=side),
                          dict(plus="initial", minus=None), range(18, len(end)), tolerance_A=0.2)
    got = found["sides"]["minus"]["relation"]
    assert got == relation if relation else got != "turned"


def test_a_molecule_that_left_is_no_bound_intermediate():
    """H2 above the slab against H2 that stands on two Cu, and the other way round."""
    bound = _on_slab(("bridge", (1, 1), 1.5), ("bridge", (1, 1), 2.25))
    between = _on_slab(("ontop", (1, 1), 2.1), ("ontop", (1, 1), 2.85))     # held by one length only
    for end, side, relation in ((bound, _gas(), "detached"), (_gas(), bound, "same_bonds"),
                                (bound, between, "same_bonds")):
        found = _related(_on_slab(*APART_H), _on_slab(*APART_H), initial=end, other=side)
        assert found["step"] == "yes"
        assert found["sides"]["plus"] == dict(relation=relation, to="initial")


def test_other_reactions_and_none_at_all():
    final, hopped = _on_slab(*APART_H), _on_slab(("fcc", (0, 0), 0.9), ("hcp", (1, 1), 0.9))
    assert _related(final, _gas(0.76))["step"] == "no"
    assert _related(final, _gas(0.98))["step"] == "undecided"         # is H2 bonded there?
    assert _related(final, hopped, other=final)["step"] == "no"
    # a hop has no bonds of its own: it is known by where it leads
    assert _related(hopped, hopped, "final", initial=final, other=final)["step"] == "yes"
    third = _on_slab(("fcc", (0, 0), 0.9), ("hcp", (2, 1), 0.9))
    assert _related(hopped, third, initial=final, other=final)["step"] == "no_change"
    # both ends reached: the saddle joins them, whatever a bond is
    joined = _related(_gas(0.98), _gas(0.98), "final")
    assert joined["step"] == "yes"


def test_one_exchange_of_like_atoms_has_to_serve_both_sides():
    """One H goes from O to N.  Any of its two may, but three that trade places are another
    reaction, though each side alone has the bonds of an end."""
    from ase import Atoms

    def held_by(o, n):
        x = np.zeros((5, 3))
        x[1] = [6.0, 0.0, 0.0]
        for center, some in ((0, o), (1, n)):
            for k, h in enumerate(some):
                x[h] = x[center] + [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]][k]
        return Atoms("ONHHH", x)

    ends = dict(initial=held_by([2, 3], [4]), final=held_by([2], [3, 4]))
    for after, step in ((([3], [2, 4]), "yes"), (([4], [2, 3]), "no")):
        found = end_relations(ends, dict(plus=held_by(*after), minus=ends["initial"]),
                              dict(plus=None, minus="initial"), range(5), tolerance_A=0.2)
        assert found["step"] == step
        assert found["sides"]["plus"] == dict(relation="same_sites", to="final")


def test_the_saddle_of_a_hop_is_that_of_a_like_hop_and_of_no_other():
    """Au on Cu(110), EMT: all hollows are alike, and a hop along the row of close-packed
    atoms is another step than one across it."""
    from ase.build import fcc110
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.atoms import minimum_energy_path, relax_to_minimum
    from srxnkit.atoms.objective import AtomsObjective
    from srxnkit.atoms.verify import MATCH_TOLERANCE_A, descend_and_match

    def hollow(across, along):
        slab = fcc110("Cu", (3, 3, 2), vacuum=7.0)
        slab.pbc = (True, True, False)
        add_adsorbate(slab, "Au", 1.6, "hollow", offset=(across, along))
        slab.set_constraint(FixAtoms(range(9)))
        return relax_to_minimum(slab, EMT(), verify=False)["atoms"]

    start, active = hollow(0, 0), range(9, 19)
    hops = dict(along=hollow(0, 1), back=hollow(0, 2), across=hollow(1, 0))
    found = {name: minimum_energy_path(start, hops[name], EMT(), verify=False)
             for name in ("along", "across")}
    assert all(path["saddle"]["step_of_ends"] == "yes" for path in found.values())
    assert (found["across"]["initial_barrier_eV"]
            > 1.5 * found["along"]["initial_barrier_eV"])

    def against(name, end, by_bonds=False):
        sides = {side: start.copy() for side in ("plus", "minus")}
        for side, atoms in sides.items():
            atoms.positions = found[name]["descent"][side]["positions_A"]
        reached = {side: "initial" if found[name]["descent"][side]["reached"] == "initial"
                   else "final" if by_bonds else None for side in sides}
        return end_relations(dict(initial=start, final=hops[end]), sides, reached, active,
                             tolerance_A=MATCH_TOLERANCE_A, by_bonds=by_bonds)

    like = against("along", "back")
    assert like["step"] == "yes"
    assert sorted(s["relation"] for s in like["sides"].values()) == ["same", "symmetric"]
    for name, end in (("along", "across"), ("across", "along")):
        other = against(name, end)
        assert other["step"] == "no_change"
        assert "symmetric" not in {s["relation"] for s in other["sides"].values()}
        # nor when the bonds say that both ends were reached
        assert against(name, end, by_bonds=True)["step"] == "no_change"

    # and so say the descents themselves: `reached` names no image, the verdict takes it
    path = found["along"]
    objective = AtomsObjective(path["atoms"], EMT(), active)
    saddle = SimpleNamespace(x=objective.x_of(path["atoms"]),
                             mode=np.ravel(path["saddle"]["mode"]),
                             **{k: path["saddle"][k] for k in ("curvature_eV_A2", "energy_eV")})
    for identity in ("positions", "bond_graph"):
        for end, passes in (("along", True), ("back", True), ("across", False)):
            got = descend_and_match(objective, saddle, rigid="none", identity=identity,
                                    endpoints=dict(initial=start, final=hops[end]))
            assert got["verdict"].ok == passes, (identity, end)
            assert ("final" in got["matches"].values()) == (end == "along")
            assert ("image" in got["verdict"].detail) == (end == "back")
