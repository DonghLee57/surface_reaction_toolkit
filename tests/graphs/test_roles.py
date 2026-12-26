"""What each atom is there for: records that are consistent or refused, kept
with a structure through a file, and guessed for one that came without."""

from __future__ import annotations

import json

import numpy as np
import pytest

from srxnkit.graphs.roles import (
    PROTECTED_ROLES,
    ROLES_KEY,
    AtomRole,
    StructureRoles,
    attach_roles,
    infer_roles,
    molecule_roles,
    read_roles,
    validate_roles,
)
from srxnkit.validation.role_checks import inhibitor_intact, role_integrity
from srxnkit.validation.verdicts import Severity

SUBSTRATE, GROUP, LIGAND, INHIBITOR = (
    AtomRole.SUBSTRATE, AtomRole.REACTIVE_GROUP, AtomRole.LIGAND, AtomRole.INHIBITOR)


def _roles():
    """Si-O-H and Si-S-C, numbered in that order."""
    return StructureRoles.from_atoms(
        {"substrate": [0, 3], GROUP: [1, 2], "inhibitor": (4, 5)},
        groups={"hydroxyl": [2, 1], "thiol": [4, 5]}, frozen=[0])


BONDS = [(0, 1), (1, 2), (0, 3), (3, 4), (4, 5)]


def test_a_record_answers_what_is_asked_of_it():
    roles = _roles()
    assert roles.by_atom[1] is GROUP and roles.of("inhibitor") == {4, 5}
    assert roles.groups_of(INHIBITOR) == {"thiol": (4, 5)}
    assert roles.protected() == {0, 3, 4, 5} == roles.obstacles
    assert roles.protected([GROUP, INHIBITOR]) == {0, 3}
    assert roles.kept_by([3, 1, 2, 0, 4, 5]) and not roles.kept_by([1, 0, 2, 3, 4, 5])
    assert set(PROTECTED_ROLES) == {SUBSTRATE, INHIBITOR, AtomRole.SPECTATOR}
    assert StructureRoles.from_dict(json.loads(json.dumps(roles.to_dict()))) == roles
    with pytest.raises(AttributeError):
        roles.atoms = ()


def test_renumbered_and_joined():
    roles = _roles().renumbered({1: 0, 2: 1, 4: 2})
    assert roles.by_atom == {0: GROUP, 1: GROUP, 2: INHIBITOR}
    assert dict(roles.groups) == {"hydroxyl": (0, 1), "thiol": (2,)} and not roles.frozen
    other = StructureRoles.from_atoms({"inhibitor": [7]}, groups={"thiol": [7]}, frozen=[7])
    both = roles.joined(other)
    assert dict(both.groups)["thiol-2"] == (7,) and both.frozen == {7}


@pytest.mark.parametrize("by_role, groups, says", [
    ({"solvent": [0]}, {}, "no role"),
    ({"substrate": [0], "ligand": [0]}, {}, "atom 0 is given as"),
    ({"ligand": [0, 1]}, {"a": [0, 1], "b": [1]}, "is in groups"),
    ({"ligand": [0], "substrate": [1]}, {"a": [0, 1]}, "mixes the roles"),
    ({"ligand": [0]}, {"a": [0, 1]}, "have no role"),
    ({"ligand": [0]}, {"a": []}, "has no atom"),
    ({"ligand": [-1]}, {}, "whole number"),
    ({"ligand": [0.5]}, {}, "whole number"),
])
def test_what_contradicts_itself_is_refused(by_role, groups, says):
    with pytest.raises(ValueError, match=says):
        StructureRoles.from_atoms(by_role, groups=groups)


def test_a_record_of_another_structure_is_refused():
    roles = _roles()
    with pytest.raises(ValueError, match="there are 5"):
        validate_roles(roles, 5)
    with pytest.raises(ValueError, match=r"atoms \[6\] have no role"):
        validate_roles(roles, 7)
    with pytest.raises(TypeError, match="StructureRoles"):
        validate_roles({0: "ligand"}, 1)
    with pytest.raises(ValueError, match="roles are kept as"):
        StructureRoles.from_dict({})


def test_what_the_bonds_do_not_bear_out_is_said():
    roles = _roles()
    assert validate_roles(roles, 6).severity is Severity.PASS
    assert validate_roles(roles, 6, BONDS).severity is Severity.PASS
    apart = validate_roles(roles, 6, BONDS[:-1])
    assert apart.severity is Severity.FAIL and "thiol" in apart.detail
    reacted = StructureRoles.from_atoms({"inhibitor": [0], "ligand": [1]})
    assert validate_roles(reacted, 2, [(0, 1)]).severity is Severity.WARN


def test_the_bonds_that_should_have_stayed_are_named():
    roles, symbols = _roles(), ["Si", "O", "H", "Si", "S", "C"]
    assert role_integrity(roles, BONDS, [(j, i) for i, j in BONDS]).severity is Severity.PASS
    # the proton of the hydroxyl goes to the sulfur, and the thiol lets go
    after = [(0, 1), (0, 3), (2, 4), (4, 5)]
    lost = role_integrity(roles, BONDS, after, symbols=symbols)
    assert lost.severity is Severity.FAIL and lost.value == 2
    assert lost.detail == "broken: Si3-S4; formed: H2-S4"
    assert inhibitor_intact(roles, BONDS, after).id == "roles.inhibitor_intact"
    # O-H broken is what a reactive group is for
    assert role_integrity(roles, BONDS, [b for b in BONDS if b != (1, 2)]).ok
    assert inhibitor_intact({0: "ligand"}, [], [(0, 1)]).severity is Severity.INFO


def _silanol_with_a_thiolate():
    """Si-O-Si-O in a row through the cell, an O-H on one Si, S-CH3 on the other."""
    from ase import Atoms
    from ase.constraints import FixAtoms
    x = [[1.6 * k, 0.45 * (-1) ** k, 5.0] for k in range(4)]
    x += [[0.0, 0.45, 3.35], [0.92, 0.45, 3.1]]
    s = [3.2, 0.45, 7.15]
    c = [4.9, 0.45, 7.75]
    x += [s, c, [5.6, 0.45, 6.92], [5.1, 1.35, 8.35], [5.1, -0.45, 8.35]]
    atoms = Atoms("SiOSiOOHSCH3", x, cell=[6.4, 9, 15], pbc=True)
    atoms.set_constraint(FixAtoms([1, 3]))
    return atoms


def test_roles_are_guessed_from_bonds_and_periodicity():
    pytest.importorskip("ase")
    from ase.build import molecule
    atoms = _silanol_with_a_thiolate()
    roles = infer_roles(atoms)
    assert roles.of(SUBSTRATE) == {0, 1, 2, 3} and roles.of(GROUP) == {4, 5}
    assert roles.groups_of(LIGAND) == {"ligand1": (6, 7, 8, 9, 10)}
    assert roles.frozen == {1, 3} and not roles.of(INHIBITOR)
    assert validate_roles(roles, len(atoms)).ok
    water = molecule("H2O")
    water.positions += [3, 4.5, 12]
    assert infer_roles(atoms + water).of("coreactant") == {11, 12, 13}
    assert infer_roles(water).of("coreactant") == {0, 1, 2}


def test_a_metal_slab_is_told_from_what_is_on_it():
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.build import add_adsorbate, fcc111
    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    add_adsorbate(slab, "O", 1.2, "fcc")
    slab += Atoms("TiCl4", np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1],
                                     [-1, -1, 1]]) * 1.25 + [2.5, 1.5, 18.0])
    roles = infer_roles(slab)
    assert roles.of(SUBSTRATE) == set(range(27)) and roles.of(GROUP) == {27}
    assert roles.of("precursor") == {28}
    assert roles.groups_of(LIGAND) == {f"ligand{k}": (28 + k,) for k in (1, 2, 3, 4)}


def test_a_hydrogen_alone_takes_its_oxygen_with_it():
    """An OH that three metals share hangs by its H only; two H on one O are one
    group, and what is said to be the solid is."""
    pytest.importorskip("ase")
    from ase import Atoms
    atoms = Atoms("AlOH2", [[0, 0, 0], [0, 0, 1.85], [0.8, 0, 2.4], [-0.8, 0, 2.4]])
    roles = infer_roles(atoms, substrate=[0, 1])
    assert roles.of(SUBSTRATE) == {0} and roles.groups_of(GROUP) == {"group1": (1, 2, 3)}


def test_the_roles_of_a_molecule_from_the_gas():
    silane = molecule_roles({0: "Si", 1: "H", 2: "N", 3: "H"}, [(0, 1), (0, 2), (2, 3)], 0)
    assert silane.of("precursor") == {0} and silane.group_of == {
        1: "ligand1", 2: "ligand2", 3: "ligand2"}


@pytest.mark.parametrize("wanted", ["extxyz", "copy"])
def test_roles_go_with_the_structure(wanted, tmp_path):
    pytest.importorskip("ase")
    from ase.io import read, write
    atoms = _silanol_with_a_thiolate()
    roles = StructureRoles.from_atoms(
        {"substrate": range(4), "reactive_group": [4, 5], "inhibitor": range(6, 11)},
        groups={'the "thiol", S-CH\u2083 100%': range(6, 11)}, frozen=[1, 3])
    assert attach_roles(atoms, roles) is atoms
    if wanted == "extxyz":
        write(tmp_path / "a.extxyz", [atoms, atoms], format="extxyz")
        back = read(tmp_path / "a.extxyz", index=1)
    else:
        back = atoms.copy()
    assert read_roles(back) == roles
    with pytest.raises(ValueError, match="attach them again"):
        read_roles(back[[1, 0, *range(2, 11)]])
    with pytest.raises(ValueError, match="attach them again"):
        read_roles(back[:10])
    assert read_roles(attach_roles(back, None)) is None and ROLES_KEY not in back.info
    back.info[ROLES_KEY] = "ligand"
    with pytest.raises(TypeError, match="no record"):
        read_roles(back)
