"""Two structures that are one, described as differently as can be, and two
that are not, with the reason."""

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc100, fcc111, make_supercell, molecule
from surface_cases import rutile_110

from srxnkit.atoms import match_structures
from srxnkit.numerics import rotation_about
from srxnkit.surfaces import (
    coverage_candidates,
    generate_slabs,
    place_molecule,
    slab_sites,
)
from srxnkit.surfaces.orientations import Orientation
from srxnkit.symmetry import crystal_operations, surface_operations
from srxnkit.validation.verdicts import Severity

METHANOL = molecule("CH3OH")


def _slab():
    return fcc111("Cu", (3, 3, 4), a=3.6, vacuum=8.0)


def _on(slab, site, turn=0.0):
    return place_molecule(slab, METHANOL, site, binding=1, height_A="bonded",
                          orientation=Orientation(50.0, turn, 0.0))


def _site(slab, label):
    return next(s for s in slab_sites(slab)[0] if s.label == label)


def _disguised(atoms, rng, how):
    """The same structure; ``how`` lists what is changed."""
    out = atoms.copy()
    if "renumbered" in how:
        out = out[rng.permutation(len(out))]
    if "wrapped" in how:
        out.positions += rng.integers(-3, 4, (len(out), 2)) @ out.cell[:2]
    if "moved" in how:
        out.positions += rng.uniform(-4, 4, 3)
    if "other vectors" in how:
        out.set_cell(np.array([[2, 1, 0], [-5, -2, 0], [0, 0, 1]]) @ out.cell[:])
    if "turned" in how:
        out.rotate(float(rng.uniform(0, 360)), "z", rotate_cell=True)
    return out


def _laid_on(first, second, match):
    """Check the motion and the numbering that are returned."""
    from srxnkit.numerics import minimum_image
    y = second.positions[list(match.permutation)] @ match.rotation.T + match.translation
    d = minimum_image(y - first.positions, first.cell[:], first.pbc)
    assert np.sqrt((d**2).sum(axis=1).mean()) == pytest.approx(match.rmsd_A, abs=1e-9)
    assert [second.symbols[i] for i in match.permutation] == list(first.symbols)
    assert sorted(match.permutation) == list(range(len(first)))


@pytest.mark.parametrize("how", [
    ("renumbered",), ("wrapped",), ("moved",), ("other vectors",), ("turned",),
    ("renumbered", "wrapped", "moved", "other vectors", "turned")], ids="+".join)
@pytest.mark.parametrize("label", ["top1", "hollow3-L1"])
def test_one_adsorbate_described_twice(label, how):
    slab = _slab()
    first = _on(slab, _site(slab, label), 20.0)
    second = _disguised(first, np.random.default_rng(len(how)), how)
    match = match_structures(first, second)
    assert match.matched and match.rmsd_A < 1e-10 and match.reason == ""
    _laid_on(first, second, match)


def test_equivalent_sites_are_found_by_the_operations_of_the_slab():
    slab = _slab()
    operations = surface_operations(slab)
    first = _on(slab, _site(slab, "hollow3-L2"), 35.0)
    rng = np.random.default_rng(2)
    for k in rng.choice(len(operations), 6, replace=False):
        op = operations[k]
        second = first.copy()
        second.positions = op.apply(first.positions)
        second = _disguised(second, rng, ("renumbered", "wrapped"))
        match = match_structures(first, second, operations=operations)
        assert match.matched and match.rmsd_A < 1e-10
        _laid_on(first, second, match)
        # it is the operation that undoes the first
        back = operations[match.operation_index].rotation @ op.rotation
        assert np.allclose(back, np.eye(3))
        # the search without operations finds a motion of its own
        free = match_structures(first, second)
        assert free.matched and free.operation_index is None
    # the identity alone does not
    alone = match_structures(first, second, operations=operations[:1])
    assert not alone.matched and alone.guards.verdicts[-1].blind_to


def _reasons(match):
    return [v.id for v in match.guards.verdicts if v.severity >= Severity.FAIL]


def test_other_sites_are_other_structures():
    slab = _slab()
    placed = {s.label: place_molecule(slab, Atoms("O"), s, height_A="bonded")
              for s in slab_sites(slab)[0]}
    labels = sorted(placed)
    for i, a in enumerate(labels):
        for b in labels[i:]:
            match = match_structures(placed[a], placed[b])
            assert match.matched == (a == b), (a, b)
            if a != b:
                assert "match.positions" in _reasons(match) and match.max_disp_A > 0.3
                assert "farthest atom" in match.reason
    # fcc and hcp hollow: O holds three Cu in either; only where it is differs
    match = match_structures(placed["hollow3-L1"], placed["hollow3-L2"])
    assert _reasons(match) == ["match.positions"] and match.rmsd_A < 0.3


def test_the_faces_of_a_slab_are_two_surfaces():
    """MgO(111) with Mg up is not the slab with O up, unless it may be turned
    over; and what lies on one face of a symmetric slab is not on the other."""
    oxide = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    up, down = (s.atoms for s in generate_slabs(oxide, (1, 1, 1), min_thickness_A=8.0,
                                                vacuum_A=12.0))
    assert not match_structures(up, down).matched
    turned = match_structures(up, down, turn_over=True)
    assert turned.matched and turned.rotation[2, 2] == pytest.approx(-1.0)
    slab = rutile_110()
    slab.pbc = True                               # a gap makes a slab all the same
    above = slab.copy()
    above.positions[int(np.argmax(slab.positions[:, 2])), 2] += 0.5
    below = slab.copy()
    below.positions[int(np.argmin(slab.positions[:, 2])), 2] -= 0.5
    assert not match_structures(above, below).matched
    assert match_structures(above, below, turn_over=True).matched


def test_a_difference_is_an_answer_and_not_logged(caplog):
    slab = _slab()
    a, b = (place_molecule(slab, Atoms("O"), _site(slab, s), height_A="bonded")
            for s in ("top1", "bridge2"))
    assert not match_structures(a, b).matched and not caplog.records


def test_the_reason_is_said():
    slab = _slab()
    one = _on(slab, _site(slab, "top1"))
    other = place_molecule(slab, molecule("H2O"), _site(slab, "top1"), height_A=2.0)
    match = match_structures(one, other)
    assert _reasons(match) == ["match.composition"] and "C 1 and 0" in match.reason
    assert match.permutation is None and match.rmsd_A == float("inf")
    strained = one.copy()
    strained.set_cell(one.cell[:] * [1.05, 1.05, 1.0], scale_atoms=True)
    match = match_structures(one, strained)
    assert _reasons(match) == ["match.cell"] and "shortest vectors" in match.reason
    slight = one.copy()
    slight.set_cell(one.cell[:] * [1.005, 1.005, 1.0], scale_atoms=True)
    assert match_structures(one, slight).matched
    box = METHANOL.copy()
    box.set_cell(np.eye(3) * 4.0)
    box.pbc = True
    assert "a molecule and a crystal" in match_structures(METHANOL, box).reason
    # a hydrogen gone from the oxygen to the metal beside it: a bond, not a place
    split = one.copy()
    h = next(i for i in range(len(split) - 6, len(split)) if split.symbols[i] == "H"
             and split.get_distance(i, len(split) - 5) < 1.1)
    split.positions[h] += [0, 0, 1.2]
    assert "match.bonds" in _reasons(match_structures(one, split))


@pytest.mark.parametrize("name", ["CH3OH", "CH3CH2OH", "C6H6", "CO2", "CO", "O", "CH4",
                                  "C2H2", "SF6"])
def test_a_molecule_is_itself_however_it_lies(name):
    from ase.collections import g2
    first = molecule(name) if name in g2.names else Atoms(
        "SF6", np.r_[[[0, 0, 0]], 1.56 * np.r_[np.eye(3), -np.eye(3)]])
    rng = np.random.default_rng(1)
    for _ in range(3):
        second = first[rng.permutation(len(first))]
        turn = rotation_about(rng.normal(size=3), rng.uniform(0, 6))
        second.positions = second.positions @ turn.T + rng.uniform(-5, 5, 3)
        match = match_structures(first, second)
        assert match.matched and match.rmsd_A < 1e-10
        _laid_on(first, second, match)
        second.positions += rng.uniform(-0.03, 0.03, (len(first), 3))
        assert match_structures(first, second).matched


def test_molecules_that_are_not_one():
    # isomers, a rotamer, and the two hands of CHFClBr
    match = match_structures(molecule("CH3CH2OH"), molecule("CH3OCH3"))
    assert _reasons(match) == ["match.bonds", "match.positions"]
    hcn = Atoms("HCN", [[0, 0, 0], [1.07, 0, 0], [2.23, 0, 0]])
    hnc = Atoms("HNC", [[0, 0, 0], [1.00, 0, 0], [2.17, 0, 0]])
    assert "C-H 1 and 0" in match_structures(hcn, hnc).reason
    turned = METHANOL.copy()
    axis = METHANOL.positions[1] - METHANOL.positions[0]
    h = next(i for i in range(2, 6) if METHANOL.get_distance(i, 1) < 1.1)
    turned.positions[h] = METHANOL.positions[1] + rotation_about(axis, np.pi / 3) @ (
        METHANOL.positions[h] - METHANOL.positions[1])
    assert _reasons(match_structures(METHANOL, turned)) == ["match.positions"]
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    left = Atoms("CHFClBr", np.r_[[[0, 0, 0]], corners * [[1.09], [1.35], [1.77], [1.94]]])
    right = left.copy()
    right.positions *= [1, 1, -1]
    assert not match_structures(left, right).matched
    assert match_structures(left, right, mirror=True).rmsd_A < 1e-10


def test_a_crystal_on_other_vectors():
    first = bulk("GaAs", "zincblende", a=5.65).repeat(2)
    rng = np.random.default_rng(4)
    second = make_supercell(first, [[1, 1, 0], [0, 1, 2], [0, 0, 1]])
    second = second[rng.permutation(len(second))]
    second.positions += rng.uniform(0, 3, 3)
    turn = rotation_about(rng.normal(size=3), 1.0)
    second.set_cell(second.cell[:] @ turn.T, scale_atoms=True)
    assert match_structures(first, second).rmsd_A < 1e-9
    # antisites: the same elements in the same lattice, two atoms exchanged
    ga = first.symbols.search("Ga")[0]
    near, far = (np.argsort(first.get_distances(ga, first.symbols.search("As"), mic=True))[k]
                 for k in (0, -1))
    pairs = []
    for k in (near, far):
        one = first.copy()
        one.symbols[ga], one.symbols[first.symbols.search("As")[k]] = "As", "Ga"
        pairs.append(one)
    assert not match_structures(*pairs).matched and not match_structures(first, pairs[0]).matched
    operations = crystal_operations(first.positions, first.cell[:], first.numbers)
    assert match_structures(first, first, operations=operations).operation_index == 0


def test_the_matcher_counts_the_arrangements_of_a_coverage():
    """Every two of the nine tops, matched against the distinct ones found from
    the operations: as many of each as its multiplicity."""
    slab = fcc100("Cu", (3, 3, 2), a=3.6, vacuum=8.0)
    found = coverage_candidates(slab, [("O", 2)], kinds=("top",))
    tops = np.flatnonzero(slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1)
    count = dict.fromkeys(range(len(found.candidates)), 0)
    height = found.candidates[0].structure.positions[-1, 2] - slab.positions[:, 2].max()
    for n, i in enumerate(tops):
        for j in tops[:n]:
            atoms = slab.copy()
            for k in (i, j):
                add_adsorbate(atoms, "O", height, slab.positions[k, :2])
            which = [k for k, c in enumerate(found.candidates)
                     if match_structures(c.structure, atoms).matched]
            assert len(which) == 1
            count[which[0]] += 1
    assert list(count.values()) == [c.multiplicity for c in found.candidates]


def test_the_matcher_agrees_with_the_merging_of_relaxed_states(tmp_path):
    """Two candidates that relax to one minimum are merged by their energy and
    sites; the matcher says the same of their structures."""
    from ase.calculators.emt import EMT

    from srxnkit.surfaces import adsorption_candidates, relax_candidates
    slab = fcc100("Cu", (2, 2, 3), a=3.6, vacuum=8.0)
    from ase.constraints import FixAtoms
    slab.set_constraint(FixAtoms(range(len(slab))))
    found = adsorption_candidates(slab, Atoms("O"), kinds=("bridge", "hollow"))
    # the hollow, and a start beside it that slides in
    beside = found.candidates[-1].structure.copy()
    beside.positions[-1, :2] += [0.25, 0.1]
    found.candidates[0].structure = beside
    records = relax_candidates(found, EMT(), tmp_path)
    assert [r.same_as for r in records] == [None, 0]
    match = match_structures(records[0].structure, records[1].structure)
    assert match.matched and match.max_disp_A < 0.05


def test_what_cannot_be_compared_is_refused():
    slab, chain = _slab(), Atoms("H2", [[0, 0, 0], [1, 0, 0]], cell=[2, 9, 9],
                                 pbc=(True, False, False))
    broken = slab.copy()
    broken.positions[0, 0] = np.nan
    for wrong in (lambda: match_structures(chain, chain),
                  lambda: match_structures(slab, broken),
                  lambda: match_structures(slab, slab, rmsd_tol_A=-1.0),
                  lambda: match_structures(Atoms(), Atoms())):
        with pytest.raises(ValueError):
            wrong()
