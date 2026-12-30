"""The band's first images from the bond graph: relabeling that keeps every
bond, ligands that go around their metal, and the start check."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from every_case import every

pytest.importorskip("ase")
pytest.importorskip("scipy")
from ase import Atoms
from scipy.spatial.transform import Rotation

from srxnkit.atoms.band_start import fragment_images, start_report, with_stored_ends
from srxnkit.atoms.endpoints import match_endpoint, molecule_atoms
from srxnkit.atoms.search import band_start_images, idpp_images
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.validation.transition_checks import band_start_sound
from srxnkit.validation.verdicts import Severity

LIGANDS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]


def _tma():
    """Planar Al(CH3)3, 3 A above z = 0."""
    pos, sym = [[0.0, 0.0, 0.0]], ["Al"]
    for k in range(3):
        a = 2 * np.pi * k / 3
        c = 1.96 * np.array([np.cos(a), np.sin(a), 0.0])
        pos.append(c)
        sym.append("C")
        u = c / np.linalg.norm(c)
        v = np.cross(u, [0.0, 0.0, 1.0])
        for m in range(3):
            b = 2 * np.pi * m / 3 + 0.3
            pos.append(c + 1.09 * (0.34 * u + 0.94 * (np.cos(b) * v + np.sin(b) * np.array([0, 0, 1.0]))))
            sym.append("H")
    out = Atoms(sym, positions=pos)
    out.positions += [0.0, 0.0, 3.0]
    return out


def _turned(atoms, axis, degrees, shift=(0.0, 0.0, 0.0)):
    out = atoms.copy()
    r = Rotation.from_euler(axis, degrees, degrees=True).as_matrix()
    out.positions = (atoms.positions - atoms.positions[0]) @ r.T + atoms.positions[0] + shift
    return out


def _bonds(atoms):
    return {tuple(sorted(b)) for b in molecule_bonds(atoms)}


def _straight(a, b, n=9):
    return [a.copy()] + [Atoms(a.get_chemical_symbols(),
                               positions=(1 - t) * a.positions + t * b.positions)
                         for t in np.linspace(0, 1, n + 2)[1:-1]] + [b.copy()]


def test_a_separately_numbered_endpoint_is_renumbered_onto_the_first():
    a = _tma()
    order = [0] + [k for lig in (1, 2, 0) for k in
                   (LIGANDS[lig][0], *LIGANDS[lig][:0:-1])]
    b = _turned(a, "z", 70.0)[order]
    relabeled, record = match_endpoint(a, b, range(len(a)))
    assert _bonds(relabeled) == _bonds(a)
    assert record["relabeled"]
    # least motion: each ligand goes to the nearer of the turned positions
    moved = np.linalg.norm(relabeled.positions - a.positions, axis=1)
    assert moved[1:].max() < np.linalg.norm(_turned(a, "z", 70.0).positions
                                             - a.positions, axis=1)[1:].max() + 1e-9


@pytest.mark.parametrize("case", ["turn 180", "flip", "ligands exchanged"])
def test_idpp_fails_where_the_bond_graph_images_do_not(case):
    """On the straight line between these endpoints atoms meet: IDPP then
    divides by a zero distance and returns NaN, or pulls a ligand apart."""
    a = _tma()
    if case == "turn 180":
        b = _turned(a, "z", 180.0)
    elif case == "flip":
        b = _turned(a, "x", 180.0, (0.0, 0.0, -1.0))
    else:
        b = a.copy()
        p = a.positions.copy()
        for x, y in zip(LIGANDS[0], LIGANDS[1]):
            p[[x, y]] = p[[y, x]]
        b.positions = p
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idpp = idpp_images(a, b, 7)
    g = start_report(idpp)
    assert not g.finite or g.closest < 0.5 or g.stretch > 1.5
    assert band_start_sound(g, "idpp").severity >= Severity.WARN
    rigid = fragment_images(a, b, 7, range(len(a)))
    g = start_report(rigid)
    assert g.finite and g.closest > 0.8 and g.stretch < 1.05
    assert np.allclose(rigid[0].positions, a.positions)
    assert np.allclose(rigid[-1].positions, b.positions)


def test_a_methyl_turned_inside_out_is_a_warning():
    """Two hydrogens numbered the other way round: no bond is stretched and no
    atoms overlap, but the methyl is flattened on the way."""
    a = Atoms("CH4", positions=[[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63],
                                [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]])
    g = start_report(_straight(a, a[[0, 2, 1, 3, 4]], 7))
    assert g.stretch < 1.05 and g.squeeze < 0.75
    assert band_start_sound(g, "linear").severity >= Severity.WARN


def test_atoms_that_pass_through_each_other_between_images_are_seen():
    """Both images are clear of each other; the way between them is not."""
    images = [Atoms("Ar2", positions=[[0, 0, 0], [x, 0, 0]]) for x in (9, 3, -3, -9)]
    g = start_report(images)
    assert g.closest < 1e-6
    assert band_start_sound(g, "given").severity is Severity.FAIL


def test_a_molecule_that_turns_as_a_whole_is_not_deformed():
    a = _tma()
    images = fragment_images(a, _turned(a, "x", 100.0), 5, range(len(a)))
    for image in images[1:-1]:
        assert np.allclose(image.get_all_distances(), a.get_all_distances(), atol=1e-6)


def test_a_failing_idpp_start_is_replaced_and_the_record_says_so():
    a = _tma()
    images, record = band_start_images(a, _turned(a, "z", 180.0), 7, range(len(a)))
    assert record["method"].startswith("fragments")
    assert [t["method"] for t in record["replaced"]] == ["idpp"]
    assert record["verdict"].severity is Severity.PASS
    assert len(images) == 9


@every("interpolation", ["idpp", "fragments"])
def test_an_atom_that_counts_as_substrate_still_gets_a_band(interpolation, monkeypatch):
    """Cu on Cu(100): no piece can turn.  Straight images, polished, are taken when asked
    for and where those of IDPP are not sound."""
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms

    from srxnkit.atoms import minimum_energy_path
    from srxnkit.paths import NEBSettings
    slab = fcc100("Cu", size=(3, 3, 3), vacuum=6.0)
    slab.set_constraint(FixAtoms(mask=slab.get_tags() == 3))
    step = slab.cell[0, 0] / 3
    a, b = slab.copy(), slab.copy()
    for end, x in ((a, 0.5), (b, 1.5)):
        add_adsorbate(end, "Cu", 1.8, position=(x * step, 0.5 * step))
    assert molecule_atoms(a, b, range(9, len(a))) == []

    def torn(a, b, n):
        bad = a.copy()
        bad.positions[-1] = np.nan
        return [a, *[bad] * n, b]

    monkeypatch.setattr("srxnkit.atoms.band_start.idpp_images", torn)
    path = minimum_energy_path(a, b, EMT(), interpolation=interpolation, verify=False,
                               descend=False, settings=NEBSettings(n_images=3, max_steps=1))
    start = path["band"]["start"]
    assert start["method"].startswith("fragments")
    assert len(start["replaced"]) == (interpolation == "idpp")
    middle = fragment_images(a, b, 3, [])[2]
    assert np.allclose(middle.positions, 0.5 * (a.positions + b.positions))


def test_a_ligand_that_loses_an_atom_splits_into_pieces():
    """The H that leaves a methyl is no longer bonded to it at the far end, so
    the methyl's remaining atoms turn as one piece and the H moves alone."""
    a = _tma()
    b = _turned(a, "z", 90.0)
    b.positions[2] += [0.0, 0.0, 2.5]            # one H pulled off its carbon
    images = fragment_images(a, b, 5, range(len(a)))
    g = start_report(images)
    assert g.finite and g.closest > 0.5


@pytest.mark.slow
def test_an_adsorbate_bound_at_both_ends_is_told_from_the_substrate():
    """Bound to the surface through Al-O in both endpoints, the precursor is
    part of the substrate's bonded piece; it hangs off the periodic network
    by a bridge, and only it changes, so it is found -- down to its Al, not
    the O it binds."""
    grid = [[1.5 * i, 1.5 * j, 5.0] for i in range(4) for j in range(4)]
    surface = Atoms("C16", positions=grid, cell=[6.0, 6.0, 20.0], pbc=[True, True, False])
    surface += Atoms("O", positions=[[1.5, 1.5, 6.43]])
    a = _tma()
    a.positions += [1.5, 1.5, 8.23 - 3.0]
    b = _turned(a, "z", 70.0)
    order = [0] + [k for lig in (1, 2, 0) for k in (LIGANDS[lig][0], *LIGANDS[lig][:0:-1])]
    initial, final = surface + a, surface + b[order]
    n = len(surface)
    found = molecule_atoms(initial, final, range(len(initial)))
    assert found == list(range(n, len(initial)))
    relabeled, _ = match_endpoint(initial, final, found)
    assert _bonds(relabeled[n:]) == _bonds(initial[n:])


def _methyl_on_copper(n, shift=0.0, turn=0.0, order=(0, 1, 2, 3), wrap=False):
    """CH3 over an n x n Cu(111) slab, moved ``shift`` sites along the first
    axis and turned about the normal, its atoms listed in ``order``."""
    from ase.build import fcc111, molecule
    from ase.constraints import FixAtoms
    slab = fcc111("Cu", (n, n, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=range(len(slab))))
    methyl = molecule("CH3")
    methyl.positions -= methyl.positions[0]
    methyl.rotate(turn, "z")
    methyl.positions += [0.0, 1.47, slab.positions[:, 2].max() + 2.0]
    methyl.positions += shift * slab.cell[0] / n
    both = slab + methyl[list(order)]
    if wrap:
        both.wrap()
    return both


@every("n", [2, 3, 4])
@every("order", [(0, 1, 2, 3), (0, 2, 3, 1), (0, 1, 3, 2)])
@every("wrap", [False, True])
def test_a_methyl_hops_as_a_whole_in_a_small_cell(n, order, wrap):
    """One site over, every atom moves by the hop: however narrow the cell,
    however the hydrogens are listed, and across the cell's edge."""
    from srxnkit.atoms.search import prepared_final
    initial = _methyl_on_copper(n)
    final = _methyl_on_copper(n, 1.0 if n > 2 else 0.9, order=order, wrap=wrap)
    active = range(len(initial) - 4, len(initial))
    got, _, record = prepared_final(initial, final, active, "none", "auto")
    moved = (got.positions - initial.positions)[-4:]
    assert np.allclose(moved, moved[0], atol=1e-8), record
    assert np.linalg.norm(moved[0]) == pytest.approx(2.5527 * (1.0 if n > 2 else 0.9),
                                                     abs=1e-3)


def test_a_molecule_turning_in_a_small_cell_is_not_torn():
    """Hydrogens that travel more than half the cell keep their C-H bonds."""
    from srxnkit.atoms.objective import unwrap_to
    initial, final = _methyl_on_copper(2), _methyl_on_copper(2, 0.8, turn=100.0)
    molecule = range(len(initial) - 4, len(initial))

    def lengths(positions):
        return np.linalg.norm(positions[-3:] - positions[-4], axis=1)
    whole = lengths(initial.positions)
    assert lengths(unwrap_to(initial, final)).max() > 2.0          # each to its own image
    assert np.allclose(lengths(unwrap_to(initial, final, molecule)), whole, atol=1e-8)


def _hydrogens_swapped(atoms):
    """The same structure, two hydrogens of each methyl numbered the other way."""
    order = list(range(len(atoms)))
    for lig in LIGANDS:
        order[lig[1]], order[lig[2]] = order[lig[2]], order[lig[1]]
    return atoms[order]


def _squeeze(initial, final):
    return start_report(fragment_images(initial, final, 5, range(len(initial)))).squeeze


def test_an_endpoint_is_numbered_without_turning_a_methyl_inside_out():
    a = _tma()
    b = _hydrogens_swapped(_turned(a, "x", 100.0))
    assert _squeeze(a, b) < 0.75
    got, record = match_endpoint(a, b, range(len(a)), keep_numbering=True)
    assert _squeeze(a, got) > 0.95
    assert record["path_price"]["taken"] <= record["path_price"]["least_motion"]


def test_exchanged_ligands_stay_exchanged_and_their_hydrogens_are_matched():
    a = _tma()
    order = list(range(len(a)))
    for x, y in zip(LIGANDS[0], LIGANDS[1]):
        order[x], order[y] = y, x
    b = _hydrogens_swapped(a[order])
    got, record = match_endpoint(a, b, range(len(a)), keep_numbering=True)
    assert "same state" in record["declined"]
    carbons = [lig[0] for lig in LIGANDS]
    assert np.allclose(got.positions[carbons], a.positions[[5, 1, 9]])
    assert _squeeze(a, b) < 0.75
    assert _squeeze(a, got) > 0.9


def test_a_methyl_turned_with_its_numbers_keeps_its_turn():
    a = _tma()
    b = a[[0, 1, 3, 4, 2, *range(5, 13)]]                # 120 degrees about Al-C
    got, record = match_endpoint(a, b, range(len(a)), keep_numbering=True)
    assert np.allclose(got.positions, b.positions) and record["relabeled"] == []


def test_many_equal_molecules_are_matched_without_listing_every_assignment():
    a = Atoms("He12", positions=[[4.0 * i, 0, 0] for i in range(12)])
    b = a[list(range(11, -1, -1))]
    got, _ = match_endpoint(a, b, range(12))
    assert np.allclose(got.positions, a.positions)


def _hop_band(n_images):
    """An adatom on Al(100) from hollow to hollow, EMT, one calculator for all;
    the images and a list that grows by one with every calculation."""
    from ase.build import add_adsorbate, fcc100
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    calls = []

    class Counted(EMT):
        def calculate(self, *args, **kwargs):
            calls.append(1)
            super().calculate(*args, **kwargs)

    slab = fcc100("Al", (2, 2, 2), vacuum=5.0)
    add_adsorbate(slab, "Al", 1.9, "hollow")
    slab.set_constraint(FixAtoms(mask=[a.tag > 0 for a in slab]))
    shared, images = Counted(), []
    for t in np.linspace(0.0, 1.0, n_images + 2):
        image = slab.copy()
        image.positions[-1, 0] += t * slab.cell[0, 0] / 2
        image.positions[-1, 2] += 0.4 * np.sin(np.pi * t)
        image.calc = shared
        images.append(image)
    return images, calls


def test_stored_ends_cost_no_force_calls_in_an_ase_band():
    from ase.mep import NEB
    cost, forces = {}, {}
    for stored in (False, True):
        images, calls = _hop_band(5)
        if stored:
            images = with_stored_ends(images)
        band = NEB(images, allow_shared_calculator=True, method="improvedtangent")
        band.get_forces()
        band.set_positions(band.get_positions() + 0.01)          # one step
        before = len(calls)
        forces[stored] = band.get_forces()
        cost[stored] = len(calls) - before
    assert (cost[False], cost[True]) == (7, 5)
    assert np.allclose(forces[False], forces[True])
