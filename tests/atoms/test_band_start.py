"""The band's first images from the bond graph: relabeling that keeps every
bond, rigid fragments turned about their metal, and the start check."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")
from ase import Atoms
from scipy.spatial.transform import Rotation

from srxnkit.atoms.band_start import rigid_fragment_images, start_geometry
from srxnkit.atoms.endpoints import match_endpoint, molecule_atoms
from srxnkit.atoms.search import band_start_images, idpp_images
from srxnkit.evidence.transitions import band_start_sound
from srxnkit.evidence.verdicts import Severity
from srxnkit.graphs.bonds import molecule_bonds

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
def test_idpp_fails_where_the_rigid_fragments_do_not(case):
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
    g = start_geometry(idpp)
    assert g["nan"] or g["closest_contact"] < 0.5 or g["largest_stretch"] > 1.5
    assert band_start_sound(g, "idpp").severity >= Severity.WARN
    rigid = rigid_fragment_images(a, b, 7, range(len(a)))
    g = start_geometry(rigid)
    assert not g["nan"] and g["closest_contact"] > 0.8 and g["largest_stretch"] < 1.05
    assert np.allclose(rigid[0].positions, a.positions)
    assert np.allclose(rigid[-1].positions, b.positions)


def test_a_straight_line_through_the_metal_fails_the_start_check():
    a = _tma()
    g = start_geometry(_straight(a, _turned(a, "z", 170.0)))
    assert g["closest_contact"] < 0.5
    assert band_start_sound(g, "linear").severity is Severity.FAIL


def test_a_torn_ligand_is_a_warning():
    a = _tma()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g = start_geometry(idpp_images(a, _turned(a, "z", 179.0), 9))
    assert g["largest_stretch"] > 1.5
    assert band_start_sound(g, "idpp").severity >= Severity.WARN


def test_a_failing_idpp_start_is_replaced_and_the_record_says_so():
    a = _tma()
    images, record = band_start_images(a, _turned(a, "z", 180.0), 7, range(len(a)))
    assert record["method"].startswith("fragments")
    assert [t["method"] for t in record["replaced"]] == ["idpp"]
    assert record["verdict"].severity is Severity.PASS
    assert len(images) == 9


def test_a_sound_idpp_start_is_kept():
    a = _tma()
    _, record = band_start_images(a, _turned(a, "z", 60.0, (0.3, 0.0, 0.0)), 5,
                                  range(len(a)))
    assert record["method"] == "idpp" and record["verdict"].severity is Severity.PASS


def test_a_ligand_that_loses_an_atom_splits_into_rigid_pieces():
    """The H that leaves a methyl is no longer bonded to it at the far end, so
    the methyl's remaining atoms turn as one piece and the H moves alone."""
    a = _tma()
    b = _turned(a, "z", 90.0)
    b.positions[2] += [0.0, 0.0, 2.5]            # one H pulled off its carbon
    images = rigid_fragment_images(a, b, 5, range(len(a)))
    g = start_geometry(images)
    assert not g["nan"] and g["closest_contact"] > 0.5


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


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 3, 1), (0, 1, 3, 2)])
@pytest.mark.parametrize("wrap", [False, True])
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
