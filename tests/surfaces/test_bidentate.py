"""A molecule on two sites at once: where its donors go, what it keeps clear of,
and how many arrangements each candidate stands for."""

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
from ase import Atoms
from ase.build import fcc100, fcc111, fcc211, molecule
from surface_cases import rutile_110

from srxnkit.graphs.bonds import BOND_SCALE, covalent_distance
from srxnkit.graphs.contacts import contact_distance
from srxnkit.surfaces import (
    bidentate_candidates,
    donor_pairs,
    place_bidentate,
    slab_sites,
    write_candidates,
)
from srxnkit.surfaces.orientations import same_arrangement

FORMATE = Atoms("CHOO", [[0, 0, 0], [0, 0, 1.10], [1.12, 0, -0.56], [-1.12, 0, -0.56]])
GLYCOL = Atoms("OCCOH6", [[0, 0, 0], [0.6, 1.28, 0], [2.12, 1.28, 0], [2.72, 0, 0],
                          [-0.96, 0, 0], [3.68, 0, 0], [0.25, 1.8, 0.89], [0.25, 1.8, -0.89],
                          [2.47, 1.8, 0.89], [2.47, 1.8, -0.89]])
MOLECULES = {"formate": (FORMATE, (2, 3), {}), "ethylene": (molecule("C2H4"), (0, 1), {}),
             "ethanediol": (GLYCOL, (0, 3), {}), "oxygen": (molecule("O2"), (0, 1), {})}
TITANIA = dict(kinds=("dangling",), valences={"Ti": 6, "O": 3}, distance_tol_A=0.8)
SLABS = {"fcc(111)": (lambda: fcc111("Cu", (3, 3, 4), a=3.6, vacuum=8.0), {}),
         "fcc(100)": (lambda: fcc100("Cu", (3, 3, 4), a=3.6, vacuum=8.0), {}),
         "TiO2(110)": (lambda: rutile_110().repeat((2, 1, 1)), dict(distance_tol_A=0.8))}


def test_the_donors_of_a_molecule():
    assert donor_pairs(FORMATE) == [(2, 3)] and donor_pairs(GLYCOL) == [(0, 3)]
    assert donor_pairs(molecule("C2H4")) == [(0, 1)] == donor_pairs(molecule("O2"))
    # an ethane has no hand free, an ethanol one, and methyl formate two unlike
    for name in ("C2H6", "CH3CH2OH", "HCOOCH3"):
        assert donor_pairs(molecule(name)) == []


@pytest.mark.parametrize("surface", SLABS)
@pytest.mark.parametrize("name", MOLECULES)
def test_the_donors_stand_on_their_sites_and_nothing_is_too_near(name, surface):
    mol, donors, _ = MOLECULES[name]
    slab, options = SLABS[surface][0](), SLABS[surface][1]
    found = bidentate_candidates(slab, mol, tilts_deg=(0.0, 25.0), **options)
    assert found.donors == [donors]
    own = np.linalg.norm(mol.positions[donors[0]] - mol.positions[donors[1]])
    n, symbols, metal = len(mol), mol.get_chemical_symbols(), slab.get_chemical_symbols()
    inside = mol.get_all_distances()
    for c in found.candidates:
        atoms = c.structure
        assert len(atoms) == len(slab) + n and np.array_equal(
            atoms.positions[:len(slab)], slab.positions)
        x = atoms.positions[-n:]
        # the molecule is not bent, nor turned into its mirror image
        assert np.allclose(np.linalg.norm(x[:, None] - x[None], axis=-1), inside)
        assert abs(c.misfit_A) <= options.get("distance_tol_A", 0.4) and c.distance_A - c.misfit_A == pytest.approx(own)
        for donor, site in zip(c.donors, c.sites):
            off = np.linalg.norm((x[donor] - site.position)[:2])
            assert off <= abs(c.misfit_A) / 2 + 1e-6
        # its middle is over the donors, not under them
        assert x[:, 2].mean() >= x[list(c.donors), 2].mean() - 1e-6
        if not c.clear:
            continue
        d = atoms.get_all_distances(mic=True)[-n:, :-n]
        for i, j in itertools.product(range(n), range(len(slab))):
            limit = (covalent_distance(symbols[i], metal[j]) if i in donors else
                     BOND_SCALE * covalent_distance(symbols[i], metal[j])
                     if min(inside[i, donors[0]], inside[i, donors[1]]) < 1.6 else
                     contact_distance(symbols[i], metal[j]))
            assert d[i, j] >= limit - 1e-5
    assert any(c.clear and c.guards.trusted for c in found.candidates)


def test_formate_stands_on_two_neighbors():
    """On (111) and (100) with its plane upright; half of every misfit at each
    oxygen, a bond length above its atom."""
    for build in (fcc111, fcc100):
        slab = build("Cu", (3, 3, 4), a=3.6, vacuum=8.0)
        found = bidentate_candidates(slab, FORMATE, kinds=("top",))
        nearest = 3.6 / math.sqrt(2)
        (c,) = found.candidates
        assert c.distance_A == pytest.approx(nearest)
        assert c.misfit_A == pytest.approx(nearest - 2.24)
        # 9 atoms, 6 or 4 neighbors, each pair counted once
        assert c.multiplicity == found.n_pairs == 9 * (6 if build is fcc111 else 4) // 2
        bond, off = covalent_distance("O", "Cu"), c.misfit_A / 2
        assert c.lifted_A == pytest.approx(0.0, abs=1e-6)
        x = c.structure.positions[-4:]
        top = slab.positions[:, 2].max()
        assert np.allclose(x[2:, 2] - top, bond) and off < 0.2
        assert x[1, 2] > x[0, 2] > x[2, 2]


def test_formate_on_the_titanium_row_of_rutile():
    slab = rutile_110().repeat((3, 1, 1))
    found = bidentate_candidates(slab, FORMATE, **TITANIA)
    on = {c.sites[0].atom is not None and slab.symbols[c.sites[0].atom]: c
          for c in found.candidates}
    assert set(on) == {"Ti", "O"}
    assert on["Ti"].distance_A == pytest.approx(2.959) and on["Ti"].multiplicity == 3
    with pytest.raises(ValueError, match="as far apart"):
        bidentate_candidates(slab, FORMATE, **{**TITANIA, "distance_tol_A": 0.4})


@pytest.mark.parametrize("build, size", [(fcc111, (2, 2, 3)), (fcc100, (2, 2, 3)),
                                         (fcc211, (3, 2, 3))])
@pytest.mark.parametrize("mol, tilts", [(FORMATE, (0.0, 20.0)), (GLYCOL, (15.0,))])
def test_the_multiplicities_count_every_arrangement(build, size, mol, tilts):
    """Against every pair of sites of the cell in turn, both ways round and
    tilted either way, told apart as they lie in the cell."""
    slab = build("Cu", size, a=3.6, vacuum=8.0)
    donors = donor_pairs(mol)[0]
    kinds = ("top",) if build is not fcc211 else ("top", "bridge")
    found = bidentate_candidates(slab, mol, kinds=kinds, tilts_deg=tilts)
    sites = [s for s in slab_sites(slab, kinds=kinds)[1] if s.kind in kinds]
    symbols, n = mol.get_chemical_symbols(), len(mol)
    seen, pairs = [], 0
    signed = {s * t for t in tilts for s in (1, -1)}
    inverse = np.linalg.inv(slab.cell[:])
    for a, b in itertools.product(range(len(sites)), repeat=2):
        for i, j in itertools.product((-2, -1, 0, 1, 2), repeat=2):
            shift = i * slab.cell[0] + j * slab.cell[1]
            far = np.linalg.norm(sites[b].position[:2] + shift[:2] - sites[a].position[:2])
            if not 0.5 < far < 4.0:
                continue
            other = type(sites[b])(sites[b].position + shift, sites[b].label, sites[b].kind,
                                   sites[b].direction, sites[b].atom)
            one = [place_bidentate(slab, mol, donors, (sites[a], other), tilt_deg=t)
                   for t in signed]
            if abs(one[0].misfit_A) > 0.4:
                continue
            pairs += 1
            for c in one:
                x = c.structure.positions[-n:]
                middle = x.mean(axis=0) @ inverse
                x = x - np.floor(middle * [1, 1, 0] + 1e-6) @ slab.cell[:]
                if not any(np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)) < 0.02 and
                           same_arrangement(x, y, symbols, [np.eye(3)]) for y in seen):
                    seen.append(x)
    assert found.n_pairs == pairs // 2                   # each came both ways round
    assert found.arrangements == len(seen)


def test_the_candidates_are_written_like_any_others(tmp_path):
    slab = fcc111("Cu", (2, 2, 3), a=3.6, vacuum=8.0)
    found = bidentate_candidates(slab, FORMATE, kinds=("top",), tilts_deg=(0.0, 20.0))
    paths = write_candidates(found, tmp_path)
    assert len(list(paths["candidates"].glob("*.extxyz"))) == 3    # upright, toward each hollow
    assert "12 pairs of sites fit" in paths["table"].read_text(encoding="utf-8")


def test_a_molecule_too_large_for_the_cell_is_told():
    slab = fcc111("Cu", (1, 1, 3), a=3.6, vacuum=8.0)
    (c, *_) = bidentate_candidates(slab, GLYCOL, kinds=("top",)).candidates
    assert "bidentate.clear_of_images" in [v.id for v in c.guards.by_severity()]


def test_what_cannot_be_placed_is_refused():
    slab = fcc111("Cu", (2, 2, 3), a=3.6, vacuum=8.0)
    top = [s for s in slab_sites(slab)[1] if s.kind == "top"]
    for wrong in (dict(donors=(2, 2)), dict(donors=(2, 9)), dict(donors=(2,)),
                  dict(sites=top[:1]), dict(sites=[top[0], top[0]]), dict(tilt_deg=95.0)):
        with pytest.raises(ValueError):
            place_bidentate(**{"slab": slab, "molecule": FORMATE, "donors": (2, 3),
                               "sites": top[:2], **wrong})
    with pytest.raises(ValueError, match="give donors"):
        bidentate_candidates(slab, molecule("CH4"))
    with pytest.raises(ValueError, match="distance_tol_A"):
        bidentate_candidates(slab, FORMATE, distance_tol_A=-1.0)


def test_a_molecule_on_two_sites_relaxes_whole_and_equal_minima_are_merged(tmp_path):
    """O2 from top and bridge, and from bridge and hollow, on a surface whose
    pull on O is largest in the hollow: over it, whole, both times."""
    from ase.constraints import FixAtoms
    from pair_morse import PairMorse

    from srxnkit.surfaces import relax_candidates
    slab = fcc100("Cu", (2, 2, 2), a=3.6, vacuum=7.0)
    slab.set_constraint(FixAtoms(range(len(slab))))
    found = bidentate_candidates(slab, Atoms("O2", [[0, 0, 0], [1.25, 0, 0]]), donors=(0, 1))
    potential = PairMorse({("O", "O"): (5.0, 2.0, 1.25), ("Cu", "O"): (0.6, 1.5, 2.0)},
                          valence={}, k_valence=0.0)
    records = relax_candidates(found, potential, tmp_path)
    assert len(records) == len(found.candidates) > 1
    assert all(r.is_minimum and r.pieces == ("O2",) for r in records)
    assert [r.same_as for r in records] == [None] + [0] * (len(records) - 1)
