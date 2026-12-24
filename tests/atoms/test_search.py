"""Minima, saddles and bands of real structures through ASE calculators.

Two systems with known answers, both cheap enough for every run:

* a Au adatom on Al(100) with EMT, the substrate's lower layers frozen -- the
  hollow-to-hollow hop has a 0.374 eV barrier (ASE's own NEB tutorial), and
  the ontop site is a symmetric saddle a plain relaxation stays on;
* a free seven-atom Lennard-Jones cluster started from a planar hexagon, a
  stationary point with several negative curvatures, where rigid rotations
  must be projected out before anything is counted.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms

from srxnkit.atoms import (
    find_saddle,
    minimum_energy_path,
    relax_to_minimum,
    resolve_active,
    rigid_kind,
)

HOP_BARRIER_EV = 0.374


def _slab(site="hollow", shift=0.0):
    slab = fcc100("Al", size=(2, 2, 3))
    add_adsorbate(slab, "Au", 1.7, site)
    slab.center(axis=2, vacuum=4.0)
    slab.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in slab]))
    slab.positions[-1, 0] += shift
    return slab


@pytest.fixture(scope="module")
def endpoints():
    initial = relax_to_minimum(_slab(), EMT(), tag="initial")
    half_cell = _slab().get_cell()[0, 0] / 2.0
    final = relax_to_minimum(_slab(shift=half_cell), EMT(), tag="final")
    return initial, final


@pytest.fixture(scope="module")
def hop(endpoints, tmp_path_factory):
    initial, final = endpoints
    return minimum_energy_path(initial["atoms"], final["atoms"], EMT(), tag="hop",
                               workdir=tmp_path_factory.mktemp("hop"))


def _guard(artifact, identifier):
    return [v for v in artifact["guards"]["verdicts"] if v["id"] == identifier]


def test_active_atoms_and_rigid_motion_follow_the_structure():
    slab = _slab()
    active = resolve_active(slab)
    assert len(active) == 5                  # top Al layer and the adatom
    assert rigid_kind(slab, active) == "none"
    assert rigid_kind(Atoms("Ar2", positions=[[0, 0, 0], [0, 0, 1]]), [0, 1]) == "all"


def test_a_symmetric_start_is_relaxed_off_its_saddle():
    out = relax_to_minimum(_slab("ontop"), EMT(), tag="ontop")
    assert out["escaped_saddles"] >= 1
    assert out["cycles"][0]["lowest_curvature_eV_A2"] < 0.0
    assert out["verification"]["order"] == 0 and out["trusted"]
    # it fell into a hollow equivalent to one a relaxation started there
    # reaches: the adatoms differ by a lattice vector of the 2x2 surface
    hollow = relax_to_minimum(_slab(), EMT(), verify=False, tag="hollow")
    spacing = out["atoms"].get_cell()[0, 0] / 2.0
    lateral = (out["atoms"].positions[-1] - hollow["atoms"].positions[-1])[:2]
    assert np.abs(lateral - np.round(lateral / spacing) * spacing).max() < 0.05
    # and the same energy, to what two relaxations stopped at fmax can agree:
    # up to fmax^2 / 2k for each of the five active atoms, with the lateral
    # mode of the adatom as soft as k ~ 0.75 eV/A^2 (a 4 meV mode)
    fmax, soft_k = 0.01, 0.75
    bound = 5 * fmax**2 / (2 * soft_k)
    assert out["energy_eV"] == pytest.approx(hollow["energy_eV"], abs=2 * bound)


def test_the_band_finds_the_known_hop_barrier(hop):
    assert hop["trusted"]
    assert hop["band"]["converged"] and hop["band"]["climbing_index"] is not None
    assert hop["band"]["maxima"] == [hop["band"]["climbing_index"]]
    assert hop["initial_barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)
    assert hop["verification"]["order"] == 1
    assert {side["reached"] for side in hop["descent"].values()} == \
        {"initial", "final"}
    (connection,) = _guard(hop, "transition.connects_endpoints")
    assert connection["severity"] == "PASS"
    # a saddle's imaginary mode is the point, so the minimum check is not run
    assert not _guard(hop, "vib.imaginary_modes")


def test_the_artifact_and_its_structures_are_written(hop):
    path = hop["path"]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["kind"] == "transition_state" and data["schema_version"] == 1
    assert set(data["structures"]) >= {"saddle", "path", "start", "descent_plus",
                                       "descent_minus"}
    images = ase.io.read(str(path).replace("transition_state.json", "path.extxyz"),
                         index=":")
    assert len(images) == hop["band"]["n_images"] + 2
    start = ase.io.read(str(path).replace("transition_state.json", "start.extxyz"),
                        index=":")
    assert len(start) == len(images) == len(hop["start_images"])
    np.testing.assert_allclose(start[0].positions, images[0].positions, atol=1e-6)
    assert "energy_eV" in images[1].info and "energy_eV" not in start[1].info


@pytest.mark.parametrize("method", ["dimer", "eigenvector"])
def test_every_single_ended_method_reaches_the_same_saddle(method, hop, endpoints):
    initial, final = endpoints
    start = hop["images"][hop["band"]["peak_index"] - 1]
    out = find_saddle(start, EMT(), method=method, initial=initial["atoms"],
                      final=final["atoms"], tag=method)
    assert out["trusted"], out["guards"]
    assert out["initial_barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)


@pytest.mark.parametrize("interpolation", ["fsm", "gsm"])
def test_a_string_grown_on_the_potential_starts_the_same_band(interpolation, endpoints,
                                                              tmp_path):
    """The band from a freezing or growing string reaches the same saddle as
    the one from IDPP, and the string's own force calls are recorded."""
    initial, final = endpoints
    out = minimum_energy_path(initial["atoms"], final["atoms"], EMT(),
                              interpolation=interpolation, tag=interpolation,
                              workdir=tmp_path)
    assert out["trusted"]
    assert out["initial_barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)
    assert out["verification"]["order"] == 1
    string = out["band"]["string"]
    assert string["method"] == {"fsm": "freezing", "gsm": "growing"}[interpolation]
    assert string["force_calls"] > 0
    # a string's nodes need not sit on the minimum energy path, so its highest
    # node may lie above the saddle (2 meV here); only the band finds the saddle
    assert abs(string["highest_node_eV"] - out["saddle"]["energy_eV"]) < 0.05
    assert out["provenance"]["args"]["interpolation"] == interpolation


def test_artn_leaves_the_minimum_along_a_push(endpoints):
    initial, final = endpoints
    push = np.zeros((len(initial["atoms"]), 3))
    push[-1] = [1.0, 0.0, 0.0]
    out = find_saddle(initial["atoms"], EMT(), method="artn", direction=push,
                      initial=initial["atoms"], final=final["atoms"], tag="artn")
    assert out["saddle"]["converged"]
    assert out["saddle"]["history"][0]["phase"] == "activation"
    assert out["initial_barrier_eV"] == pytest.approx(HOP_BARRIER_EV, abs=3e-3)
    assert out["verification"]["order"] == 1


@pytest.mark.slow
def test_a_bond_change_push_reaches_the_saddle_of_its_step():
    """The push from the bonds the hop makes and breaks finds *that* hop.

    In a 4x4 cell the adatom's four neighbors in the next hollow are other
    atoms than in this one (in the 2x2 cell they are the same atoms, other
    images), so the hop is named by two bonds broken and two formed.  The
    saddle descends to both minima of the hypothesized step.
    """
    from srxnkit.saddles import bond_change_direction

    def slab(shift=0.0):
        s = fcc100("Al", size=(4, 4, 3))
        add_adsorbate(s, "Au", 1.7, "hollow")
        s.center(axis=2, vacuum=4.0)
        s.set_constraint(FixAtoms(mask=[atom.tag > 1 for atom in s]))
        s.positions[-1, 0] += shift
        return s

    spacing = fcc100("Al", size=(2, 2, 3)).get_cell()[0, 0] / 2.0
    initial = relax_to_minimum(slab(), EMT(), tag="initial")["atoms"]
    final = relax_to_minimum(slab(shift=spacing), EMT(), tag="final")["atoms"]
    adatom = len(initial) - 1

    def neighbors(atoms):
        d = atoms.get_distances(adatom, range(adatom), mic=True)
        return {int(i) for i in np.flatnonzero(d < 3.2)}

    before, after = neighbors(initial), neighbors(final)
    forming = [(adatom, j) for j in sorted(after - before)]
    breaking = [(adatom, j) for j in sorted(before - after)]
    assert len(forming) == 2 and len(breaking) == 2
    push = bond_change_direction(initial.positions, forming, breaking,
                                 cell=initial.cell, pbc=initial.pbc)
    out = find_saddle(initial, EMT(), method="artn", direction=push,
                      initial=initial, final=final, tag="bond-change")
    assert out["verification"]["order"] == 1
    assert sorted(side["reached"] for side in out["descent"].values()) == [
        "final", "initial"]
    band = minimum_energy_path(initial, final, EMT(), tag="hop4x4")
    assert out["initial_barrier_eV"] == pytest.approx(band["initial_barrier_eV"],
                                                      abs=3e-3)


def test_a_free_cluster_is_relaxed_with_its_rotations_projected():
    r = 2 ** (1 / 6)
    hexagon = [[0, 0, 0]] + [[r * np.cos(k * np.pi / 3), r * np.sin(k * np.pi / 3), 0]
                             for k in range(6)]
    cluster = Atoms("Ar7", positions=hexagon)
    out = relax_to_minimum(cluster, LennardJones(sigma=1.0, epsilon=1.0, rc=5.0),
                           tag="lj7")
    assert out["rigid"] == "all"
    assert out["cycles"][0]["unstable_modes"] >= 1
    assert out["verification"]["order"] == 0
    assert out["verification"]["expected_zero_modes"] == 6
    assert _guard(out, "transition.rigid_projection")
    assert out["trusted"]
