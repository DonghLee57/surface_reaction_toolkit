"""The viewer in the browser: its edits on plain structures, and its server over HTTP."""

from __future__ import annotations

import http.client
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write
from every_case import every

from srxnkit.graphs.roles import AtomRole, StructureRoles, attach_roles, read_roles
from srxnkit.studio import server as studio
from srxnkit.studio.edits import (
    ORIGIN,
    UNASSIGNED,
    apply_structure_edit,
    atoms_from_payload,
    close_contacts,
    edit_payload,
    frame_count,
    load_structure_payload,
    save_structure,
    structure_payload,
)


def surface(energy=-1.5):
    """Pt(111) with two hydroxyls (8-11) and a methoxy (12-16), roles and all."""
    slab = fcc111("Pt", (2, 2, 2), a=4.8, vacuum=9.0)
    top = slab.positions[4:].copy()
    for k in range(2):
        slab += Atoms("OH", top[k] + [[0, 0, 2.0], [0.75, 0, 2.6]])
    slab += Atoms("OCH3", top[3] + [[0, 0, 2.0], [0, 0, 3.43], [1.03, 0, 3.8],
                                    [-0.51, 0.89, 3.8], [-0.51, -0.89, 3.8]])
    slab.set_constraint(FixAtoms(range(4)))
    slab.set_initial_charges(np.arange(17) / 10)
    slab.info = {"label": "start"}
    forces = np.zeros((17, 3))
    forces[0, 2], forces[9, 0] = 9.0, 0.25               # the first on an atom that is held
    slab.calc = SinglePointCalculator(slab, energy=energy, forces=forces)
    return attach_roles(slab, StructureRoles.from_atoms(
        {"substrate": range(8), "reactive_group": range(8, 12), "inhibitor": range(12, 17)},
        groups={"OH a": [8, 9], "OH b": [10, 11], "methoxy": range(12, 17)},
        frozen=range(4)))


@pytest.fixture
def folder(tmp_path):
    """``root`` with a structure, a band of three frames and results; a file beside it."""
    root = tmp_path / "root"
    (root / "result/data").mkdir(parents=True)
    (root / "result/figures").mkdir()
    (root / "result/structures").mkdir()
    write(root / "one.extxyz", surface())
    band = [surface(energy=e) for e in (-1.0, 0.5, -2.0)]
    band[1].positions[9, 0] += 0.123456789
    write(root / "band.extxyz", band)
    write(root / "result/structures/slab.extxyz", surface())
    write(tmp_path / "outside.extxyz", surface())
    (root / "result/manifest.json").write_text(json.dumps(dict(example="sites", trusted=True)))
    (root / "result/data/results.json").write_text(
        '{"barrier_eV": NaN, "verdicts": [{"id": "a.b", "severity": "WARN", "summary": "s"}]}')
    (root / "result/data/table.csv").write_text("a,b\n1,2\n3,4\n")
    (root / "result/figures/f.svg").write_text("<svg><script>alert(1)</script></svg>")
    return root


# ---- edits -----------------------------------------------------------------------------

def test_an_atom_is_added_last_beside_another_and_into_a_group():
    atoms, roles = surface(), read_roles(surface())
    edit = dict(action="add_atom", symbol="H", relative_to=13, offset_A=(0, 0, 1.1),
                role="INHIBITOR", group="methoxy")
    new, given = apply_structure_edit(atoms, roles, edit)
    assert len(new) == 18 and len(atoms) == 17
    assert new.symbols[17] == "H"
    assert np.allclose(new.positions[17], atoms.positions[13] + [0, 0, 1.1])
    assert given.by_atom[17] is AtomRole.INHIBITOR
    assert dict(given.groups)["methoxy"] == (*range(12, 17), 17)
    assert given.atoms[:17] == roles.atoms

    new, given = apply_structure_edit(atoms, None, dict(action="add_atom", symbol="Ti",
                                                        position_A=[1, 2, 20]))
    assert np.allclose(new.positions[17], [1, 2, 20]) and not given.atoms


def test_atoms_move_by_a_step_to_a_place_and_as_a_role():
    atoms, roles = surface(), read_roles(surface())
    new, _ = apply_structure_edit(atoms, roles, dict(action="move_atoms", indices=[0, 9],
                                                     delta_A=[0.1, 0, -0.2]))
    moved = new.positions - atoms.positions              # atom 0 too, which FixAtoms holds
    assert np.allclose(moved[[0, 9]], [0.1, 0, -0.2])
    assert np.count_nonzero(np.abs(moved).max(axis=1)) == 2
    for name in (dict(role="inhibitor"), dict(group="methoxy"), dict(indices=range(12, 17))):
        new, same = apply_structure_edit(atoms, roles, dict(action="move_atoms",
                                                            position_A=[5, 5, 15], **name))
        assert np.allclose(new.positions[12:].mean(axis=0), [5, 5, 15])
        assert np.allclose(new.get_distance(12, 13), atoms.get_distance(12, 13))
        assert np.allclose(new.positions[:12], atoms.positions[:12]) and same == roles


@every("gone", [[0], [16], [9], [8, 9], [2, 9, 13], [3, 8, 9, 10, 12, 16],
                list(range(1, 17))])
def test_deleting_atoms_leaves_every_other_with_its_role_and_group(gone):
    atoms, roles = surface(), read_roles(surface())
    atoms.set_tags(range(17))                            # who each atom was
    new, given = apply_structure_edit(atoms, roles, dict(action="delete_atoms", indices=gone))
    was = new.get_tags().tolist()
    assert was == [i for i in range(17) if i not in gone]
    assert {was[i]: r for i, r in given.atoms} == {
        i: r for i, r in roles.atoms if i not in gone}
    assert {n: [was[i] for i in some] for n, some in given.groups} == {
        n: left for n, some in roles.groups if (left := [i for i in some if i not in gone])}
    assert {was[i] for i in given.frozen} == roles.frozen - set(gone)
    held = {was[i] for c in new.constraints for i in c.index}
    assert held == set(range(4)) - set(gone)


def test_a_role_is_assigned_and_groups_follow():
    atoms, roles = surface(), read_roles(surface())

    def assigned(**edit):
        return apply_structure_edit(atoms, roles, dict(action="assign_role", **edit))[1]

    whole = assigned(indices=[8, 9], role="spectator")
    assert whole.of("spectator") == {8, 9} and dict(whole.groups)["OH a"] == (8, 9)
    part = assigned(indices=[9], role="spectator")
    assert dict(part.groups)["OH a"] == (8,) and 9 not in part.group_of
    named = assigned(indices=[8, 10], role="ligand", group="pair")
    assert dict(named.groups) == {"OH a": (9,), "OH b": (11,), "pair": (8, 10),
                                  "methoxy": tuple(range(12, 17))}
    none = assigned(indices=[8, 9], role=UNASSIGNED)
    assert len(none.atoms) == 15 and "OH a" not in dict(none.groups)
    with pytest.raises(ValueError, match="mixes the roles"):
        assigned(indices=[8], role="ligand", group="methoxy")


def test_roles_are_guessed_for_a_structure_without():
    slab = fcc111("Pt", (3, 3, 3), vacuum=9.0)
    slab += Atoms("OH", slab.positions[18] + [[0, 0, 2.0], [0.75, 0, 2.6]])
    payload = structure_payload(slab, None)
    assert set(payload["roles"]) == {UNASSIGNED} and not payload["groups"]
    guessed = edit_payload(payload, dict(action="infer_roles"))
    assert guessed["roles"] == ["substrate"] * 27 + ["reactive_group"] * 2
    assert guessed["groups"] == {"group1": [27, 28]}
    # with the solid named, the rest is judged beside it
    guessed = edit_payload(structure_payload(surface(), None),
                           dict(action="infer_roles", substrate=list(range(8))))
    assert guessed["roles"][:8] == ["substrate"] * 8 and guessed["roles"][12:] == ["ligand"] * 5


@every("edit", [
    dict(action="explode"), dict(), dict(action="delete_atoms"),
    dict(action="delete_atoms", indices=[17]), dict(action="delete_atoms", indices=[-1]),
    dict(action="delete_atoms", indices=[True]), dict(action="delete_atoms", indices=[]),
    dict(action="delete_atoms", indices=range(17)), dict(action="delete_atoms", indices="12"),
    dict(action="move_atoms", indices=[1]), dict(action="move_atoms", indices=[1], delta_A=[1]),
    dict(action="move_atoms", indices=[1], delta_A=[float("nan"), 0, 0]),
    dict(action="move_atoms", role="coreactant", delta_A=[0, 0, 1]),
    dict(action="assign_role", indices=[1], role="king"), dict(action="assign_role", role="ligand"),
    dict(action="add_atom", symbol="Qq", position_A=[0, 0, 0]),
    dict(action="add_atom", symbol="X", position_A=[0, 0, 0]),
    dict(action="add_atom", symbol="H"),
    dict(action="add_atom", symbol="H", relative_to=3),
    dict(action="add_atom", symbol="H", relative_to=30, offset_A=[0, 0, 1])])
def test_an_edit_that_makes_no_sense_is_refused(edit):
    atoms = surface()
    with pytest.raises(ValueError):
        apply_structure_edit(atoms, read_roles(atoms), edit)


def test_contacts_leave_out_bonds_angles_and_hydrogen_bonds():
    water = Atoms("OH2", [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    assert close_contacts(water) == []
    other = water.copy()
    other.positions += [2.9, 0, 0]                       # O-H...O of 1.94 A
    assert [c[:2] for c in close_contacts(water + other)
            if {c[0], c[1]} == {1, 3}] == []
    methane = Atoms("CH4", 0.63 * np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1],
                                            [1, -1, -1]]))
    apart = Atoms("Ar", [[0, 0, 2.4]])
    found = close_contacts(methane + apart)
    assert {c[1] for c in found} == {5}
    assert all(d < least for _, _, d, least in found)
    # through the side of the cell
    pair = Atoms("Ar2", [[0.5, 5, 5], [9.5, 5, 5]], cell=[10, 10, 10], pbc=True)
    (i, j, d, _), = close_contacts(pair)
    assert (i, j) == (0, 1) and d == pytest.approx(1.0)
    # two atoms nearly at one place are a bond by their distance, and no less wrong
    assert [c[:2] for c in close_contacts(Atoms("CO", [[0, 0, 0], [0, 0, 0.3]]))] == [(0, 1)]
    for symbols, length in (("N2", 1.10), ("CO", 1.13), ("H2", 0.74), ("VN", 1.6)):
        assert close_contacts(Atoms(symbols, [[0, 0, 0], [0, 0, length]])) == []


# ---- files -----------------------------------------------------------------------------

def test_what_is_shown_of_a_file(folder):
    shown = load_structure_payload(folder / "band.extxyz", 1)
    assert (shown["frame"], shown["n_frames"]) == (1, 3)
    assert shown["energies_eV"] == [-1.0, 0.5, -2.0]
    assert shown["fmax_eV_A"] == pytest.approx([0.25] * 3)       # not of the atom held
    assert shown["roles"][12] == "inhibitor" and shown["groups"]["OH a"] == [8, 9]
    assert [8, 9] in shown["bonds"] and shown["origin"] == list(range(17))
    x = np.array(shown["positions_A"])
    for (i, j), shift in zip(shown["bonds"], shown["bond_shifts_A"]):
        assert np.linalg.norm(x[j] + shift - x[i]) < 3.6
    json.dumps(shown, allow_nan=False)
    assert frame_count(folder / "band.extxyz") == 3
    one = Atoms("H", info=dict(energy_eV=-3.5))          # as the bands of srxnkit have it
    write(folder / "own.extxyz", [one, Atoms("H", info=dict(energy_eV="low")), Atoms("H")])
    assert load_structure_payload(folder / "own.extxyz")["energies_eV"] == [-3.5, None, None]
    with pytest.raises(ValueError, match="no frame 3"):
        load_structure_payload(folder / "band.extxyz", 3)


def test_a_file_comes_back_as_it_was_saved(folder):
    path = folder / "one.extxyz"
    payload = load_structure_payload(path)
    for edit in (dict(action="delete_atoms", indices=[2, 9]),
                 dict(action="add_atom", symbol="N", position_A=[1, 2, 18], role="coreactant"),
                 dict(action="move_atoms", role="inhibitor", delta_A=[0, 0, 0.25])):
        payload = edit_payload(payload, edit)
    atoms, roles = atoms_from_payload(payload)
    assert save_structure(path, 0, atoms, roles, folder / "new.extxyz") == folder / "new.extxyz"
    back, before = read(folder / "new.extxyz"), surface()
    kept = [i for i in range(17) if i not in (2, 9)]
    assert back.get_chemical_symbols() == atoms.get_chemical_symbols()
    assert np.allclose(back.positions, atoms.positions, atol=1e-7)
    assert np.allclose(back.cell[:], before.cell[:]) and (back.pbc == before.pbc).all()
    assert read_roles(back) == roles
    # what the page was never sent
    assert np.allclose(back.get_initial_charges(), [*before.get_initial_charges()[kept], 0])
    assert back.constraints[0].index.tolist() == [0, 1, 2]
    assert back.info["label"] == "start" and ORIGIN not in back.arrays
    assert back.calc is None                             # the energy was of other atoms
    assert not list(folder.glob(".*"))


def test_new_roles_keep_the_energy_and_all_or_none_are_kept(folder):
    path = folder / "one.extxyz"
    payload = load_structure_payload(path)
    atoms, roles = atoms_from_payload(edit_payload(
        payload, dict(action="assign_role", indices=[8, 9], role="spectator")))
    save_structure(path, 0, atoms, roles)
    back = read(path)
    assert back.get_potential_energy() == -1.5
    assert read_roles(back) == roles
    atoms, roles = atoms_from_payload(edit_payload(
        payload, dict(action="assign_role", indices=[8], role=UNASSIGNED)))
    with pytest.raises(ValueError, match="1 atoms have no role"):
        save_structure(path, 0, atoms, roles)
    save_structure(path, 0, atoms, None)
    assert read_roles(read(path)) is None


@pytest.mark.parametrize("frame", [0, 1, 2])
def test_the_other_frames_stay_letter_by_letter(folder, frame):
    path = folder / "band.extxyz"
    lines = path.read_text().splitlines()
    payload = edit_payload(load_structure_payload(path, frame),
                           dict(action="delete_atoms", indices=[9]))
    save_structure(path, frame, *atoms_from_payload(payload))
    now = path.read_text().splitlines()
    assert now[:19 * frame] == lines[:19 * frame]
    assert now[19 * frame + 18:] == lines[19 * (frame + 1):]
    assert [len(a) for a in read(path, ":")] == [17 - (k == frame) for k in range(3)]
    assert len(load_structure_payload(path, frame)["symbols"]) == 16


def test_a_cif_is_shown_and_saved_as_extxyz_only(tmp_path):
    crystal = fcc111("Cu", (1, 1, 3), vacuum=5.0, periodic=True)
    write(tmp_path / "a.cif", crystal)
    shown = load_structure_payload(tmp_path / "a.cif")
    atoms, roles = atoms_from_payload(shown)
    with pytest.raises(ValueError, match="only an .extxyz"):
        save_structure(tmp_path / "a.cif", 0, atoms, roles)
    save_structure(tmp_path / "a.cif", 0, atoms, roles, tmp_path / "a.extxyz")
    assert len(read(tmp_path / "a.extxyz")) == 3


def test_a_save_that_does_not_fit_the_file_is_refused(folder):
    path = folder / "one.extxyz"
    before, payload = path.read_bytes(), load_structure_payload(path)
    for change in (dict(origin=[0] * 17), dict(symbols=["H"] * 17),
                   dict(origin=[*range(16), 40])):
        atoms, roles = atoms_from_payload({**payload, **change})
        with pytest.raises(ValueError, match="no edit of the frame"):
            save_structure(path, 0, atoms, roles)
    assert path.read_bytes() == before


# ---- the server ------------------------------------------------------------------------

class Browser:
    """Requests to one server; ``(status, headers, body)``, JSON read."""

    def __init__(self, server):
        self.port = server.server_port

    def __call__(self, path, body=None, headers=(), method=None):
        line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        sent = {} if body is None else {"Content-Type": "application/json"}
        data = body if body is None or isinstance(body, (str, bytes)) else json.dumps(body)
        line.request(method or ("GET" if body is None else "POST"), path, data,
                     {**sent, **dict(headers)})
        reply = line.getresponse()
        text = reply.read()
        line.close()
        kind = reply.headers.get("Content-Type", "")
        return reply.status, reply.headers, json.loads(text) if "json" in kind else text


@pytest.fixture
def serve():
    running = []

    def start(root, **options):
        server = studio.StudioServer(root, **options)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        running.append((server, thread))
        return Browser(server)

    yield start
    for server, thread in running:
        server.shutdown()
        server.server_close()
        thread.join(10)


def test_a_session_from_the_page_to_a_saved_file(folder, serve):
    ask = serve(folder)
    status, headers, page = ask("/")
    assert status == 200 and b"<canvas" in page
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    status, _, files = ask("/api/workspace")
    assert {(s["path"], s["n_frames"]) for s in files["structures"]} == {
        ("one.extxyz", 1), ("band.extxyz", 3), ("result/structures/slab.extxyz", 1)}
    assert [(b["path"], b["name"], b["status"], b["problems"]) for b in files["bundles"]] == [
        ("result", "sites", "WARN", ["a.b"])]
    _, _, shown = ask("/api/structure?path=band.extxyz&frame=1")
    assert shown["path"] == "band.extxyz" and shown["frame"] == 1
    status, _, edited = ask("/api/structure/edit", dict(structure=shown, edit=dict(
        action="add_atom", symbol="H", relative_to=9, offset_A=[0.3, 0, 0],
        role="reactive_group")))
    assert status == 200 and len(edited["symbols"]) == 18 and edited["contacts"]
    save = dict(path="band.extxyz", frame=1, version=shown["version"], structure=edited)
    status, _, saved = ask("/api/structure/save", {**save, "save_as": "result/new.extxyz"})
    assert status == 200 and saved["path"] == "result/new.extxyz"
    assert [len(a) for a in read(folder / "result/new.extxyz", ":")] == [17, 18, 17]
    assert ask("/api/structure/save", {**save, "save_as": "result/new.extxyz"})[0] == 409
    assert ask("/api/structure/save", {**save, "save_as": "result/new.extxyz",
                                       "overwrite": True})[0] == 200
    assert ask("/api/structure/save", save)[0] == 200
    status, _, said = ask("/api/structure/save", save)            # it is another file by now
    assert status == 409 and "has changed" in said["error"]


def test_a_result_folder_and_its_pictures(folder, serve):
    ask = serve(folder)
    _, _, found = ask("/api/bundle?path=result")
    assert found["results"]["barrier_eV"] is None                 # was NaN, which JSON has not
    assert found["table"] == dict(columns=["a", "b"], rows=[["1", "2"], ["3", "4"]],
                                  truncated=False)
    assert found["figures"] == ["result/figures/f.svg"]
    assert found["structures"] == ["result/structures/slab.extxyz"]
    status, headers, _ = ask("/api/file?path=result/figures/f.svg")
    assert status == 200 and headers["Content-Type"] == "image/svg+xml"
    assert "sandbox" in headers["Content-Security-Policy"]        # its script does not run
    assert ask("/api/file?path=result/manifest.json")[0] == 400
    assert ask("/api/file?path=result/figures/none.png")[0] == 404
    assert ask("/api/bundle?path=.")[0] == 404
    assert ask("/api/nothing")[0] == 404


OUTSIDE = ["../outside.extxyz", "result/../../outside.extxyz", "..\\outside.extxyz",
           "/etc/x.extxyz", "\\\\host\\share\\x.extxyz", "//host/share/x.extxyz"]


@pytest.mark.parametrize("path", [*OUTSIDE, pytest.param("C:/x.extxyz", marks=pytest.mark.skipif(
    os.name != "nt", reason="a drive"))])
def test_nothing_outside_the_folder_is_read_or_written(folder, serve, path):
    from urllib.parse import quote
    ask = serve(folder)
    shown = load_structure_payload(folder / "one.extxyz")
    outside = (folder.parent / "outside.extxyz").read_bytes()
    for service in ("structure", "bundle", "file"):
        assert ask(f"/api/{service}?path={quote(path)}")[0] == 403
    assert ask("/api/structure/edit", dict(path=path, edit=dict(action="infer_roles")))[0] == 403
    assert ask("/api/structure/save", dict(path=path, structure=shown))[0] == 403
    assert ask("/api/structure/save", dict(path="one.extxyz", structure=shown, save_as=path,
                                           overwrite=True))[0] == 403
    assert (folder.parent / "outside.extxyz").read_bytes() == outside


def test_a_link_out_of_the_folder_is_not_followed(folder, serve):
    try:
        (folder / "link.extxyz").symlink_to(folder.parent / "outside.extxyz")
        (folder / "up").symlink_to(folder.parent, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")
    ask = serve(folder)
    assert ask("/api/structure?path=link.extxyz")[0] == 403
    assert ask("/api/structure?path=up/outside.extxyz")[0] == 403
    assert not [s for s in ask("/api/workspace")[2]["structures"]
                if s["path"].startswith(("link", "up"))]


@pytest.mark.skipif(os.name != "nt", reason="junctions are of Windows")
def test_a_junction_out_of_the_folder_is_not_followed(folder, serve):
    import _winapi
    _winapi.CreateJunction(str(folder.parent), str(folder / "up"))
    try:
        ask = serve(folder)
        assert ask("/api/structure?path=up/outside.extxyz")[0] == 403
        assert not [s for s in ask("/api/workspace")[2]["structures"]
                    if s["path"].startswith("up")]
    finally:
        os.rmdir(folder / "up")                          # the junction, not what it leads to


def test_another_site_cannot_use_the_server(folder, serve):
    ask = serve(folder)
    here = f"127.0.0.1:{ask.port}"
    body = dict(path="one.extxyz", edit=dict(action="infer_roles"))
    assert ask("/api/structure/edit", body, {"Origin": f"http://{here}"})[0] == 200
    assert ask("/api/structure/edit", body, {"Origin": "http://evil.example"})[0] == 403
    assert ask("/api/structure/edit", json.dumps(body), {"Content-Type": "text/plain"})[0] == 415
    # a name of another site that was made to lead here
    assert ask("/api/workspace", headers={"Host": f"evil.example:{ask.port}"})[0] == 403
    # through ssh the port is another one
    assert ask("/api/workspace", headers={"Host": "localhost:9999"})[0] == 200


def test_requests_that_make_no_sense_get_an_answer(folder, serve):
    ask = serve(folder)
    shown = load_structure_payload(folder / "one.extxyz")
    (folder / "broken.extxyz").write_text("3\nnothing\nH 0 0\n")
    assert ask("/api/structure?path=broken.extxyz")[0] == 400
    assert ask("/api/structure?path=one.extxyz&frame=-1")[0] == 400
    assert ask("/api/structure?path=none.extxyz")[0] == 404
    for body in ("{", "[]", "{}", dict(structure=shown), dict(structure=[], edit={}),
                 dict(structure=dict(symbols=[["H"]]), edit=dict(action="infer_roles")),
                 dict(structure={**shown, "positions_A": [[1]]}, edit=dict(action="infer_roles"))):
        status, _, said = ask("/api/structure/edit", body)
        assert status == 400 and said["error"]
    save = dict(path="one.extxyz", structure=shown)
    assert ask("/api/structure/save", {**save, "save_as": "one.txt"})[0] == 400
    assert ask("/api/structure/save", {**save, "save_as": "none/one.extxyz"})[0] == 400
    assert ask("/api/structure/save", dict(path="one.extxyz"))[0] == 400


def test_with_a_token_only_who_has_the_address_comes_in(folder, serve):
    ask = serve(folder, token="secret")
    assert ask("/")[0] == ask("/api/workspace")[0] == ask("/?token=wrong")[0] == 403
    status, headers, _ = ask("/?token=secret")
    assert status == 303 and headers["Location"] == "/" and "HttpOnly" in headers["Set-Cookie"]
    cookie = {"Cookie": headers["Set-Cookie"].split(";")[0]}
    assert ask("/", headers=cookie)[0] == ask("/api/workspace", headers=cookie)[0] == 200


def test_the_command_line(folder, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(studio.webbrowser, "open", opened.append)

    def ended(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(studio.StudioServer, "serve_forever", ended)
    assert studio.main([str(folder), "--port", "0", "--no-browser"]) == 0
    assert not opened and "http://127.0.0.1:" in capsys.readouterr().out
    assert studio.main([str(folder), "--port", "0", "--token"]) == 0
    assert "?token=" in opened[0]
    with pytest.raises(SystemExit):
        studio.main([str(folder / "none"), "--port", "0"])


# ---- the page --------------------------------------------------------------------------

def test_the_page_loads_nothing_from_elsewhere():
    page = studio.PAGE.read_text(encoding="utf-8")
    assert "http://" not in page and "https://" not in page
    assert not re.search(r"<script[^>]*\ssrc|@import|url\(|\bimport\s*\(", page)
    assert re.findall(r"<link[^>]*>", page) == ['<link rel="icon" href="data:,">']
    assert "innerHTML" not in page                       # what files say stays text


def test_the_page_knows_every_role_and_every_element_it_asks_for():
    page = studio.PAGE.read_text(encoding="utf-8")
    table = page.split("const ROLES = {")[1].split("}")[0]
    assert re.findall(r"(\w+): \"#", table) == [str(r) for r in AtomRole]
    used = set(re.findall(r"\$\(\"(\w+)\"\)", page))
    assert used <= set(re.findall(r"\sid=\"(\w+)\"", page))


def test_the_page_is_installed_with_the_package():
    text = (Path(studio.__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    wheel = text.split("[tool.hatch.build.targets.wheel]")[1].split("\n[")[0]
    assert 'packages = ["srxnkit"]' in wheel and studio.PAGE.is_file()
    assert 'srxnkit-studio = "srxnkit.studio.server:main"' in text
