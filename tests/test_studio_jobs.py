"""Workflows: what is allowed in one, a run without a browser, and runs over HTTP."""

from __future__ import annotations

import csv
import http.client
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from ase import Atoms
from ase.build import fcc100
from ase.constraints import FixAtoms
from ase.io import read, write
from every_case import every

from srxnkit.atoms.mlip import BACKENDS
from srxnkit.export.msdep_handoff import CHANNELS, MECHANISMS, validate_handoff
from srxnkit.studio import jobs as studio_jobs
from srxnkit.studio import runner as studio_runner
from srxnkit.studio import server as studio
from srxnkit.studio import tasks as studio_tasks
from srxnkit.studio.edits import RequestError
from srxnkit.studio.workflow import (
    CALCULATORS,
    TASKS,
    task_catalog,
    validated_workflow,
)
from srxnkit.validation.provenance import library_state

SLAB = ("generate_slabs", dict(element="Cu", crystal="fcc", a_A=3.6, miller=[1, 0, 0],
                               min_thickness_A=3.5, repeat=[2, 2], fixed_layers=2))


def workflow(*steps, out_dir="runs/made", **more):
    return dict(dict(schema_version="srxnkit.workflow.v1", name="Cu(100), Å", out_dir=out_dir,
                     steps=[dict(task=t, parameters=dict(p)) for t, p in steps]), **more)


@pytest.fixture
def root(tmp_path):
    """A folder with an O atom in two neighboring hollows of Cu(100); a file beside it."""
    folder = tmp_path / "root"
    folder.mkdir()
    slab = fcc100("Cu", (2, 2, 2), a=3.6, vacuum=7.0)
    slab.info = {}
    slab.set_constraint(FixAtoms(range(4)))
    for name, x in (("o1", 1.27), ("o2", 3.82)):
        write(folder / f"{name}.extxyz", slab + Atoms("O", [(x, 1.27, slab.positions[:, 2].max() + 1)]))
    write(tmp_path / "outside.extxyz", slab)
    return folder


@pytest.fixture
def serve():
    """``start(root, **options)`` gives ``ask(path, body=None)``, a client of its server."""
    servers = []

    def start(folder, **options):
        server = studio.StudioServer(folder, **options)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def ask(path, body=None):
            line = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            text = None if body is None else json.dumps(body)
            line.request("GET" if body is None else "POST", path, text,
                         {"Content-Type": "application/json"})
            reply = line.getresponse()
            status, answer = reply.status, json.loads(reply.read())
            line.close()
            return status, answer
        ask.jobs = server.jobs
        return ask
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def until(ask, job_id, wanted, seconds=60):
    """The job once ``wanted`` of it is true, with the whole log."""
    log, offset, end = "", 0, time.monotonic() + seconds
    while time.monotonic() < end:
        status, job = ask(f"/api/jobs/{job_id}?offset={offset}")
        assert status == 200
        log, offset = log + job["log"], job["offset"]
        if wanted(job) and not job["more"]:
            return dict(job, log=log)
        time.sleep(0.05)
    raise AssertionError(f"still {job['status']} after {seconds} s:\n{log}")


@every("change, message", [
    (dict(schema_version="v2"), "schema_version"),
    (dict(command="dir"), "has no command"),
    (dict(steps=[]), "1 to 50 steps"),
    (dict(steps=[dict(task="os.system", parameters={})]), "no task"),
    (dict(steps=[dict(task=["x"], parameters={})]), "no task"),
    (dict(out_dir="runs/CON"), "no name for a folder"),
    (dict(out_dir="runs/.hidden"), "no name for a folder"),
    (dict(out_dir="runs\\made"), "write paths with /"),
    (dict(out_dir="."), "no name for a folder"),
])
def test_a_workflow_that_is_none(change, message):
    with pytest.raises((ValueError, RequestError), match=message):
        validated_workflow(workflow(SLAB, **change), Path.cwd())


def _relax(**given):
    return "relax_structures", dict(dict(structures="$step.0.slab"), **given)


@every("step, message", [
    ((SLAB[0], dict(SLAB[1], a_A="3.6")), "a_A: '3.6' is no number"),
    ((SLAB[0], dict(SLAB[1], a_A=10**400)), "a_A"),
    ((SLAB[0], dict(SLAB[1], miller=[0, 0, 0])), "no plane"),
    ((SLAB[0], dict(SLAB[1], miller=[1, 0, True])), "miller"),
    ((SLAB[0], dict(SLAB[1], shell="x")), "no parameter shell"),
    ((SLAB[0], dict(SLAB[1], bulk="$step.0.slab")), "either bulk"),
    (_relax(fmax=0), "above 0"),
    (_relax(fmax=float("nan")), "fmax"),
    (_relax(structures="$step.1.relaxed"), "only steps before"),
    (_relax(structures="$step.0.band"), "makes slab, slabs"),
    (_relax(structures="$molecule.CO"), "no structure"),
    (_relax(structures="none.extxyz"), "there is no none.extxyz"),
    (_relax(structures="run.py"), "not a"),
    # a calculator is a name: no module to import, no file of weights to unpickle
    (_relax(calculator="os:system"), "no calculator"),
    (_relax(calculator="mace:../weights.model"), "not of the form"),
    (_relax(calculator="mace:weights.model"), "not a file"),
    (_relax(calculator="sevennet:C:weights"), "not a file"),
    (("export_handoff", {}), "no path and no network"),
])
def test_a_step_that_is_refused(step, message):
    with pytest.raises(ValueError, match=message):
        validated_workflow(workflow(SLAB, step), Path.cwd())


def test_the_catalog_says_what_the_library_takes():
    # a diffusion step needs the two sites, which a path of a workflow does not know
    assert {*TASKS["export_handoff"]["parameters"]["channel"]["enum"], "diffusion"} == {*CHANNELS}
    assert tuple(TASKS["export_handoff"]["parameters"]["mechanism_tag"]["enum"]) == MECHANISMS
    assert set(CALCULATORS) == set(BACKENDS)
    catalog = json.loads(json.dumps(task_catalog(), allow_nan=False))
    for task in catalog["tasks"]:
        names = set(task["schema"]["properties"])
        assert set(task["main"]) | set(task["schema"]["required"]) <= names, task["name"]


def test_steps_run_one_after_another_and_again(root, capsys, monkeypatch):
    monkeypatch.chdir(root.parent)                       # the file says where its root is
    steps = [SLAB,
             ("surface_sites_and_sterics", dict(structure="$step.0.slab", buried_volume=True)),
             ("place_adsorbates", dict(slab="$step.0.slab", molecule="$molecule.O",
                                       site_kinds=["hollow", "bridge"])),
             ("relax_structures", dict(structures="$step.2.candidates", calculator="emt")),
             ("minimum_energy_path", dict(initial="o1.extxyz", final="o2.extxyz[0]",
                                          calculator="emt", n_images=3)),
             ("export_handoff", dict(system="O on Cu(100)"))]
    assert studio_runner.run_workflow(workflow(*steps), root)
    out = root / "runs/made"
    results = json.loads((out / "data/results.json").read_text(encoding="utf-8"))
    slabs, sites, placed, relaxed, path, _ = results["steps"]
    assert slabs["terminations"][0]["symmetric"]
    assert [(s["kind"], s["multiplicity"]) for s in sites["distinct_sites"]] == [
        ("top", 4), ("bridge", 8), ("hollow", 4)]
    assert placed["arrangements"] == 12
    assert relaxed["distinct"] == 1                       # the bridge slides into the hollow
    assert 0.05 < path["barrier_eV"] < 0.5 and path["imaginary_modes"] == 1
    assert path["joins_both_ends"] and results["trusted"]
    handoff = json.loads((out / "data/handoff.json").read_text(encoding="utf-8"))
    assert not validate_handoff(handoff) and handoff["steps"][0]["verdict"]["converged"]
    assert len(read(out / "structures/step4_band.extxyz", ":")) == 5

    text = (out / "workflow.json").read_text(encoding="utf-8")
    assert "\\" not in text and json.loads(text)["steps"][0]["parameters"]["vacuum_A"] == 14.0
    with (out / "data/table.csv").open(encoding="utf-8", newline="") as file:
        assert {row["task"] for row in csv.DictReader(file)} == {t for t, _ in steps}
    shown = studio.read_bundle(root, "runs/made")
    assert shown["manifest"]["name"] == "Cu(100), Å" and shown["status"] == "TRUSTED"
    assert shown["manifest"]["srxnkit"] == library_state()
    assert set(shown["manifest"]["files"]) == {
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    } - {"workflow.json", "job_status.json", "run.log"}
    assert "[6/6]" in (out / "run.log").read_text(encoding="utf-8")

    # its own copy runs again: it replaces what it made and leaves the rest
    (out / "note.txt").write_text("mine")
    write_short = dict(json.loads(text), steps=json.loads(text)["steps"][:1])
    (out / "workflow.json").write_text(json.dumps(write_short), encoding="utf-8")
    assert studio_runner.main([str(out / "workflow.json")]) == 0
    assert sorted(p.name for p in (out / "structures").iterdir()) == [
        "step0_slab.extxyz", "step0_slabs.extxyz"]
    assert (out / "note.txt").read_text() == "mine"
    assert "1 steps in" in capsys.readouterr().out


def test_the_lowest_structure_has_to_be_a_minimum(root, monkeypatch):
    rows = [dict(index=k, energy_eV=e, converged=k > 0, minimum=None, same_as=None,
                 atoms=read(root / "o1.extxyz")) for k, e in enumerate((0.0, 1.0))]
    monkeypatch.setattr(studio_tasks, "_relaxed_each", lambda *_: rows)
    out, step = root / "runs/made", _relax(structures="o1.extxyz")
    for lowest, severity in ((0.0, "FAIL"), (2.0, "WARN")):
        rows[0]["energy_eV"] = lowest
        assert studio_runner.run_workflow(workflow(step), root)
        said, = json.loads((out / "data/results.json").read_text(encoding="utf-8"))["verdicts"]
        assert (said["id"], said["severity"]) == ("relaxation.minima", severity)
        assert studio.read_bundle(root, "runs/made")["status"] == severity


def test_a_run_that_checked_nothing_did_not_pass(root, monkeypatch):
    monkeypatch.setitem(studio_tasks.RUNS, "relax_structures", lambda *_: {})
    assert studio_runner.run_workflow(workflow(_relax(structures="o1.extxyz")), root)
    shown = studio.read_bundle(root, "runs/made")
    assert shown["manifest"]["trusted"] is False and shown["status"] == "UNKNOWN"
    assert "nothing was checked" in (root / "runs/made/run.log").read_text(encoding="utf-8")


def test_a_step_that_fails_keeps_those_before_it(root, capsys):
    file = root / "w.json"
    file.write_text(json.dumps(workflow(SLAB, _relax(structures="o1.extxyz[7]"))))
    assert studio_runner.main([str(file), "--root", str(root)]) == 1
    status = studio_runner.read_status(root / "runs/made")
    assert status["status"] == "FAILED" and "the first is [0]" in status["error"]
    shown = studio.read_bundle(root, "runs/made")
    assert shown["status"] == "FAIL" and len(shown["results"]["steps"]) == 1
    file.write_text(json.dumps(workflow(SLAB, out_dir="../x")))
    assert studio_runner.main([str(file), "--root", str(root)]) == 2
    (root / "mine").mkdir()
    (root / "mine/notes.txt").write_text("mine")
    file.write_text(json.dumps(workflow(SLAB, out_dir="mine")))
    assert studio_runner.main([str(file), "--root", str(root)]) == 2
    assert os.listdir(root / "mine") == ["notes.txt"]
    capsys.readouterr()


def test_nothing_is_started_that_is_not_allowed(root, serve, monkeypatch):
    def started(*args, **options):
        raise AssertionError("a program was started")
    monkeypatch.setattr(subprocess, "Popen", started)
    before = sorted(root.rglob("*"))
    ask = serve(root)
    out = str(root.parent / "outside.extxyz")
    for status, step in [(400, ("run_shell", {})), (403, _relax(structures="../outside.extxyz")),
                         (403, _relax(structures=out)), (400, _relax(calculator="os:system"))]:
        said, answer = ask("/api/jobs", dict(workflow=workflow(SLAB, step)))
        assert said == status, answer
    assert ask("/api/jobs", dict(workflow=workflow(SLAB, out_dir="../x")))[0] == 403
    assert ask("/api/jobs", dict(workflow=workflow(SLAB), command="dir"))[0] == 400
    assert ask("/api/jobs/0123")[0] == 404
    assert ask("/api/jobs/0123/cancel", {})[0] == 404

    ask = serve(root, read_only=True)
    assert ask("/api/tasks/catalog")[1]["read_only"]
    for path, body in [("/api/jobs", dict(workflow=workflow(SLAB))), ("/api/jobs/0123/cancel", {}),
                       ("/api/structure/save", dict(path="o1.extxyz"))]:
        assert ask(path, body)[0] == 403, path
    assert sorted(root.rglob("*")) == before


def _runs(pid):
    """Whether a program with this number runs."""
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                                text=True, errors="replace", check=False).stdout
        return str(pid) in listed
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z" \
        if Path("/proc").is_dir() else True


def test_runs_in_the_background_one_at_a_time(root, serve):
    ask = serve(root)
    # never done: no force is that small, and two worker processes try
    endless = workflow(SLAB, ("place_adsorbates", dict(slab="$step.0.slab", molecule="$molecule.H2",
                                                      mode="dissociated")),
                       _relax(structures="$step.1.candidates", fmax=1e-300, max_steps=100000,
                              n_workers=2), out_dir="runs/endless")
    status, long = ask("/api/jobs", dict(workflow=endless))
    assert status == 201 and long["status"] == "RUNNING"
    assert ask("/api/jobs", dict(workflow=endless))[0] == 409       # nothing is overwritten
    waits, dropped = (ask("/api/jobs", dict(workflow=workflow(SLAB, out_dir=f"runs/{n}")))[1]
                      for n in ("waits", "dropped"))
    assert waits["status"] == dropped["status"] == "QUEUED"
    assert ask(f"/api/jobs/{dropped['job_id']}/cancel", {})[1]["status"] == "CANCELLED"

    job = until(ask, long["job_id"], lambda j: "relaxing" in j["log"])
    assert (job["current_step"], job["total_steps"]) == (3, 3) and "Cu" not in job["status"]
    process = ask.jobs._jobs[long["job_id"]].programs.process
    assert _runs(process.pid)
    status, ended = ask(f"/api/jobs/{long['job_id']}/cancel", {})
    assert status == 200 and ended["status"] == "CANCELLED" and not _runs(process.pid)
    assert studio_runner.read_status(root / "runs/endless")["status"] == "CANCELLED"
    shutil.rmtree(root / "runs/endless")                 # no program has a file of it open

    job = until(ask, waits["job_id"], lambda j: j["status"] in studio_jobs.FINAL)
    assert job["status"] == "SUCCEEDED" and job["has_result"], job["log"]
    assert job["log"] == (root / "runs/waits/run.log").read_text(encoding="utf-8")
    assert [j["status"] for j in ask("/api/jobs")[1]["jobs"]] == [
        "CANCELLED", "SUCCEEDED", "CANCELLED"]
    # half a letter at the end of what there is waits for the rest
    (root / "runs/waits/run.log").write_bytes("aÅ".encode()[:2])
    assert ask(f"/api/jobs/{waits['job_id']}")[1]["log"] == "a"


def test_the_end_of_the_server_is_the_end_of_its_runs(root):
    jobs = studio_jobs.JobManager(root)
    first = jobs.submit(workflow(SLAB))
    second = jobs.submit(workflow(SLAB, out_dir="runs/second"))
    process = jobs._jobs[first["job_id"]].programs.process
    jobs.shutdown()
    assert not _runs(process.pid)
    assert {jobs.job(j["job_id"])["status"] for j in (first, second)} == {"CANCELLED"}
    with pytest.raises(RequestError):
        jobs.submit(workflow(SLAB, out_dir="runs/third"))


@every("when, ends_as", [("by the cancelling", "CANCELLED"), ("before it", "FAILED")])
def test_a_run_that_failed_by_being_cancelled_was_cancelled(tmp_path, monkeypatch, when, ends_as):
    """The end of its worker processes reaches a run as an error, at times before its own."""
    jobs = studio_jobs.JobManager(tmp_path)
    job = jobs._jobs[jobs.submit(workflow(SLAB, out_dir=f"runs/{ends_as}"))["job_id"]]
    said = dict(status="FAILED", error="a worker process ended", current_step=1)

    def read_status(out):
        return dict(said) if job.cancelled or when == "before it" else dict(status="RUNNING")

    monkeypatch.setattr(studio_jobs, "read_status", read_status)
    record = jobs.cancel(job.job_id)
    assert record["status"] == ends_as and record["current_step"] == 1
    assert record["error"] == (None if ends_as == "CANCELLED" else said["error"])
    if ends_as == "CANCELLED":
        written = studio_runner.read_status(job.out)
        assert written["status"] == "CANCELLED" and written["error"] is None
