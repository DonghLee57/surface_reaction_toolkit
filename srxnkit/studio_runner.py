"""A workflow run from beginning to end, without a browser.

    python -m srxnkit.studio_runner workflow.json [--root folder]

The steps (:mod:`srxnkit.studio_workflow`) run in order, on Windows and Linux alike, and the
folder ``out_dir`` of the workflow then holds a result that ``python -m srxnkit.studio``
shows::

    manifest.json            what ran, with which calculators, whether it can be trusted
    workflow.json            the workflow with every default filled in: run it again with this
    run.log                  a line for each thing done, with the time
    job_status.json          QUEUED, RUNNING, SUCCEEDED, FAILED or CANCELLED, and the step
    data/results.json        what each step found, and every verdict
    data/table.csv           the main numbers
    structures/*.extxyz      ``step0_slab.extxyz`` is ``$step.0.slab``

``--root`` is the folder the paths of the workflow start from.  Without it, a workflow that
lies in its own ``out_dir`` says where that is; for any other it is the folder you are in.
Running a workflow again replaces the files of the run before, and no others.

The exit code is 0 when every step ran (``trusted`` in ``manifest.json`` says whether to
believe it), 1 when one failed, 2 when the workflow is refused, 130 when it was stopped.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import platform
import signal
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .studio_ops import RequestError, path_below, read_frames, replace_text
from .studio_workflow import split_frame, validated_workflow
from .validation.provenance import library_state
from .validation.verdicts import GuardReport, Severity, Verdict

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["JOB_SCHEMA", "LOG_FILE", "STATUS_FILE", "WORKFLOW_FILE", "WorkflowRun", "main",
           "read_status", "root_of", "run_workflow", "workflow_text", "write_status"]

JOB_SCHEMA = "srxnkit.job.v1"
WORKFLOW_FILE, STATUS_FILE, LOG_FILE = "workflow.json", "job_status.json", "run.log"


def _plain(value: Any) -> Any:
    """``value`` as JSON has it; a number that is not finite becomes ``None``."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)


def _json(value: Any) -> str:
    return json.dumps(_plain(value), indent=1, allow_nan=False, ensure_ascii=False) + "\n"


def workflow_text(workflow: Mapping) -> str:
    """``workflow`` as it is written into ``workflow.json``."""
    return _json(workflow)


def write_status(out: Path, record: Mapping) -> None:
    """Replace ``job_status.json`` in one step, waiting out a reader that has it open."""
    replace_text(out / STATUS_FILE, _json(dict(record, schema_version=JOB_SCHEMA)))


def read_status(out: Path) -> dict:
    """The record in ``job_status.json``; empty when there is none of a workflow."""
    try:
        found = json.loads((out / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) and found.get("schema_version") == JOB_SCHEMA else {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _forget_the_last_run(out: Path) -> None:
    """Delete the files that the last run here says it wrote.  A folder with something else
    in it, and no such run, is refused."""
    if not out.is_dir():
        return
    there = {p.name for p in out.iterdir()} - {WORKFLOW_FILE}
    last = read_status(out)
    if there and not last:
        raise ValueError(f"{out.name} holds other files: give another out_dir")
    folder = out.resolve()
    for listed in last.get("files", []):
        file = (folder / str(listed)).resolve()
        if folder in file.parents and file.is_file():
            file.unlink()


class WorkflowRun:
    """One run of a checked ``workflow`` below ``root``: what a step is given to read and
    write with (:class:`srxnkit.studio_files.StepFiles`), and what is left at the end."""

    def __init__(self, workflow: dict, root: Path, line: Callable[[str], None]):
        self.workflow, self.root, self._line = workflow, root.resolve(), line
        self.out = path_below(root, workflow["out_dir"])
        self.report = GuardReport(workflow["name"])
        self.potentials: list = []
        self.kept: dict = {}
        self.step = 0
        self._files: list = []
        self._made: dict = {}
        self._table: list = []
        self._began = time.monotonic()
        self._status: dict = dict(
            name=workflow["name"], status="RUNNING", current_step=0,
            total_steps=len(workflow["steps"]), current_task=None, out_dir=workflow["out_dir"],
            started=_now(), finished=None, error=None)

    # ---- for the steps

    def say(self, text: str) -> None:
        """A line of the log, with the time and the step."""
        self._line(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S} "
                   f"[{self._status['current_step']}/{self._status['total_steps']}] {text}")

    def structures(self, value: str) -> list:
        """Every frame of what ``value`` names, or the one it asks for."""
        name, frame = split_frame(value)
        if name.startswith("$molecule."):
            from ase.build import molecule
            frames = [molecule(name.partition(".")[2])]
        elif name.startswith("$step."):
            _, k, output = name.split(".")
            if (int(k), output) not in self._made:
                raise ValueError(f"{value}: that step found none")
            frames = read_frames(self.out / self._made[int(k), output])
        else:
            frames = read_frames(path_below(self.root, name))
        if frame is None:
            return frames
        if frame >= len(frames):
            raise ValueError(f"{value}: there are {len(frames)} frames, the first is [0]")
        return [frames[frame]]

    def structure(self, value: str) -> Atoms:
        """The structure ``value`` names; the first of several."""
        return self.structures(value)[0]

    def _path(self, relative: str) -> Path:
        """Where a file of the results goes; it is then in the lists."""
        if relative not in self._files:
            self._files.append(relative)
            self._save_status()                 # before it is there, so none is left behind
        path = self.out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def output(self, name: str, atoms: Atoms | list) -> str:
        """Write a structure, or the frames of a list, for the steps after; its path below
        the folder of the results."""
        from ase.io import write
        frames = []
        for one in atoms if isinstance(atoms, list) else [atoms]:
            frame = one.copy()                                # and without its calculator
            frame.info = {k: v for k, v in frame.info.items()
                          if isinstance(v, (str, int, float, bool, np.generic))}
            frames.append(frame)
        relative = f"structures/step{self.step}_{name}.extxyz"
        text = io.StringIO()
        write(text, frames, format="extxyz")
        replace_text(self._path(relative), text.getvalue())
        self._made[self.step, name] = relative
        return relative

    def rows(self, rows: Sequence[Mapping]) -> None:
        """Rows of the main table."""
        task = self.workflow["steps"][self.step]["task"]
        self._table += [dict(step=self.step, task=task, **row) for row in rows]

    def data(self, name: str) -> Path:
        """Where the data file ``name`` goes."""
        return self._path(f"data/{name}")

    # ---- the run

    def _save_status(self, **changed: Any) -> None:
        self._status.update(changed)
        write_status(self.out, dict(self._status, files=self._files,
                                    elapsed_s=round(time.monotonic() - self._began, 1)))

    def _save_results(self, steps: list) -> None:
        replace_text(self.data("results.json"), _json(dict(
            workflow=self.workflow["name"], steps=steps, trusted=self.report.trusted,
            verdicts=[v.to_dict() for v in self.report.verdicts])))
        columns = list(dict.fromkeys(name for row in self._table for name in row))
        text = io.StringIO()
        writer = csv.DictWriter(text, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_plain(self._table))
        replace_text(self.data("table.csv"), text.getvalue())

    def _save_manifest(self) -> None:
        from .numerics import accel_available
        replace_text(self._path("manifest.json"), _json(dict(
            name=self.workflow["name"], workflow=WORKFLOW_FILE, srxnkit=library_state(),
            python=platform.python_version(), system=platform.system(),
            accel_available=accel_available(), potentials=self.potentials,
            started=self._status["started"], finished=_now(), trusted=self.report.trusted,
            n_checks=len(self.report.verdicts), files=sorted(self._files))))

    def _say_verdicts(self, since: int) -> None:
        """Those of a step that are no good news."""
        for v in self.report.verdicts[since:]:
            if not v.ok:
                self.say(f"{v.severity.name} {v.id}: {v.summary}"
                         + (f"; {v.detail}" if v.detail else ""))

    def run(self) -> bool:
        """Every step in order; whether all of them ran.  A step that fails ends the run,
        with the results of those before it kept."""
        from .studio_tasks import RUNS
        done: list = []
        self._save_status()
        try:
            for k, step in enumerate(self.workflow["steps"]):
                self.step, task, began = k, step["task"], time.monotonic()
                self._save_status(current_step=k + 1, current_task=task)
                self.say(f"step {k}: {task}")
                judged = len(self.report.verdicts)
                found = RUNS[task](self, step["parameters"])
                seconds = round(time.monotonic() - began, 2)
                done.append(dict(step=k, task=task, seconds=seconds, structures={
                    name: path for (n, name), path in self._made.items() if n == k}, **found))
                self._save_results(done)
                self._say_verdicts(judged)
                self.say(f"step {k} done in {seconds:.1f} s")
        except KeyboardInterrupt:
            self.say("stopped")
            self._save_status(status="CANCELLED", finished=_now())
            raise
        except Exception as error:  # noqa: BLE001
            self._line(traceback.format_exc().rstrip())
            said = f"step {self.step} ({task}): {error or type(error).__name__}"
            self.report.add(Verdict("workflow.completed", Severity.FAIL, "every step ran",
                                    float(len(done)), f"{len(self.workflow['steps'])} steps", said))
            self._save_results(done)
            self._save_manifest()
            self.say(f"FAILED at {said}")
            self._save_status(status="FAILED", finished=_now(), error=said)
            return False
        self._save_manifest()
        self.say(f"{len(done)} steps in {time.monotonic() - self._began:.1f} s; "
                 + (f"{len(self.report.verdicts)} checks, the worst {self.report.worst.name}"
                    if self.report.checked else "nothing was checked"))
        self._save_status(status="SUCCEEDED", finished=_now(), trusted=self.report.trusted)
        return True


def run_workflow(workflow: Any, root: str | Path, *, stream: Any = None,
                 log_file: bool = True) -> bool:
    """Check ``workflow`` and run it below ``root``; whether every step ran.

    Each line of the log goes to ``stream`` (default: standard output) as it is made, and
    with ``log_file`` to ``run.log`` too.  A workflow that is not allowed is a
    ``ValueError`` or a :class:`~srxnkit.studio_ops.RequestError`, before anything is
    written.
    """
    root = Path(root).resolve()
    checked = validated_workflow(workflow, root)
    out = path_below(root, checked["out_dir"])
    _forget_the_last_run(out)
    out.mkdir(parents=True, exist_ok=True)
    stream = sys.stdout if stream is None else stream
    log = (out / LOG_FILE).open("w", encoding="utf-8", newline="\n") if log_file else None

    def line(text: str) -> None:
        for to in (stream, log):
            if to is not None:
                print(text, file=to, flush=True)
    try:
        replace_text(out / WORKFLOW_FILE, workflow_text(checked))
        return WorkflowRun(checked, root, line).run()
    finally:
        if log is not None:
            log.close()


def root_of(file: Path, workflow: Any) -> Path:
    """The folder the paths of ``workflow`` start from: above ``out_dir`` when ``file`` lies
    in it, else the one you are in."""
    out_dir = workflow.get("out_dir") if isinstance(workflow, dict) else None
    folder = file.resolve().parent
    if isinstance(out_dir, str) and out_dir:
        parts = tuple(out_dir.split("/"))
        if folder.parts[-len(parts):] == parts:
            return Path(*folder.parts[:-len(parts)])
    return Path.cwd()


def main(argv: Sequence[str] | None = None) -> int:
    """The command line; the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m srxnkit.studio_runner", description="Run a workflow of srxnkit.")
    parser.add_argument("workflow", type=Path, help="a workflow.json")
    parser.add_argument("--root", type=Path, help="the folder its paths start from")
    parser.add_argument("--no-log-file", action="store_true",
                        help="write no run.log: standard output goes there already")
    args = parser.parse_args(argv)
    # the names and units in the log are not of every code page of Windows
    for stream in (sys.stdout, sys.stderr):
        with suppress(AttributeError, OSError):
            stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    # the run says which verdicts count; a check says more on the way, such as that the
    # saddle it was given is no minimum
    logging.getLogger("srxnkit.validation").setLevel(logging.CRITICAL)
    with suppress(ValueError):                    # not the main thread: nothing to catch
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
        root = args.root or root_of(args.workflow, workflow)
        return 0 if run_workflow(workflow, root, log_file=not args.no_log_file) else 1
    except (OSError, ValueError, RecursionError, RequestError) as error:
        print(f"refused: {error}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
