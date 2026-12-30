"""Workflows run in the background, for the server of :mod:`srxnkit.studio`.

    JobManager    a queue of workflows below one folder, and what became of each
    Job           one of them

Each run is a program of its own, ``python -m srxnkit.studio_runner``, started without a
shell, so that a long calculation does not hold up the server and can be ended.  Ending one
ends every program it started: on Windows they are in one job object, which the system also
closes when the server itself is killed; elsewhere they are one process group.
"""

from __future__ import annotations

import codecs
import ctypes
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any

from .studio_ops import RequestError, path_below, replace_text
from .studio_runner import (
    LOG_FILE,
    WORKFLOW_FILE,
    read_status,
    workflow_text,
    write_status,
)
from .studio_workflow import validated_workflow

__all__ = ["FINAL", "Job", "JobManager"]

#: the states a job does not leave
FINAL = ("SUCCEEDED", "FAILED", "CANCELLED")
#: seconds a program has to end by itself once asked to, where it can be asked
GRACE_S = 3.0
#: seconds to wait until the system says that every program is gone
GONE_S = 10.0
#: bytes of a log that are sent at a time
LOG_CHUNK = 2**17
#: jobs that wait, and ended jobs that are remembered, at most
MAX_WAITING, MAX_REMEMBERED = 100, 200

_SUSPENDED, _KILL_ON_CLOSE = 0x4, 0x2000                       # names of the Windows API


class _Limits(ctypes.Structure):
    """``JOBOBJECT_EXTENDED_LIMIT_INFORMATION``."""

    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", ctypes.c_uint32),
                ("working_set", ctypes.c_size_t * 2), ("processes", ctypes.c_uint32),
                ("affinity", ctypes.c_size_t), ("classes", ctypes.c_uint32 * 2),
                ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]


class _Accounting(ctypes.Structure):
    """``JOBOBJECT_BASIC_ACCOUNTING_INFORMATION``."""

    _fields_ = [("times", ctypes.c_int64 * 4), ("faults", ctypes.c_uint32),
                ("total", ctypes.c_uint32), ("active", ctypes.c_uint32),
                ("terminated", ctypes.c_uint32)]


class _WindowsGroup:
    """A job object: the programs in it, and all they start, end together."""

    def __init__(self) -> None:
        self._api = ctypes.WinDLL("kernel32", use_last_error=True)
        self._api.CreateJobObjectW.restype = ctypes.c_void_p
        self._handle = ctypes.c_void_p(self._api.CreateJobObjectW(None, None))
        limits = _Limits(flags=_KILL_ON_CLOSE)
        self._made = bool(self._handle.value) and bool(self._api.SetInformationJobObject(
            self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))

    def take(self, process: subprocess.Popen) -> bool:
        """Put a program that has not begun yet in, and let it begin."""
        handle = ctypes.c_void_p(int(process._handle))
        taken = self._made and bool(self._api.AssignProcessToJobObject(self._handle, handle))
        ctypes.WinDLL("ntdll").NtResumeProcess(handle)
        return taken

    def active(self) -> int:
        """How many programs in it still run."""
        found = _Accounting()
        self._api.QueryInformationJobObject(self._handle, 1, ctypes.byref(found),
                                            ctypes.sizeof(found), None)
        return found.active

    def end(self) -> None:
        """End them, and wait until they are gone and their files closed."""
        self._api.TerminateJobObject(self._handle, 1)
        until = time.monotonic() + GONE_S
        while self.active() and time.monotonic() < until:
            time.sleep(0.02)

    def close(self) -> None:
        """Give the job object back."""
        self._api.CloseHandle(self._handle)


class _Programs:
    """A program and every program it starts."""

    def __init__(self, command: list, **options: Any):
        self._lock, self._ended, self._group = threading.Lock(), False, None
        if os.name == "nt":
            self._group = _WindowsGroup()
            self.process = subprocess.Popen(
                command, shell=False, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW | _SUSPENDED, **options)
            if not self._group.take(self.process):
                self._group.close()
                self._group = None
        else:
            self.process = subprocess.Popen(command, shell=False, start_new_session=True,
                                            **options)

    def _signal(self, number: int) -> bool:
        """Send a signal to the process group; whether there is anyone left in it."""
        try:
            os.killpg(self.process.pid, number)
        except (ProcessLookupError, PermissionError):          # macOS: only ended ones left
            return False
        return True

    def end(self) -> None:
        """End all of them, asked first where the system can ask; again does nothing."""
        with self._lock:
            if self._ended:
                return
            self._ended = True
            if os.name != "nt":
                asked = self._signal(signal.SIGTERM)
                until = time.monotonic() + GRACE_S
                while asked and time.monotonic() < until:
                    self.process.poll()                        # or it stays in the group
                    asked = self._signal(0)
                    time.sleep(0.02)
                self._signal(signal.SIGKILL)
            elif self._group is not None:
                self._group.end()
                self._group.close()
            elif self.process.poll() is None:                  # its number is still its own
                with suppress(OSError, subprocess.TimeoutExpired):
                    subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                                   shell=False, check=False, capture_output=True,
                                   timeout=GONE_S)
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(GONE_S)


@dataclass
class Job:
    """A workflow that was handed in.  ``status`` is ``QUEUED``, ``RUNNING``, or one of
    :data:`FINAL`."""

    job_id: str
    workflow: dict
    out: Path
    status: str = "QUEUED"
    error: str | None = None
    created: float = field(default_factory=time.time)
    #: what the run last said in its ``job_status.json``
    seen: dict = field(default_factory=dict)
    cancelled: bool = False
    began: float | None = None
    ended: float | None = None
    programs: Any = field(default=None, repr=False)
    watcher: threading.Thread | None = field(default=None, repr=False)

    def record(self) -> dict:
        """What a page shows of it."""
        until = time.monotonic() if self.ended is None else self.ended
        return dict(
            job_id=self.job_id, name=self.workflow["name"], status=self.status,
            current_step=self.seen.get("current_step", 0),
            total_steps=len(self.workflow["steps"]), current_task=self.seen.get("current_task"),
            elapsed_s=0.0 if self.began is None else round(until - self.began, 1),
            out_dir=self.workflow["out_dir"], error=self.error or self.seen.get("error"),
            trusted=self.seen.get("trusted"), created=self.created,
            has_result=self.status in FINAL and (self.out / "manifest.json").is_file())


def _environment(temporary: str) -> dict:
    """The environment of a run: this one, text in UTF-8, and this very package.  The run
    starts in its own folder, where relative entries of ``PYTHONPATH`` would be lost."""
    entries = [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
               if p]
    package = Path(__file__).resolve().parent.parent
    # an installed one is found, and its folder is not to come before the standard library
    if package.name not in ("site-packages", "dist-packages") and str(package) not in entries:
        entries.insert(0, str(package))
    out = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               TMPDIR=temporary, TEMP=temporary, TMP=temporary)
    if entries:
        out["PYTHONPATH"] = os.pathsep.join(entries)
    return out


class JobManager:
    """Runs workflows below ``root``, ``max_concurrent_jobs`` at a time and the others in
    the order they came.  Safe to call from any thread."""

    def __init__(self, root: str | Path, max_concurrent_jobs: int = 1):
        if max_concurrent_jobs < 1:
            raise ValueError("at least one job runs at a time")
        self.root = Path(root).resolve()
        self.max_concurrent_jobs = max_concurrent_jobs
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._closed = False

    def submit(self, workflow: Any) -> dict:
        """Check a workflow, write it into its folder and put it in the queue; its record.
        A folder that holds something already is refused: nothing is overwritten."""
        checked = validated_workflow(workflow, self.root)
        out = path_below(self.root, checked["out_dir"])
        with self._lock:
            if self._closed:
                raise RequestError(HTTPStatus.SERVICE_UNAVAILABLE, "the server is ending")
            if sum(j.status == "QUEUED" for j in self._jobs.values()) >= MAX_WAITING:
                raise RequestError(HTTPStatus.TOO_MANY_REQUESTS, "too many jobs are waiting")
            if out.exists() and (not out.is_dir() or any(out.iterdir())):
                raise RequestError(HTTPStatus.CONFLICT,
                                   f"{checked['out_dir']} is there already: give another name")
            out.mkdir(parents=True, exist_ok=True)
            job = Job(secrets.token_hex(8), checked, out)
            replace_text(out / WORKFLOW_FILE, workflow_text(checked))
            self._note(job)
            self._jobs[job.job_id] = job
            for old in [k for k, j in self._jobs.items() if j.status in FINAL][:-MAX_REMEMBERED]:
                del self._jobs[old]
            self._start_waiting()
            return job.record()

    def _note(self, job: Job) -> None:
        """Write the state of a job that is not running into its folder."""
        status = dict(name=job.workflow["name"], current_step=0, current_task=None, files=[],
                      total_steps=len(job.workflow["steps"]), out_dir=job.workflow["out_dir"])
        with suppress(OSError):                                # the folder may be gone
            if job.out.is_dir():
                write_status(job.out, {**status, **job.seen, "status": job.status,
                                       "error": job.error or job.seen.get("error")})

    def _start_waiting(self) -> None:
        """Start as many of the jobs that wait as may run; the lock is held."""
        for job in list(self._jobs.values()):
            running = sum(j.status == "RUNNING" for j in self._jobs.values())
            if self._closed or running >= self.max_concurrent_jobs:
                return
            if job.status != "QUEUED":
                continue
            job.status, job.began = "RUNNING", time.monotonic()
            temporary = tempfile.mkdtemp(prefix="srxnkit_job_")
            command = [sys.executable, "-m", "srxnkit.studio_runner", str(job.out / WORKFLOW_FILE),
                       "--root", str(self.root), "--no-log-file"]
            try:
                with (job.out / LOG_FILE).open("wb") as log:
                    job.programs = _Programs(command, cwd=job.out, env=_environment(temporary),
                                             stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT)
            except OSError as error:
                shutil.rmtree(temporary, ignore_errors=True)
                job.status, job.ended = "FAILED", time.monotonic()
                job.error = f"the run did not start: {error.strerror or error}"
                self._note(job)
                continue
            job.watcher = threading.Thread(target=self._watch, args=(job, temporary), daemon=True,
                                           name=f"srxnkit job {job.job_id}")
            job.watcher.start()

    def _watch(self, job: Job, temporary: str) -> None:
        """Wait for the end of a run, see that nothing of it is left, and start the next."""
        code = job.programs.process.wait()
        job.programs.end()
        shutil.rmtree(temporary, ignore_errors=True)
        with self._lock:
            job.seen = read_status(job.out) or job.seen
            job.status, job.ended = str(job.seen.get("status")), time.monotonic()
            if job.cancelled and job.status == "FAILED":
                # its worker processes were ended before it was, which it took for an error
                job.status, job.seen = "CANCELLED", {**job.seen, "error": None}
                self._note(job)
            if job.status not in FINAL:                        # it did not come to say
                job.status = "CANCELLED" if job.cancelled else "FAILED"
                job.error = None if job.cancelled else \
                    f"the program ended with exit code {code}: see the log"
                self._note(job)
            self._start_waiting()

    def _job(self, job_id: str) -> Job:
        """The job of that number, with what its run last said."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise RequestError(HTTPStatus.NOT_FOUND, f"there is no job {job_id}")
            if job.status == "RUNNING":
                job.seen = read_status(job.out) or job.seen
            return job

    def jobs(self) -> list:
        """A record of every job, the latest first."""
        with self._lock:
            return [self._job(k).record() for k in reversed(self._jobs)]

    def job(self, job_id: str, offset: int = 0) -> dict:
        """The record of a job, and its ``log`` from byte ``offset`` on.  ``offset`` in the
        answer is where to go on, and ``more`` says that there is more already."""
        job = self._job(job_id)
        record = job.record()                                  # before the log: none is missed
        size, data = 0, b""
        with suppress(FileNotFoundError), (job.out / LOG_FILE).open("rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(min(max(offset, 0), size))
            offset = file.tell()
            data = file.read(LOG_CHUNK)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        text = decoder.decode(data)
        offset += len(data) - len(decoder.getstate()[0])       # half a letter waits
        return dict(record, log=text, offset=offset, more=bool(text) and offset < size)

    def cancel(self, job_id: str) -> dict:
        """End a job, or take it out of the queue; its record once that is done.  One that
        has ended stays as it is."""
        with self._lock:
            job = self._job(job_id)
            if job.status == "QUEUED":
                job.status, job.cancelled = "CANCELLED", True
                self._note(job)
            running = job.status == "RUNNING"
            # a run that has said how it ended was not ended by this
            job.cancelled |= running and job.seen.get("status") not in FINAL
        if running:
            job.programs.end()
            job.watcher.join(GONE_S)
        return self._job(job_id).record()

    def shutdown(self) -> None:
        """End every job and take no more."""
        with self._lock:
            self._closed = True
            left = [k for k, j in self._jobs.items() if j.status not in FINAL]
        for job_id in left:
            self.cancel(job_id)
