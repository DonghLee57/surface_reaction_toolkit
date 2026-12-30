"""A viewer and editor of structures and results, and a runner of workflows, in the web
browser.

    python -m srxnkit.studio [folder] [--host 127.0.0.1] [--port 8765] [--no-browser]
                             [--token] [--read-only]

Lists the structures below a folder (``.extxyz``, ``.xyz``, ``.cif``) and the result
folders with a ``manifest.json``, draws them, edits atoms and their roles, and runs
workflows (:mod:`srxnkit.studio_workflow`) in the background.  The server is the one of the standard library and the page a single file that loads nothing
from elsewhere.  On a computer without a screen::

    python -m srxnkit.studio runs/ --no-browser          # there
    ssh -L 8765:localhost:8765 user@host                 # here; then open localhost:8765

What it lets through:

* files below the folder only, links that lead out of it included; anything else is 403;
* it writes ``.extxyz`` files when asked to save, and the results of a workflow into a new
  folder.  A workflow is made of the tasks of this package and nothing else: no command,
  module or program can be named in one.  ``--read-only`` turns both off;
* requests that name another host, or come from the page of another site, are refused, so
  that a page open in the same browser cannot use the server;
* on a computer that others are logged in to, they reach the port too: ``--token`` lets in
  only who has the address it prints.
"""

from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
import socketserver
import webbrowser
from collections.abc import Mapping, Sequence
from contextlib import suppress
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .studio_jobs import JobManager
from .studio_ops import (
    STRUCTURE_SUFFIXES,
    RequestError,
    atoms_from_payload,
    edit_payload,
    file_version,
    frame_count,
    load_structure_payload,
    path_below,
    save_structure,
)
from .studio_workflow import task_catalog

__all__ = ["StudioServer", "main", "read_bundle", "scan_workspace"]

logger = logging.getLogger("srxnkit.studio")

#: the page, beside this module
PAGE = Path(__file__).with_name("studio_ui.html")
#: the pictures that are served, by the end of their name
PICTURES = {".png": "image/png", ".svg": "image/svg+xml"}
#: the largest request that is read, bytes
MAX_BODY = 64 * 2**20
#: structure files and result folders listed at most
MAX_LISTED = 5000
#: rows of a table that are sent at most
MAX_ROWS = 2000
COOKIE = "srxnkit_studio"


def _plain(value: Any) -> Any:
    """``value`` as JSON has it: a number that is not finite becomes ``None``."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _inside(root: Path, path: Path) -> bool:
    """Whether ``path`` is below ``root`` once its links are followed."""
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _json_of(root: Path, path: Path) -> dict:
    """The JSON object in ``path``, a file below ``root``; empty when there is none that
    can be read."""
    if not _inside(root, path):
        return {}
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return _plain(found) if isinstance(found, dict) else {}


def _status(manifest: dict, verdicts: list) -> str:
    """``TRUSTED``, ``WARN`` or ``FAIL``; ``UNKNOWN`` when nothing says so or
    nothing was checked."""
    if manifest.get("n_checks") == 0 and not verdicts:
        return "UNKNOWN"
    named = {str(v.get("severity")) for v in verdicts}
    if manifest.get("trusted") is False or named & {"FAIL", "LAW"}:
        return "FAIL"
    if "WARN" in named:
        return "WARN"
    return "TRUSTED" if manifest.get("trusted") is True else "UNKNOWN"


def _verdicts(results: dict) -> list:
    """The verdicts of ``results.json``, a list there or a report that holds one."""
    found = results.get("verdicts")
    if isinstance(found, dict):
        found = found.get("verdicts")
    return [v for v in found if isinstance(v, dict)] if isinstance(found, list) else []


def scan_workspace(root: Path) -> dict:
    """The result folders (``bundles``, those with a ``manifest.json``) and the structure
    files (``structures``) below ``root``.  Hidden folders and links to folders are left
    out; ``truncated`` says that there were more than :data:`MAX_LISTED`."""
    root = root.resolve()
    bundles, structures, truncated = [], [], False
    for folder, below, files in os.walk(root):
        here = Path(folder)
        # a junction of Windows is no link to os.walk: ask where each folder really is
        below[:] = sorted(d for d in below if not d.startswith((".", "__"))
                          and (here / d).resolve() == here / d)
        where = here.relative_to(root).as_posix()
        if "manifest.json" in files:
            manifest = _json_of(root, here / "manifest.json")
            verdicts = _verdicts(_json_of(root, here / "data" / "results.json"))
            if manifest:
                bundles.append(dict(
                    path=where, name=str(manifest.get("name") or manifest.get("example")
                                         or here.name or root.name),
                    trusted=manifest.get("trusted"), status=_status(manifest, verdicts),
                    verdicts=len(verdicts), problems=[
                        str(v.get("id")) for v in verdicts
                        if str(v.get("severity")) in ("WARN", "FAIL", "LAW")]))
        for name in sorted(files):
            file = here / name
            if file.suffix.lower() not in STRUCTURE_SUFFIXES or name.startswith("."):
                continue
            if not _inside(root, file):
                continue
            structures.append(dict(path=file.relative_to(root).as_posix(), name=name,
                                   n_frames=frame_count(file)))
        if len(bundles) + len(structures) >= MAX_LISTED:
            truncated = True
            break
    return dict(root=str(root), bundles=bundles, structures=structures, truncated=truncated)


def read_bundle(root: Path, relative: str) -> dict:
    """What a result folder holds: its manifest, results, main table, and the paths of
    its figures and structures."""
    folder = path_below(root, relative)
    root = root.resolve()
    manifest = _json_of(root, folder / "manifest.json")
    if not manifest:
        raise RequestError(HTTPStatus.NOT_FOUND, f"{relative}: no manifest.json to read")
    results = _json_of(root, folder / "data" / "results.json")
    verdicts = _verdicts(results)
    rows, more = [], False
    try:
        table = path_below(root, f"{relative}/data/table.csv")
        with table.open(encoding="utf-8", newline="") as file:
            for row in csv.reader(file):
                more = len(rows) > MAX_ROWS
                if more:
                    break
                rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error, RequestError):
        rows = []

    def listed(name: str, suffixes: Sequence[str]) -> list:
        there = sorted((folder / name).glob("*")) if (folder / name).is_dir() else []
        return [p.relative_to(root).as_posix() for p in there
                if p.suffix.lower() in suffixes and _inside(root, p)]

    return dict(path=folder.relative_to(root).as_posix(), manifest=manifest, results=results,
                verdicts=verdicts, status=_status(manifest, verdicts),
                table=dict(columns=rows[0] if rows else [], rows=rows[1:], truncated=more),
                figures=listed("figures", tuple(PICTURES)),
                structures=listed("structures", STRUCTURE_SUFFIXES))


def _file(root: Path, relative: str, suffixes: Sequence[str]) -> Path:
    """A file below ``root`` of one of these kinds that is there."""
    path = path_below(root, relative)
    if path.suffix.lower() not in suffixes:
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{relative}: not a "
                           f"{', '.join(suffixes)} file")
    if not path.is_file():
        raise RequestError(HTTPStatus.NOT_FOUND, f"there is no {relative}")
    return path


def _save(root: Path, body: Mapping) -> dict:
    """The answer to a request to save: where the structure went, and how it reads now."""
    frame = body.get("frame", 0)
    source = _file(root, body.get("path"), STRUCTURE_SUFFIXES)
    target = path_below(root, body["save_as"]) if body.get("save_as") else source
    if not target.parent.is_dir():
        raise RequestError(HTTPStatus.BAD_REQUEST, "the folder to save in does not exist")
    if target.is_dir():
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{target.name} is a folder")
    if body.get("version") and body["version"] != file_version(source):
        raise RequestError(HTTPStatus.CONFLICT, f"{source.name} has changed on the disk since "
                           "it was loaded: load it again")
    if target != source and target.exists() and not body.get("overwrite"):
        raise RequestError(HTTPStatus.CONFLICT, f"{target.name} exists")
    if not isinstance(body.get("structure"), dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "a request to save has a structure")
    atoms, roles = atoms_from_payload(body["structure"])
    save_structure(source, frame, atoms, roles, target)
    return dict(path=target.relative_to(root.resolve()).as_posix(),
                structure=load_structure_payload(target, frame))


def _whole(text: str, what: str) -> int:
    """The number a query gives."""
    if not re.fullmatch("[0-9]{1,15}", text):
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{what} is a whole number")
    return int(text)


class StudioServer(ThreadingHTTPServer):
    """The server of one folder, ``root``; port 0 takes any that is free.  With ``token``
    it answers only a browser that came by the address :attr:`url` first; with
    ``read_only`` it saves nothing and runs nothing.  Its workflows, :attr:`jobs`, end with
    it."""

    daemon_threads = True
    # on Windows the option would let a second server take the port of the first
    allow_reuse_address = os.name != "nt"

    def __init__(self, root: str | Path, host: str = "127.0.0.1", port: int = 0,
                 token: str = "", read_only: bool = False):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"{root} is no folder")
        self.host, self.token, self.read_only = host, token, read_only
        self.jobs = JobManager(self.root)
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), _Handler)

    def server_bind(self) -> None:
        """Take the port, without asking the network for a name of this computer."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def server_close(self) -> None:
        """Give the port back, and end every workflow."""
        super().server_close()
        self.jobs.shutdown()

    @property
    def url(self) -> str:
        """The address to open on this computer."""
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host, self.host)
        host = f"[{host}]" if ":" in host else host
        return (f"http://{host}:{self.server_port}/"
                + (f"?token={self.token}" if self.token else ""))

    def knows_host(self, header: str) -> bool:
        """Whether the ``Host`` of a request is this computer by number, ``localhost`` or
        the name the server was given.  A name of another site that leads here is not."""
        name = re.sub(r":\d+$", "", header.strip().lower())
        try:
            ipaddress.ip_address(name.strip("[]"))
        except ValueError:
            return name in ("localhost", self.host.lower())
        return True


class _Handler(BaseHTTPRequestHandler):
    """Answers one connection."""

    server: StudioServer
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "srxnkit-studio", ""
    timeout = 60

    def log_message(self, format: str, *args: Any) -> None:
        """To the log of the package instead of the terminal, and without the token."""
        logger.debug("%s", re.sub(r"token=[^&\s]*", "token=...", format % args))

    def _send(self, status: HTTPStatus, kind: str, body: bytes, headers: Mapping) -> None:
        self.send_response(status)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(body)),
                            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                            "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                            **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        text = json.dumps(value, allow_nan=False, default=str)
        self._send(status, "application/json; charset=utf-8", text.encode(), {})

    def _refuse(self, status: HTTPStatus, message: str) -> None:
        self.close_connection = True            # what is left of the request is not read
        self._json(dict(error=message), status)

    def _admitted(self) -> None:
        """Refuse a request that another site may have sent, or without the token."""
        host = self.headers.get("Host", "")
        if not self.server.knows_host(host):
            raise RequestError(HTTPStatus.FORBIDDEN, "this server is not known by that name")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() != host.lower():
            raise RequestError(HTTPStatus.FORBIDDEN, "a request from another site")
        if self.server.token:
            try:
                cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
            except CookieError:
                cookie = None
            given = cookie.value if cookie else ""
            if not secrets.compare_digest(given.encode(), self.server.token.encode()):
                raise RequestError(HTTPStatus.FORBIDDEN,
                                   "open the address with the token that the program printed")

    def _answer(self, reply: Any) -> None:
        """Run ``reply``, and say what went wrong with the status that fits."""
        try:
            self._admitted()
            reply()
        except RequestError as error:
            self._refuse(error.status, str(error))
        except ValueError as error:
            self._refuse(HTTPStatus.BAD_REQUEST, str(error))
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except OSError as error:
            self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR,
                         f"the file system says: {error.strerror or error}")
        except Exception as error:
            logger.exception("a request failed")
            self._refuse(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def do_GET(self) -> None:
        """The page, and what is read."""
        address = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(address.query).items()}
        token = self.server.token
        if (token and address.path == "/" and self.server.knows_host(self.headers.get("Host", ""))
                and secrets.compare_digest(query.get("token", "").encode(), token.encode())):
            # from here on by cookie: the address in the history of the browser is without it
            self._send(HTTPStatus.SEE_OTHER, "text/plain", b"", {
                "Location": "/",
                "Set-Cookie": f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/"})
            return
        self._answer(lambda: self._get(unquote(address.path), query))

    def _get(self, path: str, query: Mapping) -> None:
        root = self.server.root
        if path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes(), {
                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"})
        elif path == "/api/workspace":
            self._json(scan_workspace(root))
        elif path == "/api/tasks/catalog":
            from ase.collections import g2
            self._json(dict(task_catalog(), read_only=self.server.read_only, molecules=g2.names))
        elif path == "/api/jobs":
            self._json(dict(jobs=self.server.jobs.jobs(), read_only=self.server.read_only))
        elif path.startswith("/api/jobs/"):
            self._json(self.server.jobs.job(path.removeprefix("/api/jobs/"),
                                            _whole(query.get("offset", "0"), "an offset")))
        elif path == "/api/bundle":
            self._json(read_bundle(root, query.get("path", "")))
        elif path == "/api/file":
            file = _file(root, query.get("path", ""), tuple(PICTURES))
            # an SVG can hold a program: it is not to run here
            self._send(HTTPStatus.OK, PICTURES[file.suffix.lower()], file.read_bytes(), {
                "Content-Security-Policy":
                    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox"})
        elif path == "/api/structure":
            frame = _whole(query.get("frame", "0"), "a frame")
            relative = query.get("path", "")
            file = _file(root, relative, STRUCTURE_SUFFIXES)
            self._json(dict(load_structure_payload(file, frame), path=relative))
        else:
            raise RequestError(HTTPStatus.NOT_FOUND, f"there is no {path}")

    def _body(self) -> dict:
        """The JSON object that was sent."""
        kind = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if kind != "application/json":           # what a form of another site cannot send
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal():
            raise RequestError(HTTPStatus.LENGTH_REQUIRED, "send the length of the request")
        if int(length) > MAX_BODY:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "the request is too large")
        try:
            body = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            raise RequestError(HTTPStatus.BAD_REQUEST, "the request is no JSON") from None
        if not isinstance(body, dict):
            raise RequestError(HTTPStatus.BAD_REQUEST, "the request is no JSON object")
        return body

    def do_POST(self) -> None:
        """An edit, which writes nothing, a save, and the start and the end of a workflow."""
        self._answer(self._post)

    def _post(self) -> None:
        path, body = urlsplit(self.path).path, self._body()
        if self.server.read_only and path != "/api/structure/edit":
            raise RequestError(HTTPStatus.FORBIDDEN, "the server was started with --read-only")
        if path == "/api/structure/edit":
            structure, edit = body.get("structure"), body.get("edit")
            if structure is None and body.get("path"):
                file = _file(self.server.root, body["path"], STRUCTURE_SUFFIXES)
                structure = load_structure_payload(file, body.get("frame", 0))
            if not isinstance(structure, dict) or not isinstance(edit, dict):
                raise RequestError(HTTPStatus.BAD_REQUEST, "an edit has a structure (or the "
                                   "path of one) and an edit")
            self._json(edit_payload(structure, edit))
        elif path == "/api/structure/save":
            self._json(_save(self.server.root, body))
        elif path == "/api/jobs":
            if set(body) != {"workflow"}:
                raise RequestError(HTTPStatus.BAD_REQUEST, "a job has a workflow, nothing else")
            self._json(self.server.jobs.submit(body["workflow"]), HTTPStatus.CREATED)
        elif found := re.fullmatch(r"/api/jobs/(\w+)/cancel", path):
            self._json(self.server.jobs.cancel(found[1]))
        else:
            raise RequestError(HTTPStatus.NOT_FOUND, f"there is no {path}")


def main(argv: Sequence[str] | None = None) -> int:
    """The command line; runs until Ctrl-C.  The exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m srxnkit.studio",
        description="View and edit structures, roles and results in the web browser.")
    parser.add_argument("root", nargs="?", default=".", help="folder to show (default: here)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen at (default: %(default)s, this computer only)")
    parser.add_argument("--port", type=int, default=8765,
                        help="port, 0 for any that is free (default: %(default)s)")
    parser.add_argument("--no-browser", action="store_true", help="open no browser")
    parser.add_argument("--token", action="store_true",
                        help="let in only who has the printed address, for a computer "
                             "that others use too")
    parser.add_argument("--read-only", action="store_true",
                        help="save no file and run no workflow")
    args = parser.parse_args(argv)
    token = secrets.token_urlsafe(24) if args.token else ""
    try:
        server = StudioServer(args.root, args.host, args.port, token, args.read_only)
    except (OSError, OverflowError) as error:
        parser.exit(1, f"cannot start at {args.host}:{args.port} for {args.root}: {error}\n"
                       "Another port: --port 0\n")
    with server:
        print(f"{server.root}\n{server.url}\nCtrl-C ends it.", flush=True)
        if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
            can = "read" if args.read_only else "read and change these files, and run workflows"
            print(f"Everyone who reaches this computer can {can} here: add --token.", flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        for name in ("SIGTERM", "SIGHUP"):            # so that the workflows end with it
            number = getattr(signal, name, None)
            if number is not None and signal.getsignal(number) == signal.SIG_DFL:
                with suppress(ValueError):                 # not in the main thread
                    signal.signal(number, signal.default_int_handler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("ended")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
