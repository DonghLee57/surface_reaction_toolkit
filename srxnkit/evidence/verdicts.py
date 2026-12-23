"""Verdicts, severities, and the log.

A guard returns a :class:`Verdict`.  Verdicts collect into a :class:`GuardReport`
that travels with the result, is written to the artifact, and decides whether
the number is marked trusted.

Severities, in order:

``PASS``   the check ran and was satisfied.
``INFO``   worth recording; not a problem.
``WARN``   suspicious.  The number may still be usable; a human should look.
``FAIL``   the check was violated.  The result is not trusted.
``LAW``    **a physical law was violated.**  The number is not merely
           inaccurate -- it is impossible, so something in the setup or the
           analysis is wrong, and the value cannot be repaired by more
           sampling.

``LAW`` is separated from ``FAIL`` because the two call for different actions.
A ``FAIL`` says the answer misses a target.  A ``LAW`` says the answer is not an
answer.  Every ``LAW`` verdict carries an ``interpretation``: what the violated
law is, and what usually causes a violation of it.

Nothing here deletes a result.  A failing run is still written, because the
whole premise of this library is that the failures are the interesting part;
what changes is ``trusted`` and the process exit code.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path

__all__ = ["GuardReport", "Severity", "Verdict", "get_logger", "log_verdict"]

logger = logging.getLogger("srxnkit.evidence")


class Severity(IntEnum):
    PASS = 0
    INFO = 1
    WARN = 2
    FAIL = 3
    LAW = 4

    def __str__(self) -> str:                     # pragma: no cover - display
        return self.name


@dataclass
class Verdict:
    """One guard's answer.

    ``id``      dotted name, e.g. ``path.dissipation_sign``
    ``value``   the number that was checked, so the log is auditable
    ``expected``a human-readable statement of what it should have been
    ``interpretation`` for ``LAW`` (and useful elsewhere): what the violated
                law is and what usually causes it here
    ``defect_class`` a key into the catalog of known defects kept by the
                program that issued the verdict, if it keeps one
    ``kelvin``  the impact in K, where it can be estimated
    ``blind_to``what this guard does **not** see.  Recorded because false
                reassurance comes from checks that passed for the wrong reason.
    """

    id: str
    severity: Severity
    summary: str
    value: float | None = None
    expected: str = ""
    detail: str = ""
    interpretation: str = ""
    defect_class: str = ""
    kelvin: float | None = None
    blind_to: str = ""

    @property
    def ok(self) -> bool:
        return self.severity <= Severity.INFO

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Verdict:
        """Rebuild a verdict that was serialized into an artifact.

        The inverse of :meth:`to_dict`, so that a runner can take on the
        verdicts of a sub-calculation it is reading a number out of.
        """
        d = dict(d)
        sev = d.get("severity", "PASS")
        d["severity"] = sev if isinstance(sev, Severity) else Severity[str(sev)]
        return cls(**{k: v for k, v in d.items()
                      if k in cls.__dataclass_fields__})

    def format(self) -> str:
        head = f"{self.severity.name:<4} {self.id}"
        if self.value is not None:
            head += f"  = {self.value:.6g}"
        lines = [head]
        if self.expected:
            lines.append(f"     expected: {self.expected}")
        if self.detail:
            lines.append(f"     {self.detail}")
        if self.interpretation:
            for ln in self.interpretation.strip().splitlines():
                lines.append(f"     {ln.strip()}")
        if self.kelvin is not None:
            lines.append(f"     impact: {self.kelvin:.2f} K")
        if self.defect_class:
            lines.append(f"     see: defect class {self.defect_class}")
        if self.blind_to:
            lines.append(f"     NOT affected by this defect: {self.blind_to}")
        return "\n".join(lines)


@dataclass
class GuardReport:
    """The verdicts for one calculation."""

    label: str = ""
    verdicts: list[Verdict] = field(default_factory=list)

    def add(self, v: Verdict | None) -> GuardReport:
        if v is not None:
            self.verdicts.append(v)
            log_verdict(v)
        return self

    def extend(self, vs) -> GuardReport:
        for v in vs:
            self.add(v)
        return self

    def absorb(self, artifact, source: str = "") -> GuardReport:
        """Take on the verdicts of a sub-calculation this one reads a number from.

        A runner that consumes another runner's output inherits its verdicts.
        Without this, a `FAIL` sits in a sub-artifact on disk while the
        calculation built on top of it reports ``trusted: true``.

        A reaction energy taken from two relaxations, one of which never
        converged, is the usual case. Severity is preserved on the way up,
        because a number that could not be trusted where it was measured does
        not become trustworthy by being used somewhere else.

        Accepts a whole artifact dict or just its ``guards`` block. Absorbed
        verdicts are not re-logged -- the sub-run already logged them -- but
        they are tagged with where they came from.
        """
        if not isinstance(artifact, dict):
            return self
        g = artifact.get("guards", artifact)
        if not isinstance(g, dict):
            return self
        for d in g.get("verdicts", []):
            v = Verdict.from_dict(d)
            if source:
                v.detail = f"[{source}] {v.detail}" if v.detail else f"[{source}]"
            self.verdicts.append(v)
        return self

    # -- summary ----------------------------------------------------------
    @property
    def worst(self) -> Severity:
        return max((v.severity for v in self.verdicts), default=Severity.PASS)

    @property
    def trusted(self) -> bool:
        """False as soon as anything failed or broke a law."""
        return self.worst < Severity.FAIL

    def by_severity(self, at_least: Severity = Severity.WARN):
        return sorted((v for v in self.verdicts if v.severity >= at_least),
                      key=lambda v: (-v.severity,
                                     -(v.kelvin or 0.0)))

    def exit_code(self) -> int:
        return 0 if self.trusted else 1

    # -- output -----------------------------------------------------------
    def to_dict(self) -> dict:
        return dict(label=self.label,
                    trusted=self.trusted,
                    worst=self.worst.name,
                    n_checks=len(self.verdicts),
                    verdicts=[v.to_dict() for v in self.verdicts])

    def format(self, at_least: Severity = Severity.PASS) -> str:
        rows = [v for v in self.verdicts if v.severity >= at_least]
        if not rows:
            return f"{self.label}: {len(self.verdicts)} checks, all pass"
        rows = sorted(rows, key=lambda v: (-v.severity, -(v.kelvin or 0.0)))
        head = (f"{self.label}: {len(self.verdicts)} checks, "
                f"worst = {self.worst.name}, "
                f"trusted = {self.trusted}")
        return "\n".join([head, "=" * len(head)]
                         + [v.format() for v in rows])

    def write(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(
            dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 **self.to_dict()), indent=2), encoding="utf-8")
        return p


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------
def get_logger(logfile=None, level: int = logging.INFO) -> logging.Logger:
    """Configure the guard logger, optionally also to a file.

    Idempotent: calling it twice with the same file does not double the
    handlers, which would otherwise duplicate every warning in the log.
    """
    logger.setLevel(level)
    if not any(isinstance(h, logging.StreamHandler)
               and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)-8s %(message)s"))
        logger.addHandler(sh)
    if logfile is not None:
        target = str(Path(logfile).resolve())
        if not any(isinstance(h, logging.FileHandler)
                   and getattr(h, "baseFilename", None) == target
                   for h in logger.handlers):
            Path(logfile).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(logfile, encoding="utf-8")
            fh.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)-8s %(message)s"))
            logger.addHandler(fh)
    return logger


_LEVELS = {Severity.PASS: logging.DEBUG, Severity.INFO: logging.INFO,
           Severity.WARN: logging.WARNING, Severity.FAIL: logging.ERROR,
           Severity.LAW: logging.CRITICAL}


def log_verdict(v: Verdict) -> None:
    """Emit one verdict to the log, at a level matching its severity.

    A ``LAW`` violation is logged at CRITICAL and always carries its
    interpretation, because the useful part of the message is not the number
    but what it means.
    """
    msg = v.format()
    if v.severity >= Severity.LAW:
        logger.critical("PHYSICAL LAW VIOLATED\n%s", msg)
    else:
        logger.log(_LEVELS[v.severity], "%s", msg)
