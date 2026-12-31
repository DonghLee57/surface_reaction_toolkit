"""Verdicts, severities, and the log.

A guard returns a :class:`Verdict`.  Verdicts collect into a :class:`GuardReport`
that travels with the result, is written to the artifact, and decides whether
the number is marked trusted.

Severities, in order:

``PASS``   the check ran and was satisfied.
``INFO``   worth recording; not a problem.
``WARN``   suspicious.  The number may still be usable; a human should look.  A
           check that says the number is not the one asked for is a ``FAIL``.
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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["GuardReport", "Severity", "Verdict", "log_verdict"]

logger = logging.getLogger("srxnkit.validation")


class Severity(IntEnum):
    """How much a verdict matters; ``LAW`` is a law of nature broken, and every number
    after it is wrong.
    """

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
        """Whether nothing is wrong: passed, or only worth knowing."""
        return self.severity <= Severity.INFO

    def to_dict(self) -> dict:
        """The verdict as plain data; its severity by name."""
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
        """The verdict as a few lines of text."""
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
            lines.append(f"     this does not see: {self.blind_to}")
        return "\n".join(lines)


@dataclass
class GuardReport:
    """The verdicts for one calculation."""

    label: str = ""
    verdicts: list[Verdict] = field(default_factory=list)

    def add(self, v: Verdict | None) -> GuardReport:
        """Append a verdict and log it; ``None`` is skipped."""
        if v is not None:
            self.verdicts.append(v)
            log_verdict(v)
        return self

    def extend(self, vs: Iterable[Verdict]) -> GuardReport:
        """Append and log several."""
        for v in vs:
            self.add(v)
        return self

    def absorb(self, artifact: dict | GuardReport | str, source: str = "") -> GuardReport:
        """Take on the verdicts of a sub-calculation this one reads a number from.

        A runner that consumes another runner's output inherits its verdicts.
        Without this, a `FAIL` sits in a sub-artifact on disk while the
        calculation built on top of it reports ``trusted: true``.

        A reaction energy taken from two relaxations, one of which never
        converged, is the usual case. Severity is preserved on the way up,
        because a number that could not be trusted where it was measured does
        not become trustworthy by being used somewhere else.

        Accepts a whole artifact dict or just its ``guards``, a report or the
        plain data of one. Absorbed
        verdicts are not re-logged -- the sub-run already logged them -- but
        they are tagged with where they came from.
        """
        g = artifact.get("guards", artifact) if isinstance(artifact, dict) else artifact
        if isinstance(g, GuardReport):
            g = g.to_dict()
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
        """The highest severity; ``PASS`` also of no verdicts, see :attr:`checked`."""
        return max((v.severity for v in self.verdicts), default=Severity.PASS)

    @property
    def checked(self) -> bool:
        """Whether there is any verdict at all."""
        return bool(self.verdicts)

    @property
    def trusted(self) -> bool:
        """False as soon as anything failed or broke a law, and while nothing was checked."""
        return self.checked and self.worst < Severity.FAIL

    def by_severity(self, at_least: Severity = Severity.WARN) -> list:
        """Those of severity ``at_least``, the worst first."""
        return sorted((v for v in self.verdicts if v.severity >= at_least),
                      key=lambda v: (-v.severity,
                                     -(v.kelvin or 0.0)))

    def exit_code(self) -> int:
        """For a program to end with: 0 when trusted."""
        return 0 if self.trusted else 1

    # -- output -----------------------------------------------------------
    def to_dict(self) -> dict:
        """The report as plain data; ``worst`` is ``None`` when nothing was checked."""
        return dict(label=self.label,
                    trusted=self.trusted,
                    worst=self.worst.name if self.checked else None,
                    n_checks=len(self.verdicts),
                    verdicts=[v.to_dict() for v in self.verdicts])

    def format(self, at_least: Severity = Severity.PASS) -> str:
        """The verdicts of severity ``at_least`` as text, the worst first."""
        if not self.checked:
            return f"{self.label}: nothing was checked"
        rows = [v for v in self.verdicts if v.severity >= at_least]
        if not rows:
            return f"{self.label}: {len(self.verdicts)} checks, all pass"
        rows = sorted(rows, key=lambda v: (-v.severity, -(v.kelvin or 0.0)))
        head = (f"{self.label}: {len(self.verdicts)} checks, "
                f"worst = {self.worst.name}, "
                f"trusted = {self.trusted}")
        return "\n".join([head, "=" * len(head)]
                         + [v.format() for v in rows])

    def write(self, path: str | Path) -> Path:
        """The report as JSON at ``path``, with the time."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(
            dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 **self.to_dict()), indent=2), encoding="utf-8")
        return p


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------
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
