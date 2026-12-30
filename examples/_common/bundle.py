"""The output of an example: the same folders and files whatever it computes.

    <out>/manifest.json       what ran, with what, whether it can be trusted
    <out>/summary.md          the numbers in tables, the figures
    <out>/data/results.json   every number, units in the names
    <out>/data/table.csv      the main table
    <out>/structures/*.extxyz
    <out>/figures/*.png, *.svg
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from srxnkit.numerics import accel_available
from srxnkit.validation.provenance import library_state
from srxnkit.validation.verdicts import GuardReport, Severity, Verdict

from .plotting import overlapping_labels, save

EXAMPLES = Path(__file__).resolve().parents[1]


def arguments(name: str, description: str, argv: list | None = None,
              options: dict | None = None) -> argparse.Namespace:
    """``--out`` and ``--quick``, which every example has, and its own ``options``,
    ``{"--flag": keywords of add_argument}``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=EXAMPLES / name / "output",
                        help="folder for the output (default: %(default)s)")
    parser.add_argument("--quick", action="store_true",
                        help="smaller systems, a few seconds")
    for flag, keywords in (options or {}).items():
        parser.add_argument(flag, **keywords)
    return parser.parse_args(argv)


def plain(value):
    """``value`` as JSON holds it.  A number that is not finite is refused: say
    ``None`` where there is none."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise ValueError(f"{value} in the results: give None where there is no number")
        return float(value)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"no JSON for {type(value).__name__}")


def verdict_record(verdict: Verdict) -> dict:
    """A verdict in a few plain fields, as ``results.json`` holds it."""
    return dict(id=verdict.id, severity=verdict.severity.name, summary=verdict.summary,
                detail=verdict.detail)


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{value:.2e}" if 0 < abs(value) < 1e-3 else f"{value:.3f}"
    return str(value).replace("|", "\\|")


def markdown_table(rows: list[dict]) -> str:
    """``rows`` with the keys of the first as the header."""
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(_cell(row.get(k)) for k in keys) + " |" for row in rows]
    return "\n".join(lines)


def _as_written(atoms):
    """A copy with the energy and forces its calculator has for it, if any."""
    copy = atoms.copy()
    calc = atoms.calc
    results = {} if calc is None or calc.calculation_required(atoms, ["energy", "forces"]) \
        else {k: calc.results[k] for k in ("energy", "forces")}
    copy.calc = SinglePointCalculator(copy, **results) if results else None
    # adsorbate_info: a dictionary that ase.build leaves, which a file does not hold
    copy.info = {k: v for k, v in copy.info.items()
                 if v is not None and k != "adsorbate_info"}
    return copy


class Bundle:
    """Collects what an example makes; :meth:`close` writes the rest."""

    def __init__(self, name: str, title: str, args: argparse.Namespace):
        self.name, self.title, self.args = name, title, args
        self.out = Path(args.out)
        self.report = GuardReport(name)
        self.text: list[str] = []
        self.files: list[str] = []
        self.figures: list[tuple] = []
        self.overlaps: dict[str, list] = {}
        #: what :func:`srxnkit.atoms.load_umlip` says of each potential used
        self.potentials: list[dict] = []
        self._forget_the_last_run()
        for folder in ("data", "structures", "figures"):
            (self.out / folder).mkdir(parents=True, exist_ok=True)

    def _forget_the_last_run(self) -> None:
        """Delete the files the last manifest in this folder lists, no others."""
        manifest = self.out / "manifest.json"
        if not manifest.is_file():
            return
        root = self.out.resolve()
        for listed in json.loads(manifest.read_text(encoding="utf-8")).get("files", []):
            file = (root / listed).resolve()
            if root in file.parents and file.is_file():
                file.unlink()

    def path(self, relative: str) -> Path:
        """Where ``relative`` goes; it is then in the manifest."""
        if relative not in self.files:
            self.files.append(relative)
        return self.out / relative

    def structure(self, name: str, atoms, **info) -> None:
        """Write one structure, or the frames of a list, with ``info``."""
        frames = [_as_written(a) for a in (atoms if isinstance(atoms, list) else [atoms])]
        for frame in frames:
            frame.info.update(info)
        write(self.path(f"structures/{name}.extxyz"), frames, format="extxyz")

    def figure(self, name: str, fig, caption: str) -> None:
        """Save ``fig`` as PNG and SVG, and note labels that lie on each other."""
        self.overlaps[name] = overlapping_labels(fig)
        fig.set_layout_engine("none")          # laid out once: not again for each format
        save(fig, self.path(f"figures/{name}.png"), self.path(f"figures/{name}.svg"),
             dpi=150 if self.args.quick else 300)
        self.figures.append((name, caption))

    def check(self, identifier: str, passed: bool, summary: str, *, value=None,
              expected: str = "") -> bool:
        """One thing that has to be so for the result to be trusted."""
        self.report.add(Verdict(identifier, Severity.PASS if passed else Severity.FAIL,
                                summary, None if value is None else float(value), expected))
        return bool(passed)

    def say(self, heading: str, *paragraphs: str) -> None:
        """A section of ``summary.md``."""
        self.text.append("\n\n".join([f"## {heading}", *paragraphs]))

    def close(self, results: dict, table: list[dict]) -> int:
        """Write the data, the summary and the manifest; the exit code."""
        verdicts = [verdict_record(v) for v in self.report.verdicts]
        trusted = bool(self.report.trusted)
        record = plain(dict(results, verdicts=verdicts, trusted=trusted))
        self.path("data/results.json").write_text(
            json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        with self.path("data/table.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        checks = markdown_table([dict(check=v["id"], result=v["severity"], what=v["summary"])
                                 for v in verdicts])
        pictures = [f"![{caption}](figures/{name}.png)\n\n*{caption}*"
                    for name, caption in self.figures]
        self.path("summary.md").write_text("\n\n".join([
            f"# {self.title}",
            f"All checks passed: **{'yes' if trusted else 'no'}**."
            + (" Quick mode: smaller systems." if self.args.quick else ""),
            *self.text, "## Figures", *pictures, "## Checks", checks]) + "\n",
            encoding="utf-8")
        files = [*self.files, "manifest.json"]
        (self.out / "manifest.json").write_text(json.dumps(dict(
            example=self.name, srxnkit=library_state(),
            accel_available=accel_available(),
            arguments=plain({k: str(v) if isinstance(v, Path) else v
                             for k, v in vars(self.args).items()}),
            potentials=self.potentials,
            finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            trusted=trusted, overlapping_labels=self.overlaps, files=sorted(files)),
            indent=1) + "\n", encoding="utf-8")
        print(f"{self.name}: {'all checks passed' if trusted else 'A CHECK FAILED'}; "
              f"{len(files)} files in {self.out}")
        return 0 if trusted else 1
