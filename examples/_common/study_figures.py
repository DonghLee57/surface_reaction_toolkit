"""The figures of two larger studies, from what they wrote.

    python examples/_common/study_figures.py ligand_images [RUNS]
    python examples/_common/study_figures.py saddle_search_cost

The first reads the cases ``compare.py`` left in ``RUNS`` (``runs/ligand_images``), the second
the tables of ``docs/surrogate_ts_report.md``.  Each goes to ``results/figures/`` of its study.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from plotting import GOOD, MUTED, PALE, SERIES, panels, save
from publish import EXAMPLES, small

METHODS = {"CI-NEB": "CI-NEB", "band+eigenvector": "loose band, then eigenvector following",
           "GP two-stage": "on a Gaussian process"}


def to_results(fig, study: str, name: str) -> Path:
    """The figure as a small bitmap in the results of the study."""
    target = EXAMPLES / "studies" / study / "results" / "figures" / f"{name}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        large = Path(folder, "large.png")
        save(fig, large, Path(folder, "large.svg"))
        small(large, target)
    return target


def ligand_images(runs: Path) -> Path:
    """Which numbering and which images make a sound start, for each complex."""
    files = sorted(runs.glob("[0-9]*.json"), key=lambda p: int(p.stem))
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    made = [(n, i) for n in ("given", "by element", "by fragment", "by path")
            for i in ("straight", "IDPP", "ligands")]
    fig, ax = panels(1, 1, (7.6, 0.42 * len(cases) + 1.5))
    for row, case in enumerate(cases):
        found = {(r["numbering"], r["images"]): r for r in case["results"]}
        for column, key in enumerate(made):
            result = found.get(key)
            if result is None:
                text, color = "", "white"
            elif result["sound"]:
                text, color = "sound", GOOD
            else:
                text, color = (f"{result['torn']} torn" if result["torn"] else "no"), PALE
            ax.barh(row, 0.94, left=column - 0.47, height=0.86, color=color)
            ax.text(column, row, text, ha="center", va="center", fontsize=7,
                    color="white" if color == GOOD else MUTED)
    ax.set_yticks(range(len(cases)), [c["name"] for c in cases])
    ax.set_xticks(range(len(made)), [i for _, i in made], fontsize=7.5)
    for k in range(4):
        ax.text(3 * k + 1, -0.75, f"numbered {made[3 * k][0]}" if k else "numbered as given",
                ha="center", fontsize=7.5)
        if k:
            ax.axvline(3 * k - 0.5, color=MUTED, linewidth=0.8)
    ax.set(xlim=(-0.5, 11.5), ylim=(len(cases) - 0.5, -1.1))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return to_results(fig, "ligand_images", "fig1_sound_starts")


def reported_calls() -> dict:
    """``{(case, method): (found, asked, median)}`` of sections 5.1 and 5.3."""
    text = (EXAMPLES.parent / "docs" / "surrogate_ts_report.md").read_text(encoding="utf-8")
    parts = [p for p in re.split(r"^### ", text, flags=re.MULTILINE) if p.startswith(("5.1", "5.3"))]
    return {(m[1], m[2]): (int(m[3]), int(m[4]), int(m[5])) for m in re.finditer(
        r"^\| ([^|]+?) \| ([^|]+?) \| (\d+)/(\d+) \| (\d+) \(", "\n".join(parts), re.MULTILINE)
        if m[2] in METHODS}


def saddle_search_cost() -> Path:
    """Evaluations to a saddle, the order check not counted."""
    calls = reported_calls()
    cases = list(dict.fromkeys(case for case, _ in calls))
    fig, ax = panels(1, 1, (7.6, 3.6))
    for k, (method, label) in enumerate(METHODS.items()):
        for x, case in enumerate(cases):
            found, asked, median = calls[case, method]
            ax.bar(x + 0.28 * (k - 1), median, 0.26, color=SERIES[k],
                   label=label if x == 0 else None)
            missed = "" if found == asked else f"\n{found}/{asked}"
            ax.text(x + 0.28 * (k - 1), median * 1.06, f"{median}{missed}", ha="center",
                    va="bottom", fontsize=6.5)
    ax.set_yscale("log")
    ax.set_ylim(5, 60000)
    ax.set_xticks(np.arange(len(cases)), [c.replace(" ", "\n") for c in cases], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("force evaluations, median")
    ax.grid(axis="y")
    ax.legend(loc="upper right", ncols=3)
    return to_results(fig, "saddle_search_cost", "fig1_evaluations")


if __name__ == "__main__":
    if sys.argv[1] == "ligand_images":
        folder = sys.argv[2] if len(sys.argv) > 2 else EXAMPLES.parent / "runs/ligand_images"
        print(ligand_images(Path(folder)))
    else:
        print(saddle_search_cost())
