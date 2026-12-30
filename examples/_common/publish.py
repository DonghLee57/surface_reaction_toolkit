"""Put what an example computed where a reader of the repository sees it.

    python examples/01_slab_sites_and_coordination/run.py --out OUT
    python examples/_common/publish.py OUT [OUT ...]

``OUT`` stays out of the repository.  From it ``results/`` beside ``run.py`` gets the summary
and the figures, made small, and the README of the example the figure and the section of the
summary that its first marker names::

    <!-- results: fig1_sites_and_gcn; Copper facets -->
    <!-- end of results -->

A third part, ``step, barrier_eV, trusted``, names the columns to show of a wide table.
What lies between the markers is written anew each time.  A quick run, or one of which a check
failed, is refused.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1]
WIDTH = 1200                            # pixels: enough for a page, a third of the bytes
MARKED = re.compile(r"(<!-- results: ([^;>]+); ([^;>]+?)(?:; ([^>]+?))? -->\n)(.*?)"
                    r"(<!-- end of results -->)", re.DOTALL)


def section(summary: str, heading: str) -> str:
    """The text under ``## heading``, up to the next one."""
    for part in re.split(r"^## ", summary, flags=re.MULTILINE)[1:]:
        title, _, body = part.partition("\n")
        if title.strip() == heading:
            return body.strip()
    raise ValueError(f"no section {heading!r} in the summary")


def with_columns(text: str, wanted: str | None) -> str:
    """``text`` with only the columns ``wanted`` of its table.  ``trusted`` cannot be left out."""
    if wanted is None:
        return text
    names = [name.strip() for name in wanted.split(",")]
    lines = text.split("\n")
    rows = [k for k, line in enumerate(lines) if line.startswith("|")]
    cells = {k: [c.strip() for c in lines[k].split("|")[1:-1]] for k in rows}
    head = cells[rows[0]]
    if "trusted" in head and "trusted" not in names:
        raise ValueError("the table says what is trusted, and the columns asked for do not")
    if any(len(row) != len(head) for row in cells.values()):
        raise ValueError("a cell of the table holds a bar")
    places = [head.index(name) for name in names]
    for k in rows:
        lines[k] = "| " + " | ".join(cells[k][i] for i in places) + " |"
    return "\n".join(lines)


def shown(summary: str, figure: str, heading: str, columns: str | None = None) -> str:
    """What the README of an example says between its markers."""
    picture = re.search(rf"!\[([^\]]*)\]\(figures/{re.escape(figure)}\.png\)", summary)
    if picture is None:
        raise ValueError(f"no figure {figure!r} in the summary")
    return "\n\n".join([
        "## Result", f"![{picture[1]}](results/figures/{figure}.png)", f"*{picture[1]}*",
        f"**{heading}**", with_columns(section(summary, heading), columns),
        "All tables, figures and checks of this run: [results/summary.md](results/summary.md).",
    ]) + "\n\n"


def small(source: Path, target: Path) -> None:
    """A figure ``WIDTH`` pixels wide in 256 colors."""
    from PIL import Image  # comes with matplotlib
    with Image.open(source) as image:
        image = image.convert("RGB")
        if image.width > WIDTH:
            height = round(image.height * WIDTH / image.width)
            image = image.resize((WIDTH, height), Image.Resampling.LANCZOS)
        image.quantize(256, dither=Image.Dither.NONE).save(target, optimize=True)


def publish(out: Path) -> Path:
    """Copy the run in ``out`` to its example; the folder written."""
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest["arguments"].get("quick") or not manifest["trusted"]:
        raise ValueError(f"{out}: a quick run, or a check failed")
    example = EXAMPLES / manifest["example"]
    summary = (out / "summary.md").read_text(encoding="utf-8")
    # files that are not copied are named, not linked
    summary = re.sub(r"(?<!!)\[([^\]]+)\]\((?:figures|data|structures)/[^)]*\)", r"`\1`", summary)
    results = example / "results"
    (results / "figures").mkdir(parents=True, exist_ok=True)
    for old in (results / "figures").glob("*.png"):
        old.unlink()
    for name in re.findall(r"\(figures/([^)]+\.png)\)", summary):
        small(out / "figures" / name, results / "figures" / name)
    (results / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    readme = example / "README.md"
    text = readme.read_text(encoding="utf-8")
    if MARKED.search(text) is None:
        raise ValueError(f"{readme}: no markers for the results")
    text = MARKED.sub(lambda m: m[1] + shown(summary, *m.group(2, 3, 4)) + m[6], text)
    readme.write_text(text, encoding="utf-8", newline="\n")
    return results


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        print(publish(Path(folder)))
