"""The look of the figures: colors, sizes, slabs from above and from the side."""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

#: categorical, in this order; told apart with any common color vision
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
#: outcomes, always beside a word
GOOD, BAD = "#0a8a1c", "#dc3c3d"
INK, MUTED, GRID, PALE = "#191919", "#666666", "#dddddd", "#c9c9c9"
#: one hue, light to dark, for a magnitude
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "magnitude", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ELEMENTS = {"H": "#f4f4f4", "Li": "#b79ae0", "C": "#6f6f6f", "N": "#8fb2ea", "O": "#ec6a6a", "Al": "#c9b8d8",
            "Cl": "#7cc46f", "Cu": "#e0b48c", "Mg": "#a9cf9a", "Pt": "#d2d2da", "Si": "#e3cf9f", "Ti": "#9fb3c0",
            "Zr": "#86c5c5"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.8, "svg.hashsalt": "srxnkit", "figure.constrained_layout.use": True,
})


def formula(text: str) -> str:
    """The digits behind an element as subscripts: ``TiO2`` as on paper."""
    lowered = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    return re.sub(r"([A-Z][a-z]?|\))(\d+)", lambda m: m[1] + m[2].translate(lowered), text)


def panels(rows: int, columns: int, size: tuple, **more):
    """``(figure, axes)``; ``size`` in inches."""
    return plt.subplots(rows, columns, figsize=size, **more)


def save(fig, png: Path, svg: Path, dpi: int = 300) -> None:
    """Both formats, the bitmap at ``dpi``; the figure is closed."""
    fig.savefig(png, dpi=dpi)
    fig.savefig(svg, metadata={"Date": None})
    plt.close(fig)


def overlapping_labels(fig, allowed_px: float = 1.0) -> list:
    """Pairs of texts of ``fig`` that lie on each other, and texts that leave it."""
    fig.canvas.draw()
    renderer, page, found = fig.canvas.get_renderer(), fig.bbox, []
    hidden = _hidden_labels(fig)
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for text, box in boxes:
        if (box.x0 < page.x0 - allowed_px or box.x1 > page.x1 + allowed_px
                or box.y0 < page.y0 - allowed_px or box.y1 > page.y1 + allowed_px):
            found.append([text, "outside the figure"])
    for (one, a), (other, b) in combinations(boxes, 2):
        width = min(a.x1, b.x1) - max(a.x0, b.x0)
        height = min(a.y1, b.y1) - max(a.y0, b.y0)
        if width > allowed_px and height > allowed_px:
            found.append([one, other])
    return found


def _hidden_labels(fig) -> set:
    """The labels of ticks outside their axis, and all labels of an axis turned off."""
    hidden = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            slack = 1e-6 * (limits[1] - limits[0])
            shown = {id(t) for minor in (False, True)
                     for t, at in zip(axis.get_ticklabels(minor=minor),
                                      axis.get_ticklocs(minor=minor))
                     if limits[0] - slack <= at <= limits[1] + slack}
            shown |= {id(axis.label), id(axis.offsetText)}
            hidden |= {id(t) for t in axis.findobj(matplotlib.text.Text)
                       if not ax.axison or id(t) not in shown}
    return hidden


def bar_values(ax, bars, texts, *, offset: float = 2.0, **style) -> None:
    """A text at the end of each bar; of a horizontal one below zero, right of the axis."""
    for bar, text in zip(bars, texts):
        across = bar.get_width() if style.get("horizontal") else bar.get_height()
        middle = (bar.get_y() + bar.get_height() / 2 if style.get("horizontal")
                  else bar.get_x() + bar.get_width() / 2)
        at = (max(across, 0.0), middle) if style.get("horizontal") else (middle, across)
        shift = (offset, 0) if style.get("horizontal") else (0, offset)
        ax.annotate(text, at, xytext=shift, textcoords="offset points", fontsize=7.5,
                    ha="left" if style.get("horizontal") else "center",
                    va="center" if style.get("horizontal") else "bottom")


def draw_atoms(ax, atoms, *, view: str = "top", colors=None, window=None, size: float = 1.0,
               pad_A: float = 1.2, depth_A: float | None = None, cell: bool = True,
               edge: str = "#8a8a8a") -> None:
    """``atoms`` and their periodic images as circles, the nearest last.

    ``view`` is ``"top"`` (x and y) or ``"side"`` (x and z); ``colors`` one for each
    atom (default: by element); ``window`` ``((x0, x1), (y0, y1))`` in A, the cell and
    ``pad_A`` around it when not given; ``depth_A`` leaves out what is deeper."""
    x = atoms.positions
    flat = (0, 1) if view == "top" else (0, 2)
    toward = x[:, 2] if view == "top" else -x[:, 1]
    colors = colors if colors is not None else [
        ELEMENTS.get(s, PALE) for s in atoms.get_chemical_symbols()]
    corners = np.array([[0, 0, 0], atoms.cell[0], atoms.cell[0] + atoms.cell[1],
                        atoms.cell[1], [0, 0, 0]])
    if window is None:
        shape = corners[:, flat] if view == "top" else np.vstack(
            [corners[:, flat], x[:, flat]])
        low, high = shape.min(axis=0) - pad_A, shape.max(axis=0) + pad_A
        if view == "side":
            low[1], high[1] = x[:, 2].min() - pad_A, x[:, 2].max() + pad_A
        window = tuple(zip(low, high))
    (x0, x1), (y0, y1) = window
    radii = size * 0.85 * covalent_radii[atoms.numbers]
    reach = 3 if view == "top" else 2
    shown = []
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1) if view == "top" else (0,):
            for k in np.flatnonzero(x[:, 2] > x[:, 2].max() - (depth_A or np.inf)):
                p = (x[k] + i * atoms.cell[0] + j * atoms.cell[1])[list(flat)]
                if x0 - radii[k] < p[0] < x1 + radii[k] and y0 - radii[k] < p[1] < y1 + radii[k]:
                    shown.append((toward[k], k, p))
    for order, (_, k, p) in enumerate(sorted(shown, key=lambda s: s[0])):
        ax.add_patch(Circle(p, radii[k], facecolor=colors[k], edgecolor=edge, lw=0.5,
                            zorder=1 + order * 1e-3))
    if cell and view == "top":
        ax.plot(*corners[:, :2].T, color=INK, lw=1.0, zorder=3)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.set_axis_off()


def flat_view(x: np.ndarray, up: np.ndarray) -> np.ndarray:
    """``x`` turned about ``up``, which stays vertical, to its widest side: across, up and
    toward the reader."""
    up = up / np.linalg.norm(up)
    x = x - x.mean(axis=0)
    level = x - np.outer(x @ up, up)
    across = np.linalg.svd(level, full_matrices=False)[2][0]
    return x @ np.array([across, up, np.cross(across, up)]).T


def draw_bonds(ax, symbols, x, bonds, *, marked=(), pad_A: float = 0.7) -> None:
    """Balls and sticks of the points ``x`` (across, up, toward), the nearest last;
    the bonds in ``marked`` in the first color."""
    marked = {tuple(sorted(b)) for b in marked}
    for i, j in bonds:
        chosen = tuple(sorted((i, j))) in marked
        ax.plot(*x[[i, j], :2].T, color=SERIES[0] if chosen else "#9a9a9a",
                lw=4.0 if chosen else 2.0, zorder=2 + x[[i, j], 2].mean() * 1e-3,
                solid_capstyle="round")
    for i, s in enumerate(symbols):
        radius = 0.2 if s == "H" else 0.42 * covalent_radii[atomic_numbers[s]] ** 0.5 + 0.02
        ax.add_patch(Circle(x[i, :2], radius, facecolor=ELEMENTS.get(s, PALE), lw=0.6,
                            edgecolor="#6a6a6a", zorder=3 + x[i, 2] * 1e-3))
    low, high = x[:, :2].min(axis=0) - pad_A, x[:, :2].max(axis=0) + pad_A
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
    ax.set_axis_off()


def element_marks(symbols) -> list:
    """Handles of a legend that names the colors of ``symbols``."""
    return [Line2D([], [], ls="none", marker="o", markersize=6, markeredgecolor="#6a6a6a",
                   markeredgewidth=0.6, color=ELEMENTS.get(s, PALE), label=s)
            for s in sorted(set(symbols))]


def scale_bar(ax, length_A: float = 2.0) -> None:
    """A length at the lower left, below the picture."""
    x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
    ax.plot([x0, x0 + length_A], [y0 - 0.35, y0 - 0.35], color=INK, lw=2.0, clip_on=False)
    ax.annotate(f"{length_A:g} Å", (x0 + length_A, y0 - 0.35), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=7.5, annotation_clip=False)
