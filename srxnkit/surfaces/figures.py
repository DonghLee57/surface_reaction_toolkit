"""Pictures of adsorption candidates, seen from above the surface.

:func:`plot_sites` draws the outer layers with the periodic cell in black and
every site the slab has, colored by its symmetry orbit: the representative of
each orbit filled and named, the sites equivalent to it hollow.
:func:`plot_candidates` draws, per representative site, the molecule of every
candidate kept there in color and, in grey, the arrangements its site's
operations make equivalent to it -- what the multiplicity counts.

Needs matplotlib (the ``plot`` extra), imported only when a picture is drawn.
Works on any slab.  A slab of one element is drawn as its outer layers in
greys, sized by the spacing of the outermost layer; a slab of several (an
oxide, a passivated surface) as the atoms within :data:`DEPTH_A` of its top,
colored by element and sized by their covalent radii, the highest on top.
With ``per="candidate"`` every candidate gets a panel of its own, zoomed on
its site -- for a large molecule, whose starts on one site would hide one
another; :func:`plot_sites` shows the whole cell.  :func:`plot_structures`
draws any structures the same way, a panel each, the atoms an adsorbate is
made of (the fragments of a dissociated molecule, the atoms a surface
reaction moved) in color over the rest.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .adsorption_sites import slab_layers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from ase import Atoms

    from .candidates import AdsorptionCandidates

__all__ = ["plot_candidates", "plot_sites", "plot_structures"]

#: categorical colors in a fixed order, one per orbit or candidate
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647")
TEXT = "#191919"
MUTED = "#a8a8a8"
#: outermost layer first
LAYER_GREYS = ("#8c8c8c", "#c4c4c4", "#e6e6e6")
MARKER = {"top": "o", "bridge": "s", "hollow": "^", "dangling": "D", "group": "P"}
#: a slab of several elements is drawn this deep from its highest atom, A
DEPTH_A = 3.0
#: light tints by element, for the surface and the atoms of a molecule
ELEMENT_COLORS = {"H": "#f4f4f4", "C": "#8f8f8f", "N": "#8fb2ea", "O": "#f19c9c",
                  "Si": "#d8c48c", "Al": "#c9b8d8", "Ti": "#b8c4cc", "Hf": "#b8d0c4",
                  "Zr": "#b8d0c4", "F": "#b5e3a0", "Cl": "#9ed68b"}
OTHER_ELEMENT = "#c4c4c4"
#: a panel per candidate shows the molecule and this much around it, A, at
#: least :data:`MIN_ZOOM_A` either side of the site
ZOOM_MARGIN_A = 3.0
MIN_ZOOM_A = 6.0


def _plt():
    import matplotlib
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _in_plane(cell) -> np.ndarray:
    return np.asarray(cell, float)[:2, :2].T


def _frame(ax, corners, lo, hi):
    ax.plot(corners[:, 0], corners[:, 1], color="black", lw=1.6, zorder=20)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _elements(ax, slab, a, lo, hi):
    """The atoms within :data:`DEPTH_A` of the top, by element; their colors."""
    from matplotlib.patches import Circle

    from ..graphs.bonds import radii_of
    z = slab.positions[:, 2]
    shown = np.flatnonzero(z > z.max() - DEPTH_A)
    shown = shown[np.argsort(z[shown])]
    r = 1.2 * radii_of(slab.get_chemical_symbols())
    used = {}
    for i in shown:
        symbol = slab[int(i)].symbol
        color = used.setdefault(symbol, ELEMENT_COLORS.get(symbol, OTHER_ELEMENT))
        for m in (-1, 0, 1):
            for n in (-1, 0, 1):
                p = slab.positions[i, :2] + m * a[:, 0] + n * a[:, 1]
                if np.all(p > lo - r[i]) and np.all(p < hi + r[i]):
                    ax.add_patch(Circle(p, r[i], facecolor=color, edgecolor="#7a7a7a",
                                        lw=0.5, zorder=1 + float(z[i] - z.min()) / 100))
    return used


def _surface(ax, slab, n_layers=3, pad_A=2.6, window=None):
    """Outer layers (outermost darkest, on top), their periodic images around
    the cell -- or over ``window``, ``(lo, hi)`` corners in A -- and the cell
    in black; a slab of several elements by element (see the module
    docstring).  Returns the element colors used, or ``{}``."""
    from matplotlib.patches import Circle

    a = _in_plane(slab.cell)
    corners = np.array([[0.0, 0.0], a[:, 0], a[:, 0] + a[:, 1], a[:, 1], [0.0, 0.0]])
    lo, hi = corners.min(axis=0) - pad_A, corners.max(axis=0) + pad_A
    if window is not None:
        lo, hi = (np.asarray(w, float) for w in window)
    if len(set(slab.get_chemical_symbols())) > 1:
        used = _elements(ax, slab, a, lo, hi)
        _frame(ax, corners, lo, hi)
        return used
    layer = slab_layers(slab.positions[:, 2])
    layers = [np.flatnonzero(layer == k) for k in range(min(n_layers, layer.max() + 1))]
    outer = layers[0]
    if len(outer) > 1:
        spacing = float(slab.get_distances(outer[0], outer[1:], mic=True).min())
    else:
        spacing = float(min(np.linalg.norm(a[:, 0]), np.linalg.norm(a[:, 1])))
    radius = 0.34 * spacing
    for depth in range(len(layers) - 1, -1, -1):
        r = radius * (1.0 - 0.15 * depth)
        for i in layers[depth]:
            for m in (-1, 0, 1):
                for n in (-1, 0, 1):
                    p = slab.positions[i, :2] + m * a[:, 0] + n * a[:, 1]
                    if np.all(p > lo - r) and np.all(p < hi + r):
                        ax.add_patch(Circle(p, r, facecolor=LAYER_GREYS[min(depth, 2)],
                                            edgecolor="white", lw=0.8, zorder=5 - depth))
    _frame(ax, corners, lo, hi)
    return {}


def _element_handles(used):
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="none", marker="o", markersize=8, markerfacecolor=c,
                   markeredgecolor="#7a7a7a", label=f"{e} (surface)")
            for e, c in used.items()]


def plot_sites(result: AdsorptionCandidates, path: str | Path,
               site_names: Mapping[str, str] | None = None,
               title: str | None = None) -> str | Path:
    """Every site of the slab by orbit, the representatives named; saved to
    ``path``.  ``result`` is :func:`.candidates.adsorption_candidates`'s."""
    from matplotlib.lines import Line2D
    plt = _plt()

    names = site_names or {}
    reps = result.representatives
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    used = _surface(ax, result.slab)
    color = {s.orbit: SERIES[k % len(SERIES)] for k, s in enumerate(reps)}
    rep_ids = {id(s) for s in reps}
    for site in result.every_site:
        if id(site) in rep_ids or site.orbit not in color:
            continue
        ax.scatter(*site.position[:2], s=34, marker=MARKER.get(site.kind, "o"),
                   facecolor="white", edgecolor=color[site.orbit], lw=1.4, zorder=30)
    offsets = (((-10, 10), "right"), ((10, 10), "left"), ((10, -16), "left"),
               ((-10, -16), "right"))
    for k, site in enumerate(reps):
        ax.scatter(*site.position[:2], s=120, marker=MARKER.get(site.kind, "o"),
                   facecolor=color[site.orbit], edgecolor=TEXT, lw=1.0, zorder=31)
        offset, ha = offsets[k % len(offsets)]
        ax.annotate(names.get(site.label, site.label), site.position[:2], xytext=offset,
                    textcoords="offset points", fontsize=9, ha=ha, color=TEXT, zorder=32,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    handles = [Line2D([], [], ls="none", marker=MARKER.get(s.kind, "o"), markersize=8,
                      markerfacecolor=color[s.orbit], markeredgecolor=TEXT,
                      label=(f"{names[s.label]}  ({s.label}, " if s.label in names
                             else f"{s.label}  (") + f"{s.multiplicity} in the cell)")
               for s in reps]
    handles += [Line2D([], [], ls="none", marker="o", markersize=7,
                       markerfacecolor="white", markeredgecolor=TEXT,
                       label="equivalent site (same orbit, not computed)"),
                Line2D([], [], color="black", lw=1.6, label="periodic cell")]
    handles += _element_handles(used)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              frameon=False, fontsize=8.5, labelcolor=TEXT, ncol=1 if not used else 2)
    head = f"{title}: " if title else ""
    orbits = f"{len(reps)} symmetry orbit" + ("s" if len(reps) != 1 else "")
    ax.set_title(f"{head}{len(result.every_site)} sites in the cell, {orbits}",
                 fontsize=11, color=TEXT, loc="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _bonds(symbols, x):
    from ..graphs.bonds import bond_pairs
    return [(int(i), int(j)) for i, j in bond_pairs(np.asarray(x, float), symbols)]


def _molecule(ax, center, x, bonds, color, scale, lw, size, zorder, dashed=False,
              symbols=None):
    """``x`` relative to the site, drawn ``scale`` times its size about
    ``center``; atoms in their element's color when ``symbols`` are given,
    the highest drawn last."""
    x = np.asarray(x)
    p = center + scale * x[:, :2]
    style = (0, (2, 1.5)) if dashed else "-"
    for i, j in bonds:
        ax.plot(*p[[i, j]].T, color=color, lw=lw, ls=style, zorder=zorder,
                solid_capstyle="round")
    if np.ptp(p, axis=0).max() < 1e-3:   # every atom over the site: upright
        ax.scatter(*center, s=7 * size, facecolor="white", edgecolor=color, lw=2.0,
                   zorder=zorder - 2)
    if symbols is None:
        ax.scatter(*p.T, s=size, color=color, edgecolor="white", lw=0.6,
                   zorder=zorder + 1)
        return
    for i in np.argsort(x[:, 2]):
        ax.scatter(*p[i], s=size, color=ELEMENT_COLORS.get(symbols[i], OTHER_ELEMENT),
                   edgecolor=color, lw=1.0, zorder=zorder + 1 + float(x[i, 2]) / 100)


def plot_candidates(result: AdsorptionCandidates, path: str | Path,
                    site_names: Mapping[str, str] | None = None,
                    title: str | None = None, scale: float = 1.0, columns: int = 2,
                    per: str = "site") -> str | Path:
    """Per representative site, every candidate's molecule in color and the
    arrangements equivalent to it in grey; saved to ``path``.  ``scale``
    magnifies the molecules about their site (1 = true size).  ``per=
    "candidate"`` draws one panel per candidate instead, its atoms in their
    element colors."""
    if per == "candidate":
        return _plot_each(result, path, site_names, title, scale, max(columns, 3))
    if per != "site":
        raise ValueError(f"per={per!r}: 'site' or 'candidate'")
    from matplotlib.lines import Line2D
    plt = _plt()

    names = site_names or {}
    reps = result.representatives
    n = result.molecule_atoms
    rows = math.ceil(len(reps) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.4 * columns, 5.0 * rows), dpi=150,
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, site in zip(axes, reps, strict=False):
        _surface(ax, result.slab)
        center = site.position[:2]
        mine = result.on(site)
        handles = []
        for k, c in enumerate(mine):
            symbols = c.structure.get_chemical_symbols()[-n:]
            col = SERIES[k % len(SERIES)]
            bonds = _bonds(symbols, c.images[0])
            for image in c.images[1:]:
                _molecule(ax, center, image, bonds, MUTED, scale, 1.3, 14, 34, dashed=True)
            x = c.structure.positions[-n:] - site.position
            _molecule(ax, center, x, bonds, col, scale, 2.6, 30, 38)
            axis = "upright" if c.axis_deg is None else f"{c.axis_deg:.1f} deg"
            handles.append(Line2D([], [], color=col, lw=2.6, marker="o", markersize=5,
                                  label=f"{c.name}  {axis}  (x{c.multiplicity})"))
        handles.append(Line2D([], [], color=MUTED, lw=1.3, ls=(0, (2, 1.5)),
                              label="equivalent by the site's symmetry"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                  ncol=2, frameon=False, fontsize=8, labelcolor=TEXT)
        label = (f"{names[site.label]} ({site.label})" if site.label in names
                 else site.label)
        ax.set_title(f"{label}, {len(mine)} candidates", fontsize=10, color=TEXT,
                     loc="left")
    for ax in axes[len(reps):]:
        ax.axis("off")
    head = f"{title}: " if title else ""
    drawn = "" if scale == 1 else f" (molecules drawn {scale:g}x their size)"
    fig.suptitle(f"{head}{result.n_tried} placements tried -> {len(result.candidates)} "
                 f"symmetry-distinct, standing for {result.arrangements} in the "
                 f"cell{drawn}", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_each(result, path, site_names, title, scale, columns):
    from matplotlib.lines import Line2D
    plt = _plt()

    names = site_names or {}
    n = result.molecule_atoms
    rows = math.ceil(len(result.candidates) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.4 * rows), dpi=130,
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    used = {}
    for k, (ax, c) in enumerate(zip(axes, result.candidates, strict=False)):
        used = _surface(ax, result.slab) or used
        center = c.site.position[:2]
        symbols = c.structure.get_chemical_symbols()[-n:]
        bonds = _bonds(symbols, c.images[0])
        for image in c.images[1:]:
            _molecule(ax, center, image, bonds, MUTED, scale, 1.0, 6, 34, dashed=True)
        x = c.structure.positions[-n:] - c.site.position
        _molecule(ax, center, x, bonds, SERIES[0], scale, 1.8, 22, 38, symbols=symbols)
        reach = scale * max(float(np.abs(np.asarray(y)[:, :2]).max()) for y in c.images)
        half = max(reach + ZOOM_MARGIN_A, MIN_ZOOM_A)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        site = names.get(c.site.label, c.site.label)
        ax.set_title(f"{k:02d} {site}: {c.name} (x{c.multiplicity})", fontsize=9,
                     color=TEXT, loc="left")
    for ax in axes[len(result.candidates):]:
        ax.axis("off")
    molecule_elements = dict.fromkeys(
        result.candidates[0].structure.get_chemical_symbols()[-n:])
    handles = [Line2D([], [], color=SERIES[0], lw=1.8, label="candidate (bonds)"),
               Line2D([], [], color=MUTED, lw=1.0, ls=(0, (2, 1.5)),
                      label="equivalent by the site's symmetry"),
               Line2D([], [], color="black", lw=1.6, label="periodic cell")]
    handles += [Line2D([], [], ls="none", marker="o", markersize=7,
                       markerfacecolor=ELEMENT_COLORS.get(e, OTHER_ELEMENT),
                       markeredgecolor=SERIES[0], label=f"{e} (molecule)")
                for e in molecule_elements]
    handles += _element_handles(used)
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=8, labelcolor=TEXT)
    head = f"{title}: " if title else ""
    drawn = "" if scale == 1 else f" (molecules drawn {scale:g}x their size)"
    fig.suptitle(f"{head}{result.n_tried} placements tried -> {len(result.candidates)} "
                 f"symmetry-distinct, standing for {result.arrangements} in the "
                 f"cell{drawn}", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


#: surface atoms within this of an adsorbate atom are searched for its bonds, A
BOND_SEARCH_A = 3.0


def _adsorbate_view(structure, atoms):
    """The adsorbate atoms in one piece across the boundary, the surface atoms
    near them, and the bonds that touch the adsorbate, as ``(x, symbols,
    bonds, n_adsorbate)`` with the adsorbate first."""
    from ..numerics import minimum_image
    cell = np.asarray(structure.cell, float)
    pbc = structure.get_pbc()
    p = structure.positions
    x = [p[atoms[0]] + minimum_image(p[i] - p[atoms[0]], cell, pbc) for i in atoms]
    near = []
    others = [i for i in range(len(structure)) if i not in set(atoms)]
    away = minimum_image(p[others][:, None] - np.array(x)[None], cell, pbc)
    r = np.linalg.norm(away, axis=-1)
    for n, i in enumerate(others):
        k = int(np.argmin(r[n]))
        if r[n, k] < BOND_SEARCH_A:
            near.append(x[k] + away[n, k])
            atoms = [*atoms, i]
    x = np.array(x + near)
    symbols = [structure[int(i)].symbol for i in atoms]
    n = len(x) - len(near)
    bonds = [(i, j) for i, j in _bonds(symbols, x) if i < n or j < n]
    return x, symbols, bonds, n


def plot_structures(structures: Sequence[Atoms], adsorbates: Sequence, path: str | Path,
                    titles: Sequence[str] | None = None, title: str | None = None,
                    columns: int = 3, legend: Any = None) -> str | Path:
    """A panel per structure seen from above, zoomed on its adsorbate: the
    atoms of ``adsorbates[k]`` (indices into ``structures[k]``) in their
    element colors with their bonds, to each other and to the surface, the
    rest of the structure as the surface with the periodic cell in black.
    ``titles`` label the panels, ``legend`` adds a line under the figure."""
    from matplotlib.lines import Line2D
    plt = _plt()

    rows = math.ceil(len(structures) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.4 * rows), dpi=130,
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    used, elements = {}, {}
    for k, (ax, structure, atoms) in enumerate(zip(axes, structures, adsorbates,
                                                   strict=False)):
        atoms = [int(i) for i in atoms]
        rest = [i for i in range(len(structure)) if i not in set(atoms)]
        x, symbols, bonds, n = _adsorbate_view(structure, atoms)
        center = x[:n, :2].mean(axis=0)
        half = max(float(np.abs(x[:n, :2] - center).max()) + ZOOM_MARGIN_A, MIN_ZOOM_A)
        used = _surface(ax, structure[rest], window=(center - half, center + half)) or used
        for i, j in bonds:
            ax.plot(*x[[i, j], :2].T, color=SERIES[0], lw=1.8, zorder=37,
                    solid_capstyle="round")
        for i in sorted(range(n), key=lambda i: x[i, 2]):
            elements.setdefault(symbols[i], None)
            ax.scatter(*x[i, :2], s=34, color=ELEMENT_COLORS.get(symbols[i], OTHER_ELEMENT),
                       edgecolor=SERIES[0], lw=1.2, zorder=39 + float(x[i, 2]) / 100)
        if titles is not None:
            ax.set_title(titles[k], fontsize=9, color=TEXT, loc="left")
    for ax in axes[len(structures):]:
        ax.axis("off")
    handles = [Line2D([], [], color=SERIES[0], lw=1.8, label="bonds of the adsorbate"),
               Line2D([], [], color="black", lw=1.6, label="periodic cell")]
    handles += [Line2D([], [], ls="none", marker="o", markersize=7,
                       markerfacecolor=ELEMENT_COLORS.get(e, OTHER_ELEMENT),
                       markeredgecolor=SERIES[0], label=f"{e} (adsorbate)")
                for e in elements]
    handles += _element_handles(used)
    if legend:
        handles.append(Line2D([], [], ls="none", label=legend))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=8, labelcolor=TEXT)
    if title:
        fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path
