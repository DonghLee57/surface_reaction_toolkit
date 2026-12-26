"""2D drawings of reaction-network states and routes (RDKit SVG).

A network state is a bond graph; this draws it as a structural formula:

* :func:`state_svg` -- one state, the bonds a step breaks in red and the
  bonds it forms in green;
* :func:`path_svgs` -- every state along a route of a
  :class:`~srxnkit.networks.ReactionNetwork`
  (:meth:`~.ReactionNetwork.path`, replayed on one set of atom ids by
  :meth:`~.ReactionNetwork.replay`), each panel highlighting the bonds the
  previous step formed and the next step breaks;
* :func:`paths_html` -- named routes as one self-contained page, light and
  dark.

A hydrogen bond (a state's ``contacts``) is drawn as RDKit's hydrogen bond.

Bond orders come from
:func:`~srxnkit.reactions.bond_orders`: the graph has
none, so double bonds, metal multiple bonds and dative bonds are one
consistent Lewis assignment, not a measurement.  Hydrogens are drawn only on
heteroatoms and metals (``hydrogens="all"`` draws every one).  On a surface
network, only the atoms that are not framework and the framework atoms bonded
to them are drawn.

Needs RDKit (``pip install rdkit``), imported when a drawing is made.
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

from ..reactions import (
    NetworkState,
    bond_orders,
    dative_donor,
    hill_formula,
    molecules_of,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .enumeration import ReactionNetwork

__all__ = ["BREAK_COLOR", "FAMILY_NAMES", "FORM_COLOR", "path_svgs",
           "paths_html", "state_svg"]

#: highlight colors (RGB 0-1): bonds a step breaks and bonds it forms
BREAK_COLOR = (0.86, 0.22, 0.20)
FORM_COLOR = (0.15, 0.62, 0.35)
#: readable names of the reaction families
FAMILY_NAMES = {
    "molecular_adsorption": "adduct on the surface",
    "dissociative_adsorption": "dissociative adsorption",
    "ligand_exchange": "ligand exchange",
    "hydrogen_transfer": "proton transfer",
    "ligand_protonation": "ligand protonation",
    "hydrogen_bond_adsorption": "hydrogen-bonded physisorption",
    "contact_exchange": "exchange across the hydrogen bond",
    "association": "Lewis adduct",
    "dissociation": "dissociation",
    "bond_metathesis": "sigma-bond metathesis",
    "addition_12": "1,2-addition",
    "elimination_12": "1,2-elimination",
}


def _rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError as exc:      # pragma: no cover - depends on the environment
        raise ImportError("drawing network states needs RDKit: pip install rdkit") from exc
    return Chem, rdDepictor, rdMolDraw2D




def _drawn_atoms(state: NetworkState, framework, hydrogens: str) -> list:
    sym, nb = state.symbols, state.neighbors
    framework = frozenset(framework or ())
    if framework:
        mobile = {i for i, _ in state.atoms if i not in framework}
        shown = mobile | {j for i in mobile for j in nb[i] if j in framework}
    else:
        shown = {i for i, _ in state.atoms}
    if hydrogens == "all":
        return sorted(shown)
    keep = []
    for i in sorted(shown):
        if sym[i] != "H":
            keep.append(i)
        elif (not nb[i] or any(sym[j] != "C" for j in nb[i])):
            keep.append(i)        # on N, O, a metal, another H, or alone
    return keep


def _to_mol(state: NetworkState, atoms: list):
    Chem, _, _ = _rdkit()
    sym, nb = state.symbols, state.neighbors
    orders = bond_orders(state)
    kept = set(atoms)
    rw, index = Chem.RWMol(), {}
    for i in atoms:
        a = Chem.Atom(sym[i])
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(sum(1 for j in nb[i] if sym[j] == "H" and j not in kept))
        index[i] = rw.AddAtom(a)
    kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (i, j), k in sorted(orders.items()):
        if i not in index or j not in index:
            continue
        if k == "dative":
            d = dative_donor(state, (i, j))
            rw.AddBond(index[d], index[j if d == i else i], Chem.BondType.DATIVE)
        else:
            rw.AddBond(index[i], index[j], kinds[k])
    for i, j in sorted(state.contacts):
        if i in index and j in index:
            rw.AddBond(index[i], index[j], Chem.BondType.HYDROGEN)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol, index


def _formula(state: NetworkState, framework) -> str:
    """The molecules of a gas state; on a surface, ``*X`` for what the slab
    holds (``X`` its atoms that are not framework) and the free molecules."""
    if not framework:
        return " + ".join(molecules_of(state))
    sym, out = state.symbols, []
    for piece in state.components():
        own = [sym[i] for i in piece if i not in framework]
        if piece & framework:
            out.insert(0, "*" + hill_formula(own) if own else "*")
        else:
            out.append(hill_formula(own))
    return " + ".join(out)


def state_svg(state: NetworkState, *, breaking: Iterable[tuple] = (),
              formed: Iterable[tuple] = (), framework: Iterable[int] = (),
              hydrogens: str = "heteroatoms", width: int = 330,
              height: int = 250) -> str:
    """The state as an SVG structural formula; ``breaking`` / ``formed``
    (atom-id pairs) highlighted in :data:`BREAK_COLOR` / :data:`FORM_COLOR`.
    Black lines and labels are written as ``currentColor``, so the drawing
    takes the text color of the page around it (light or dark)."""
    _, rdDepictor, rdMolDraw2D = _rdkit()
    mol, index = _to_mol(state, _drawn_atoms(state, framework, hydrogens))
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    bonds, bond_colors, atoms, atom_colors = [], {}, [], {}
    for pairs, color in ((formed, FORM_COLOR), (breaking, BREAK_COLOR)):
        for i, j in pairs:
            if i not in index or j not in index:
                continue
            b = mol.GetBondBetweenAtoms(index[i], index[j])
            if b is not None:
                bonds.append(b.GetIdx())
                bond_colors[b.GetIdx()] = color
            for a in (index[i], index[j]):
                atoms.append(a)
                atom_colors[a] = color
    drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.6
    opts.fixedBondLength = 22
    opts.padding = 0.08
    opts.highlightBondWidthMultiplier = 10
    opts.updateAtomPalette({7: (0.25, 0.45, 0.95), 8: (0.90, 0.30, 0.30)})
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=atoms,
                                       highlightBonds=bonds,
                                       highlightAtomColors=atom_colors,
                                       highlightBondColors=bond_colors)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = svg[svg.index("<svg"):]
    return svg.replace("#000000", "currentColor")


def path_svgs(network: ReactionNetwork, key: str, **draw) -> list:
    """Panels for the route to ``key``: ``[{"svg", "formula", "family",
    "label"}, ...]``, the first the root (no family).  Each panel highlights
    the bonds the previous step formed and the next step breaks; a by-product
    is drawn as it leaves (before it is released to the gas).  ``draw`` goes
    to :func:`state_svg` (``framework`` defaults to the network's)."""
    draw.setdefault("framework", network.framework)
    steps = network.replay(network.path(key))
    shown = [steps[0][2]] + [moved for _, _, _, moved, _ in steps] if steps else \
        [network.states[network.root]]
    formed = [()] + [moved.bonds - before.bonds for _, _, before, moved, _ in steps]
    breaking = [before.bonds - moved.bonds for _, _, before, moved, _ in steps] + [()]
    # after a release the next step starts from the released state; its
    # broken bonds are drawn on the moved state, whose ids are the same
    panels = []
    for n, st in enumerate(shown):
        panel = {"svg": state_svg(st, breaking=breaking[n], formed=formed[n], **draw),
                 "formula": _formula(st, frozenset(draw["framework"] or ()))}
        if n:
            fam, label = steps[n - 1][0], steps[n - 1][1]
            panel.update(family=fam, label=label)
        panels.append(panel)
    return panels


_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root {{ --bg:#f6f7f5; --surface:#fff; --fg:#1d2421; --muted:#5d6963; --line:#d7ddd9;
  --accent:#2f6f62; --break:#db3833; --form:#26a05a; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141917; --surface:#1c2320;
  --fg:#e3e9e6; --muted:#98a59f; --line:#2f3a36; --accent:#7cc4b2; color-scheme:dark }} }}
body {{ margin:0; background:var(--bg); color:var(--fg);
  font:15px/1.6 system-ui, sans-serif; padding:32px max(16px, 3vw) }}
main {{ max-width:1120px; margin:0 auto; display:grid; gap:20px }}
h1 {{ font-size:1.6rem; margin:0 }} h2 {{ font-size:1rem; margin:0; padding:12px 16px 0 }}
.legend {{ color:var(--muted); font-size:.85rem; display:flex; gap:20px; flex-wrap:wrap }}
.legend i {{ display:inline-block; width:22px; height:6px; border-radius:3px;
  margin-right:6px; vertical-align:middle }}
.route {{ background:var(--surface); border:1px solid var(--line); border-radius:6px; min-width:0 }}
.scheme {{ display:flex; align-items:center; gap:4px; overflow-x:auto; padding:8px 12px 14px }}
figure {{ margin:0; flex:0 0 auto; display:grid; justify-items:center }}
figure div {{ width:{width}px; max-width:78vw }} figure svg {{ width:100%; height:auto; display:block }}
figcaption, .lbl {{ font-family:ui-monospace, monospace; font-size:.72rem; color:var(--muted);
  text-align:center }}
.arrow {{ flex:0 0 auto; width:128px; display:grid; justify-items:center; gap:4px; text-align:center }}
.fam {{ font-size:.82rem; font-weight:600; color:var(--accent) }}
.arrow svg path {{ fill:none; stroke:var(--accent); stroke-width:1.8; stroke-linecap:round }}
</style></head><body><main><h1>{title}</h1>
<div class="legend"><span><i style="background:var(--break)"></i>broken in the next step</span>
<span><i style="background:var(--form)"></i>formed in the previous step</span></div>
{routes}</main></body></html>"""


def paths_html(network: ReactionNetwork, routes: dict, *,
               title: str = "Reaction routes", family_names: dict | None = None,
               **draw) -> str:
    """A self-contained HTML page of ``routes`` -- ``{heading: state key}`` --
    each drawn by :func:`path_svgs` as a scheme with the family and the bond
    change on every arrow."""
    names = dict(FAMILY_NAMES, **(family_names or {}))
    width = int(draw.get("width", 330))
    blocks = []
    for heading, key in routes.items():
        parts = []
        for n, panel in enumerate(path_svgs(network, key, **draw)):
            if n:
                parts.append(
                    '<div class="arrow"><span class="fam">'
                    f'{html.escape(names.get(panel["family"], panel["family"]))}</span>'
                    '<svg viewBox="0 0 64 14" width="72" height="16" aria-hidden="true">'
                    '<path d="M2 7h54"/><path d="M50 2l8 5-8 5"/></svg>'
                    f'<span class="lbl">{html.escape(panel["label"])}</span></div>')
            parts.append(f'<figure><div>{panel["svg"]}</div>'
                         f'<figcaption>{html.escape(panel["formula"])}</figcaption></figure>')
        blocks.append(f'<section class="route"><h2>{html.escape(heading)}</h2>'
                      f'<div class="scheme">{"".join(parts)}</div></section>')
    return _PAGE.format(title=html.escape(title), width=width, routes="\n".join(blocks))
