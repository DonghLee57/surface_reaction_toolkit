"""DIPAS on hydroxylated SiO2: the states its half-reaction network reaches
in two steps, before anything is relaxed.

    python examples/studies/aminosilane_on_silica/run.py

The slab is beta-cristobalite(111) with every surface O capped by H (16
silanols in a 2x2 cell of 20.3 A, the lower half held); the molecule is
diisopropylaminosilane, H3Si-N(iPr)2, in its lowest gas conformer
(``structures/``).  :func:`~srxnkit.networks.half_reaction_network` asks
what bonds can form and break: the families of a protonolysis half-reaction
(DIPAS has a Si center, so it is not treated as an organic molecule) --
DIPAS's Si as an adduct on a silanol O, its Si-N or Si-H bond split across
a silanol O and the Si under it, ligand exchange with a silanol H, which
sends HN(iPr)2 or H2 to the gas, and transfer of that H between silanols --
two steps deep, every state one per set of placements the slab's symmetry
makes equivalent.  Each state's structure is built from its parent's
(:func:`~srxnkit.geometry.network_structures`) and written to
``runs/half_reaction_network/``: ``states/``, ``states.extxyz``,
``states.md`` and ``states.png``.

Checks, written to ``verification.md`` there:

* every state conserves atoms (the network's own verdict);
* every built structure has its state's bonds;
* the protonolysis product the studies of aminosilanes on OH-terminated
  oxides report is reached: SiH3 on a surface O and diisopropylamine in the
  gas (on hydroxylated SiO2: RSC Adv. 7, 22672 (2017));

and two notes on what the network does not hold: a hydrogen-bonded
precursor, N...H-O (the families of an organic molecule have it, those of a
precursor with a center do not), and the Si of the adduct with five bonds.
"""

from __future__ import annotations

from pathlib import Path

from ase.io import read, write

from srxnkit.geometry import network_structures
from srxnkit.networks import half_reaction_network
from srxnkit.surfaces import plot_structures

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "structures"
OUT = HERE.parents[2] / "runs" / "half_reaction_network"
MAX_DEPTH = 2
TITLE = "DIPAS on hydroxylated SiO2"


def _route(network, key) -> str:
    steps, parent = [], network.root
    for k in network.path(key):
        edge = next(e for e in network.edges if e.source == parent and e.target == k)
        steps.append(edge.label)
        parent = k
    return " ; ".join(steps)


def _molecule_si(network, key, n_slab):
    st = network.states[key]
    return [i for i, s in st.atoms if s == "Si" and i >= n_slab]


def main() -> None:
    slab = read(SOURCE / "slab.extxyz")
    dipas = read(SOURCE / "dipas.extxyz")
    network = half_reaction_network(slab, dipas, group="O-H", max_depth=MAX_DEPTH)
    built = network_structures(network, slab, {dipas.get_chemical_formula(): dipas})
    keys = [k for k in network.states if k != network.root]

    each = OUT / "states"
    each.mkdir(parents=True, exist_ok=True)
    for old in each.glob("*.extxyz"):
        old.unlink()
    lines = [(f"{TITLE}: {len(keys)} states within {MAX_DEPTH} steps of the clean "
             f"surface (`half_reaction_network`), each one per set of placements "
             f"the slab's symmetry makes equivalent.  `paths` is the number of "
             f"placements of the last step that led to it; `mobile atoms` are "
             f"what is not the oxide framework: what is left of DIPAS and every "
             f"silanol H of both faces (32 on the clean slab)."), "",
             "| state | mobile atoms | gas | depth | route | paths | bonds wrong in the guess |",
             "|---|---|---|---|---|---|---|"]
    structures, adsorbates, titles, frames = [], [], [], []
    for key in keys:
        name = network.names[key]
        st = network.states[key]
        b = built[key]
        gas = ", ".join(f"{n:+d} {f}" for f, n in st.gas)
        edge = next(e for e in network.edges if e.target == key
                    and e.source == network.parents[key])
        route = _route(network, key)
        atoms = b["atoms"].copy()
        atoms.calc = None
        atoms.info = dict(state=name, gas=gas, route=route, depth=len(network.path(key)),
                          paths=edge.paths, mismatched=b["mismatched"])
        write(each / f"{name}.extxyz", atoms, format="extxyz")
        frames.append(atoms)
        lines.append(f"| {name} | {st.adsorbate_formula(network.framework)} | {gas} | "
                     f"{len(network.path(key))} | {route} | {edge.paths} | "
                     f"{b['mismatched']} |")
        index = {i: k for k, i in enumerate(b["ids"])}
        structures.append(b["atoms"])
        adsorbates.append([index[i] for i in b["changed"]])
        titles.append(f"{name}: {edge.label}"[:70])
    write(OUT / "states.extxyz", frames, format="extxyz")
    (OUT / "states.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_structures(structures, adsorbates, OUT / "states.png", titles,
                    f"{TITLE}: the half-reaction network, {len(keys)} states in "
                    f"{MAX_DEPTH} steps (atoms whose bonds changed in color)")

    rows = []
    balance = next(v for v in network.verdicts if v.id == "law.atom_balance")
    rows.append(("PASS" if balance.severity.name == "PASS" else "FAIL", balance.summary))
    wrong = [network.names[k] for k in keys if built[k]["mismatched"]]
    rows.append(("FAIL" if wrong else "PASS",
                 "every built structure has its state's bonds"
                 + (f" -- not {wrong}" if wrong else "")))
    n_slab = len(slab)
    product = [network.names[k] for k in keys
               if dict(network.states[k].gas).get("C6H15N") == 1
               and any(sorted(network.states[k].symbols[j]
                              for j in network.states[k].neighbors[si])
                       == ["H", "H", "H", "O"]
                       for si in _molecule_si(network, k, n_slab))]
    rows.append(("PASS" if product else "FAIL",
                 (f"the protonolysis product, O-SiH3 on the surface with HN(iPr)2 in "
                 f"the gas, is reached: {product}")))
    contacts = [network.names[k] for k in keys if network.states[k].contacts]
    rows.append(("NOTE", (f"states held by a hydrogen bond: {contacts or 'none'} -- the "
                 f"N...H-O hydrogen-bonded precursor is not a state of this network; "
                 f"the first step is the Si-O adduct instead")))
    first = next(k for k in keys if network.names[k] == "S1")
    five = [len(network.states[first].neighbors[si])
            for si in _molecule_si(network, first, n_slab)]
    rows.append(("NOTE", (f"the adduct S1 bonds DIPAS's Si to a silanol O: Si with "
                 f"{five[0]} bonds (pentacoordinate), a guess the relaxation keeps or "
                 f"undoes")))
    text = [f"# {TITLE}: half-reaction network, checks", ""]
    text += [f"- {tag}: {line}" for tag, line in rows]
    (OUT / "verification.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    if any(tag == "FAIL" for tag, _ in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
