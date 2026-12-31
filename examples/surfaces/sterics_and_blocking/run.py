"""Quantitative surface sterics, site spacing, precursor blocking, and msdep handoff.

    python examples/surfaces/sterics_and_blocking/run.py [--out DIR] [--quick]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc100, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import write

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import BAD, GOOD, MUTED, SERIES, bar_values, panels

from srxnkit.atoms import minimum_energy_path, relax_to_minimum
from srxnkit.export import build_handoff, validate_handoff
from srxnkit.export.msdep_handoff import path_fields, species_room
from srxnkit.graphs import StructureRoles, attach_roles, read_roles
from srxnkit.paths import NEBSettings
from srxnkit.saddles import FollowingSettings
from srxnkit.surfaces import (
    as_sites,
    evaluate_precursor_blocking,
    find_groups,
)
from srxnkit.surfaces.site_statistics import site_spacing
from srxnkit.surfaces.sterics import pairwise_exclusion_radius

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])


def silyl_species() -> dict[str, tuple[Atoms, int]]:
    """Four surface/precursor species ordered from compact to bulky."""
    h_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    methyl = molecule("CH3")
    # Trimethylsilyl fragment -Si(CH3)3 (Si at index 0)
    tms = Atoms(
        "SiC3H9",
        positions=[
            [0.00, 0.00, 0.00],
            [1.52, 0.00, 1.08], [-0.76, 1.32, 1.08], [-0.76, -1.32, 1.08],
            [2.45, 0.00, 0.50], [1.52, 0.89, 1.71], [1.52, -0.89, 1.71],
            [-1.22, 2.12, 0.50], [-1.53, 1.32, 1.85], [0.01, 1.50, 1.83],
            [-1.22, -2.12, 0.50], [0.01, -1.50, 1.83], [-1.53, -1.32, 1.85],
        ],
    )
    # Intact aminosilane Me3Si-N(CH3)2 (Si at index 0, extra -NMe2 leaving group below)
    intact = tms + Atoms(
        "NC2H6",
        positions=[
            [0.00, 0.00, -1.74],
            [1.22, 0.35, -2.45], [-1.22, -0.35, -2.45],
            [1.98, -0.40, -2.28], [1.05, 0.42, -3.53], [1.58, 1.32, -2.10],
            [-1.98, 0.40, -2.28], [-1.05, -0.42, -3.53], [-1.58, -1.32, -2.10],
        ],
    )
    return {"H": (h_atom, 0), "CH3": (methyl, 0), "SiMe3": (tms, 0),
            "Me3SiNMe2": (intact, 0)}


def disordered_hydroxyl_slab(seed: int = 4) -> tuple[Atoms, Atoms]:
    """A 4x4 silica-like hydroxylated sheet with jittered sites, bare and partially inhibited."""
    rng = np.random.default_rng(seed)
    n_side, pitch = 4, 4.3
    cell = [[n_side * pitch, 0.0, 0.0], [0.8 * pitch, n_side * pitch * 0.96, 0.0],
            [0.0, 0.0, 18.0]]
    slab = Atoms(cell=cell, pbc=(True, True, False))
    sub_idx, grp_idx = [], []
    for ix in range(n_side):
        for iy in range(n_side):
            jitter = rng.uniform(-0.32, 0.32, size=2)
            xy = ix * np.array([pitch, 0.0]) + iy * np.array([0.2 * pitch, pitch * 0.96]) + jitter
            base = len(slab)
            slab += Atoms("SiOH", positions=[
                [xy[0], xy[1], 2.0],
                [xy[0], xy[1], 3.63],
                [xy[0] + 0.28, xy[1] + 0.10, 4.55],
            ])
            sub_idx.append(base)
            grp_idx.extend([base + 1, base + 2])

    bare = attach_roles(slab.copy(), StructureRoles.from_atoms(
        {"substrate": sub_idx, "reactive_group": grp_idx}))

    # Replace 6 of the 16 silanol hydrogens with -SiMe3 inhibitor groups
    tms, _ = silyl_species()["SiMe3"]
    inhibited = slab.copy()
    chosen_sites = (0, 2, 5, 7, 10, 13)
    remove_h = sorted([3 * k + 2 for k in chosen_sites], reverse=True)
    o_positions = [inhibited.positions[3 * k + 1].copy() for k in chosen_sites]
    for h_idx in remove_h:
        del inhibited[h_idx]

    # Classify surviving original atoms before appending inhibitor fragments
    n_base = len(inhibited)
    syms = inhibited.get_chemical_symbols()
    new_sub = [i for i in range(n_base) if syms[i] == "Si"]
    inhib_o = []
    free_grp = []
    for i in range(n_base):
        if syms[i] == "O":
            has_h = (i + 1 < n_base and syms[i + 1] == "H")
            if has_h:
                free_grp.extend([i, i + 1])
            else:
                inhib_o.append(i)

    inhib_groups = {}
    all_inhib = list(inhib_o)
    for k, o_pos in enumerate(o_positions):
        start = len(inhibited)
        frag = tms.copy()
        frag.translate(o_pos + np.array([0.0, 0.0, 1.65]))
        inhibited += frag
        ids = [inhib_o[k], *range(start, len(inhibited))]
        inhib_groups[f"tms_{k}"] = ids
        all_inhib.extend(range(start, len(inhibited)))

    inhibited = attach_roles(inhibited, StructureRoles.from_atoms(
        {"substrate": new_sub, "reactive_group": free_grp, "inhibitor": all_inhib},
        groups=inhib_groups,
    ))
    return bare, inhibited


def ticl4_molecule() -> Atoms:
    d = 2.17 / np.sqrt(3.0)
    return Atoms("TiCl4", positions=[
        [0.0, 0.0, 0.0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]
    ])


def build_verified_handoff(out_dir: Path, quick: bool) -> dict:
    """Compute one real EMT step with vibrations, add two defective controls, and build handoff."""
    slab = fcc100("Cu", size=(2, 2, 3), vacuum=6.0)
    spacing = float(slab.cell[0, 0]) / 2.0
    held = list(range(len(slab)))  # hold substrate so 3-DOF adatom modes run in milliseconds

    def endpoint(x_pos: float) -> dict:
        atoms = slab.copy()
        add_adsorbate(atoms, "Cu", 1.75, position=(x_pos, 0.5 * spacing))
        atoms.info.pop("adsorbate_info", None)
        atoms.set_constraint(FixAtoms(indices=held))
        return relax_to_minimum(atoms, EMT(), settings=FollowingSettings(fmax=0.01),
                                verify=True)

    is_run = endpoint(0.5 * spacing)
    fs_run = endpoint(1.5 * spacing)
    path_run = minimum_energy_path(
        is_run["atoms"], fs_run["atoms"], EMT(),
        settings=NEBSettings(n_images=5, fmax=0.04), verify=True, descend=True
    )

    work = out_dir / "structures"
    is_path = work / "handoff_is.extxyz"
    ts_path = work / "handoff_ts.extxyz"
    tms_path = work / "species_tms.extxyz"
    write(is_path, is_run["atoms"], format="extxyz")
    write(ts_path, path_run["atoms"], format="extxyz")
    write(tms_path, silyl_species()["SiMe3"][0], format="extxyz")

    good_step = dict(
        path_fields(path_run, is_run, fs_run),
        step_id="cu_adatom_hop",
        channel="adsorption",
        mechanism_tag="other",
        mechanism_detail="hollow_to_hollow_hop",
        provenance="srxnkit EMT benchmark",
        ts_xyz_path="structures/handoff_ts.extxyz",
        changed_bonds=None,
    )
    second_order = dict(
        good_step,
        step_id="rejected_second_order_saddle",
        channel="decomp",
        mechanism_tag="beta_h_imine",
        vib_ts_cm_inv=[-380.0, -145.0, 190.0],
    )
    uncomputed = dict(
        step_id="graph_only_uncomputed",
        channel="a_exchange",
        mechanism_tag="protonolysis",
        provenance="bond graph enumeration",
        reactant_species=["OH*"],
        product_species=["O-TiCl3*"],
        gas_byproducts=["HCl"],
        not_computed_reason="enumerated from bond graph only",
    )

    request = dict(
        system="Cu(100) & silylated silica handoff demo",
        precursor="TiCl4",
        reactant="H2O",
        surface_model="4x4 disordered silanol + Cu(100)",
        level_of_theory="ASE EMT + steric geometry",
        provenance="examples/surfaces/sterics_and_blocking",
        steps=[good_step, second_order, uncomputed],
        species=[dict(name="SiMe3", xyz="structures/species_tms.extxyz", binding=0)],
    )
    handoff = build_handoff(request, base=out_dir)
    if quick:
        assert not validate_handoff(handoff)
    return handoff


def draw_sterics_figure(steric_rows: list[dict], curves: dict[str, tuple], spacing):
    fig, (ax_r, ax_g) = panels(1, 2, (7.6, 3.1))
    for idx, (name, (dist, clear)) in enumerate(curves.items()):
        ax_r.plot(dist, clear, color=SERIES[idx], label=name)
    ax_r.set_title("a  Pairwise orientational clearance f(r)")
    ax_r.set_xlabel("Anchor separation r (Å)")
    ax_r.set_ylabel("Clash-free orientation fraction")
    ax_r.set_ylim(-0.04, 1.06)
    ax_r.grid(axis="y")
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=4)

    ax_g.plot(spacing.distances_A, spacing.pair_correlation, color=SERIES[0],
              label="Disordered silanols")
    ax_g.axhline(1.0, color=MUTED, linestyle="--", linewidth=1.0, label="Uniform random g(r)=1")
    ax_g.set_title(f"b  Site spacing g(r) ({spacing.density_nm2:.2f} sites/nm²)")
    ax_g.set_xlabel("In-plane distance r (Å)")
    ax_g.set_ylabel("Pair correlation g(r)")
    ax_g.grid(axis="y")
    ax_g.set_ylim(top=1.35 * max(spacing.pair_correlation))
    ax_g.legend(loc="upper right")
    return fig


def draw_blocking_and_handoff(inhibited: Atoms, blocking, handoff: dict):
    fig, (ax_m, ax_h) = panels(1, 2, (7.6, 3.1))
    roles = read_roles(inhibited) or StructureRoles.from_atoms({})
    inhib_o = [i for i in roles.of("inhibitor") if inhibited.symbols[i] == "O"]
    if inhib_o:
        xy = inhibited.positions[inhib_o, :2]
        ax_m.scatter(xy[:, 0], xy[:, 1], s=140, color=SERIES[0], alpha=0.45,
                     edgecolors=SERIES[0], label="Inhibitor (-SiMe₃)")
    open_xy = np.array([s.position[:2] for s in blocking.per_site_status if s.accessible])
    shut_xy = np.array([s.position[:2] for s in blocking.per_site_status if not s.accessible])
    if len(shut_xy):
        ax_m.scatter(shut_xy[:, 0], shut_xy[:, 1], s=65, marker="x", color=BAD,
                     linewidths=1.8, label="Blocked free OH")
    if len(open_xy):
        ax_m.scatter(open_xy[:, 0], open_xy[:, 1], s=65, marker="o", color=GOOD,
                     label="Accessible free OH")
    ax_m.set_title(f"a  TiCl₄ blocking efficiency: {100 * blocking.blocking_efficiency:.1f}%")
    ax_m.set_xlabel("x (Å)")
    ax_m.set_ylabel("y (Å)")
    ax_m.set_ylim(top=ax_m.get_ylim()[1] + 5.0)      # room for the legend
    ax_m.legend(loc="upper right")

    steps = handoff["reactions"]
    labels = ["1st-order\nsaddle", "2nd-order\n(rejected)", "Graph only\n(uncomputed)"]
    vals = [float(s["Ea_fwd_eV"] or 0.0) for s in steps]
    cols = [GOOD if s["converged"] else BAD for s in steps]
    bars = ax_h.bar(labels, vals, color=cols, width=0.5)
    tags = ["PASS" if s["converged"] else s["verdict"]["status"] for s in steps]
    bar_values(ax_h, bars, tags)
    ax_h.set_ylim(0.0, max(vals) * 1.32 + 0.05)
    ax_h.set_title("b  Handoff step audit (srxnkit.export)")
    ax_h.set_ylabel("Forward barrier (eV)")
    ax_h.grid(axis="y")
    return fig


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    bundle = Bundle(NAME, "Surface sterics, site spacing, and verified kinetics handoff", args)

    n_ori = 120 if args.quick else 360
    steric_rows, curves = [], {}
    for label, (mol, bind) in silyl_species().items():
        room = species_room(label, mol, bind, n_orientations=n_ori, seed=3)
        pair = pairwise_exclusion_radius(mol, binding_a=bind,
                                         n_orientations=n_ori, n_distances=64, seed=3)
        curves[label] = (pair.distances_A, pair.clear_fractions)
        steric_rows.append(room)

    bare, inhibited = disordered_hydroxyl_slab()
    bundle.structure("bare_disordered_silanols", bare)
    bundle.structure("inhibited_silanols", inhibited)

    bare_groups = find_groups(bare, "O-H", side="top")
    bare_sites = as_sites(bare_groups, bare)
    spacing = site_spacing([s.position for s in bare_sites], bare.cell[:],
                           r_max_A=9.0, n_bins=18)

    precursor = ticl4_molecule()
    bare_block = evaluate_precursor_blocking(
        bare, bare_groups, precursor, orientation_tries=18 if args.quick else 36, seed=1
    )
    free_groups = [g for g in find_groups(inhibited, "O-H", side="top")]
    inhib_block = evaluate_precursor_blocking(
        inhibited, free_groups, precursor, orientation_tries=18 if args.quick else 36, seed=1
    )

    handoff = build_verified_handoff(bundle.out, args.quick)
    # Register structures written for handoff so manifest tracks every file cleanly
    for extra in ("structures/handoff_is.extxyz", "structures/handoff_ts.extxyz",
                  "structures/species_tms.extxyz"):
        bundle.path(extra)
    bundle.path("data/handoff.json").write_text(
        json.dumps(handoff, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )

    radii = [r["R_eff_A"] for r in steric_rows]
    bundle.check("sterics.monotonic_radius",
                 radii == sorted(radii) and len(set(radii)) == len(radii),
                 "effective B2 exclusion radius grows strictly from H to intact Me3SiNMe2",
                 value=radii[-1] - radii[0], expected="strictly increasing")
    bundle.check("blocking.inhibitor_reduces_access",
                 inhib_block.blocking_efficiency > bare_block.blocking_efficiency,
                 "adsorbed -SiMe3 inhibitors increase TiCl4 steric blocking efficiency",
                 value=inhib_block.blocking_efficiency,
                 expected=f"> {bare_block.blocking_efficiency:.3f}")
    problems = validate_handoff(handoff)
    conv_flags = [s["converged"] for s in handoff["reactions"]]
    bundle.check("handoff.schema_and_audit",
                 not problems and conv_flags == [True, False, False],
                 "handoff schema validates and accepts only the true 1st-order saddle",
                 value=sum(conv_flags), expected="1 converged, 2 rejected")

    bundle.figure("fig1_sterics_and_spacing",
                  draw_sterics_figure(steric_rows, curves, spacing),
                  "Pairwise steric clearance f(r) and disordered silanol pair correlation g(r).")
    bundle.figure("fig2_blocking_and_handoff",
                  draw_blocking_and_handoff(inhibited, inhib_block, handoff),
                  "Spatial TiCl4 blocking map and msdep handoff convergence audit.")

    bundle.say("Species steric primitives", markdown_table(steric_rows))
    bundle.say(
        "Site spacing & precursor blocking",
        f"Disordered slab carries {spacing.density_nm2:.2f} OH/nm² "
        f"(nearest neighbor {min(spacing.nearest_A):.2f} Å). "
        f"Six `-SiMe3` inhibitors raise `TiCl4` blocking efficiency from "
        f"{100 * bare_block.blocking_efficiency:.1f}% to "
        f"{100 * inhib_block.blocking_efficiency:.1f}%.",
    )

    return bundle.close(
        results={
            "species_sterics": steric_rows,
            "site_density_nm2": spacing.density_nm2,
            "min_site_distance_A": min(spacing.nearest_A),
            "bare_blocking_efficiency": bare_block.blocking_efficiency,
            "inhibited_blocking_efficiency": inhib_block.blocking_efficiency,
            "handoff_converged_steps": sum(conv_flags),
            "handoff_total_steps": len(conv_flags),
        },
        table=steric_rows,
    )


if __name__ == "__main__":
    raise SystemExit(main())
