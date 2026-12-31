"""Surrogate-accelerated transition states and force-biased rearrangement discovery.

    python examples/barriers/surrogate_and_force_bias/run.py [--out DIR] [--quick]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc100
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from _common.bundle import Bundle, arguments, markdown_table
from _common.plotting import GOOD, INK, MUTED, SERIES, bar_values, panels

from srxnkit.atoms import (
    minimum_energy_path,
    relax_to_minimum,
    surrogate_transition_state,
)
from srxnkit.atoms.tfmc import (
    ForceBiasSettings,
    collect_rearrangements,
    force_bias_walk,
)
from srxnkit.paths import NEBSettings
from srxnkit.saddles import FollowingSettings
from srxnkit.surrogate import SurrogateSearchSettings

NAME = "/".join(Path(__file__).resolve().parts[-3:-1])


class DoubleWellTransfer(Calculator):
    """A hydrogen moving between two held oxygens 3.50 A apart, with smooth 3D walls.

    Minima sit at x = +/- 0.80 A (O-H = 0.95 A, non-bonded O...H = 2.55 A),
    separated by a first-order saddle at x = 0 of height E_b = 0.18 eV.
    """

    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"),
                  system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        pos = self.atoms.get_positions()
        hx, hy, hz = pos[2]
        x0, eb, ky, kz = 0.80, 0.18, 2.8, 2.8
        u = (hx * hx - x0 * x0) / (x0 * x0)
        energy = eb * (u * u) + 0.5 * ky * hy * hy + 0.5 * kz * hz * hz
        fx = -eb * 4.0 * hx * u / (x0 * x0)
        fy = -ky * hy
        fz = -kz * hz
        forces = np.zeros_like(pos)
        forces[2] = [fx, fy, fz]
        self.results = {"energy": float(energy), "forces": forces}


def cu100_endpoints(quick: bool) -> tuple[Atoms, Atoms]:
    """Two adjacent hollow-site minima of a Cu adatom on Cu(100)."""
    n_xy = 2 if quick else 3
    slab = fcc100("Cu", size=(n_xy, n_xy, 3), vacuum=6.0)
    spacing = float(slab.cell[0, 0]) / float(n_xy)
    held = list(range(len(slab))) if quick else [i for i, a in enumerate(slab) if a.tag >= 2]

    def at(x_pos: float) -> Atoms:
        atoms = slab.copy()
        add_adsorbate(atoms, "Cu", 1.75, position=(x_pos, 0.5 * spacing))
        atoms.info.pop("adsorbate_info", None)
        atoms.set_constraint(FixAtoms(indices=held))
        return relax_to_minimum(
            atoms, EMT(), settings=FollowingSettings(fmax=0.01), verify=False
        )["atoms"]

    return at(0.5 * spacing), at(1.5 * spacing)


def true_profile(images: list[Atoms], calculator) -> list[float]:
    """Energies of the images of a band on the surface itself, above the first.  The band of
    a surrogate search carries the predictions of the surrogate, which are wrong where it
    computed nothing; these calls are for the figure and are not counted."""
    energies = []
    for image in images:
        frame = image.copy()
        frame.calc = calculator
        energies.append(float(frame.get_potential_energy()))
    return [e - energies[0] for e in energies]


def compare_saddle_searches(quick: bool) -> tuple[list[dict], dict[str, list[float]], Atoms, list[Atoms]]:
    """Direct CI-NEB + P-RFO against GP surrogate searches in two coordinate systems."""
    initial, final = cu100_endpoints(quick)
    neb = NEBSettings(n_images=5, fmax=0.05)
    direct = minimum_energy_path(
        initial, final, EMT(), settings=neb, verify=True, descend=True
    )
    direct_search_calls = int(direct["band"]["force_calls"]) + int(direct["saddle"]["force_calls"])
    rows = [dict(
        method="direct CI-NEB + P-RFO",
        coordinates="cartesian",
        search_calls=direct_search_calls,
        hessian_calls=int(direct["verification"]["force_calls"]),
        barrier_eV=float(direct["initial_barrier_eV"]),
        fmax_eV_A=float(direct["saddle"]["fmax"]),
        imaginary_modes=int(direct["verification"]["order"]),
        trusted=bool(direct["trusted"]),
    )]
    profiles = {"direct": true_profile(direct["images"], EMT())}

    s_settings = SurrogateSearchSettings(fmax=0.02, max_evaluations=45)
    for coord in ("cartesian", "inverse_distances"):
        run = surrogate_transition_state(
            initial, final, EMT(), coordinates=coord, settings=s_settings,
            band=NEBSettings(n_images=5), descend=True, tag=f"cu100_{coord}"
        )
        profiles[coord] = true_profile(run["images"], EMT())
        rows.append(dict(
            method=f"GP surrogate ({coord})",
            coordinates=coord,
            search_calls=int(run["band"]["search_calls"]),
            hessian_calls=int(run["band"]["verification_calls"]),
            barrier_eV=float(run["initial_barrier_eV"]),
            fmax_eV_A=float(run["saddle"]["fmax"]),
            imaginary_modes=int(run["verification"]["order"]),
            trusted=bool(run["trusted"]),
        ))
    return rows, profiles, run["atoms"], run["images"]


def discover_proton_transfer(quick: bool) -> dict:
    """Find a bond-changing rearrangement by tfMC, then verify its saddle."""
    atoms = Atoms(
        "O2H",
        positions=[[-1.75, 0.0, 0.0], [1.75, 0.0, 0.0], [-0.80, 0.0, 0.0]],
    )
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    calc = DoubleWellTransfer()
    start = relax_to_minimum(atoms, calc, verify=False)["atoms"]

    n_steps = 64 if quick else 120
    fb = ForceBiasSettings(temperature_K=1800.0, max_displacement_A=0.45,
                           distribution="tent")
    walk = force_bias_walk(start, calc, n_steps=n_steps, settings=fb, seed=2)
    found = collect_rearrangements(
        walk, calc, check_every=8, settings=FollowingSettings(fmax=0.01)
    )
    cand = found["candidates"][0]
    ts = surrogate_transition_state(
        cand["initial"], cand["final"], calc, coordinates="cartesian",
        settings=SurrogateSearchSettings(fmax=0.01, max_evaluations=30),
        band=NEBSettings(n_images=5), descend=True, tag="proton_transfer"
    )
    return dict(walk=found, candidate=cand, saddle=ts)


def draw_surrogate_figure(rows: list[dict], profiles: dict[str, list[float]]):
    fig, (ax_p, ax_c) = panels(1, 2, (7.6, 3.1))
    labels = {"direct": "Direct CI-NEB", "cartesian": "GP (Cartesian)",
              "inverse_distances": "GP (1/r)"}
    markers = {"direct": "o", "cartesian": "s", "inverse_distances": "^"}
    for idx, (key, values) in enumerate(profiles.items()):
        xs = np.linspace(0.0, 1.0, len(values))
        ax_p.plot(xs, values, marker=markers[key], color=SERIES[idx],
                  label=labels[key], markersize=4.5)
    ax_p.set_title("a  Images of each band, true energy")
    ax_p.set_xlabel("Normalized path coordinate")
    ax_p.set_ylabel("Energy above start (eV)")
    ax_p.grid(axis="y")
    ax_p.legend(loc="lower center")

    names = ["Direct\nNEB+RFO", "GP\nCartesian", "GP\nInverse 1/r"]
    calls = [r["search_calls"] for r in rows]
    bars = ax_c.bar(names, calls, color=[SERIES[0], SERIES[1], SERIES[2]], width=0.52)
    bar_values(ax_c, bars, [f"{c}" for c in calls])
    ax_c.set_ylim(0, max(calls) * 1.22)
    ax_c.set_title("b  Oracle evaluations before Hessian check")
    ax_c.set_ylabel("Force evaluations")
    ax_c.grid(axis="y")
    return fig


def draw_tfmc_figure(tfmc_data: dict):
    fig, (ax_w, ax_b) = panels(1, 2, (7.6, 3.1))
    walk = tfmc_data["walk"]
    energies = walk["energies_eV"]
    ax_w.plot(range(len(energies)), energies, color=SERIES[0], alpha=0.75,
              linewidth=1.2, label="tfMC walk")
    m_steps = [m["step"] for m in walk["minima"]]
    m_ener = [m["energy_eV"] for m in walk["minima"]]
    ax_w.scatter(m_steps, m_ener, color=GOOD, zorder=4, s=22, label="Quenched minima")
    c_step = tfmc_data["candidate"]["step"]
    ax_w.axvline(c_step, color=SERIES[1], linestyle="--", linewidth=1.2,
                 label=f"Bond change (step {c_step})")
    ax_w.set_title("a  Force-biased walk & quenched minima")
    ax_w.set_xlabel("Walk step (1 force call / step)")
    ax_w.set_ylabel("Potential energy (eV)")
    ax_w.grid(axis="y")
    ax_w.set_ylim(top=1.5 * max(energies))
    ax_w.legend(loc="upper right")

    ts = tfmc_data["saddle"]
    band_e = true_profile(ts["images"], DoubleWellTransfer())
    xs = np.linspace(0.0, 1.0, len(band_e))
    ax_b.plot(xs, band_e, marker="o", color=SERIES[2], markersize=4.5)
    ax_b.axhline(0.18, color=MUTED, linestyle=":", linewidth=1.1,
                 label="Exact saddle (0.180 eV)")
    ax_b.set_title("b  Saddle of the tfMC-discovered step")
    ax_b.set_xlabel("Normalized path coordinate")
    ax_b.set_ylabel("Energy above reactant (eV)")
    ax_b.set_ylim(-0.02, 0.24)
    ax_b.grid(axis="y")
    ax_b.legend(loc="upper right")
    for ax in (ax_w, ax_b):
        ax.tick_params(colors=INK)
    return fig


def main(argv: list | None = None) -> int:
    args = arguments(NAME, __doc__.splitlines()[0], argv)
    bundle = Bundle(NAME, "Surrogate-accelerated saddles and force-biased discovery", args)

    rows, profiles, saddle_atoms, band_images = compare_saddle_searches(args.quick)
    tfmc_data = discover_proton_transfer(args.quick)

    bundle.structure("cu100_surrogate_saddle", saddle_atoms)
    bundle.structure("cu100_surrogate_band", band_images)
    bundle.structure("tfmc_proton_band", tfmc_data["saddle"]["images"])

    ref_barrier = rows[0]["barrier_eV"]
    max_diff = max(abs(r["barrier_eV"] - ref_barrier) for r in rows[1:])
    best_surrogate_calls = min(r["search_calls"] for r in rows[1:])

    bundle.check("surrogate.barrier_parity", max_diff <= 0.005,
                 "GP surrogates match direct CI-NEB + P-RFO barrier within 5 meV",
                 value=max_diff, expected="<= 0.005 eV")
    bundle.check("surrogate.fewer_calls", best_surrogate_calls < rows[0]["search_calls"],
                 "GP surrogate reaches the saddle in fewer oracle search evaluations",
                 value=best_surrogate_calls, expected=f"< {rows[0]['search_calls']}")
    bundle.check("surrogate.first_order",
                 all(r["imaginary_modes"] == 1 and r["trusted"] for r in rows),
                 "all three searches pass oracle Hessian order-1 and two-way descent checks",
                 value=sum(r["imaginary_modes"] == 1 for r in rows), expected="3")

    n_cand = len(tfmc_data["walk"]["candidates"])
    ts_err = abs(float(tfmc_data["saddle"]["initial_barrier_eV"]) - 0.18)
    bundle.check("tfmc.found_rearrangement", n_cand >= 1,
                 "force-biased walk uncovers the O-H bond transfer without templates",
                 value=n_cand, expected=">= 1")
    bundle.check("tfmc.saddle_exact",
                 ts_err <= 0.002 and bool(tfmc_data["saddle"]["trusted"]),
                 "surrogate search on the tfMC candidate hits the exact 0.180 eV saddle",
                 value=ts_err, expected="<= 0.002 eV")

    bundle.figure("fig1_surrogate_efficiency", draw_surrogate_figure(rows, profiles),
                  "Cu(100) adatom hop. Left: the images of each band, their energies computed with EMT. "
                  "A surrogate search ends at the saddle, not with a relaxed band, so its other images "
                  "lie off the path; the barriers are those of the checked saddles. Right: evaluations "
                  "of the search, the Hessian check not counted.")
    bundle.figure("fig2_tfmc_rearrangement", draw_tfmc_figure(tfmc_data),
                  "Force-biased walk discovering proton transfer and its verified saddle.")

    bundle.say("Saddle search comparison", markdown_table(rows))
    tfmc_summary = dict(
        walk_calls=tfmc_data["walk"]["walk_calls"],
        relaxation_calls=tfmc_data["walk"]["relaxation_calls"],
        candidates_found=n_cand,
        broken_bonds=tfmc_data["candidate"]["broken"],
        formed_bonds=tfmc_data["candidate"]["formed"],
        barrier_eV=float(tfmc_data["saddle"]["initial_barrier_eV"]),
        surrogate_search_calls=int(tfmc_data["saddle"]["band"]["search_calls"]),
        trusted=bool(tfmc_data["saddle"]["trusted"]),
    )
    bundle.say(
        "Force-biased rearrangement discovery",
        f"A {tfmc_summary['walk_calls']}-step tent-distributed tfMC walk found "
        f"{n_cand} bond-changing transition(s) and converged the saddle at "
        f"{tfmc_summary['barrier_eV']:.3f} eV in "
        f"{tfmc_summary['surrogate_search_calls']} surrogate oracle calls.",
    )

    return bundle.close(
        results={"saddle_searches": rows, "tfmc_discovery": tfmc_summary},
        table=rows,
    )


if __name__ == "__main__":
    raise SystemExit(main())
