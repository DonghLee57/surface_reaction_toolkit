# srxnkit

Reaction analysis on a potential energy surface, driven by bond graphs: which
states and elementary steps a reaction has, where the atoms are in each, what
barrier lies between them, and whether that barrier can be believed.

## What it does

A state of a reaction is a graph, its atoms joined by bonds, and an elementary
step breaks and forms a few of them. On the energy surface $E(x)$ a state is
a minimum, and a step is a first-order saddle: a point without forces whose
Hessian has exactly one negative eigenvalue, and from which the two downhill
paths end in the two minima. srxnkit goes from the one description to the
other:

* **Reaction & decomposition networks**: reaction families, thermal intraligand
  decomposition rules ($\beta$-H, metallaziridine, $\alpha$-H, six-center, C–X
  cleavage, homolysis), or valence alone generate the states and steps on a
  slab or in the gas, collapsed by surface symmetry. Steps from valence alone are
  not complete: of 12 published steps of a system the rules had not seen, 6 were
  made ([benchmarks](docs/BENCHMARKS.md#steps-without-templates)).
* **Chemical roles & structures**: each atom may declare its role (substrate,
  reactive group, precursor, ligand, inhibitor) so no step tears an inhibitor
  apart and ligands move whole; each state's graph is embedded into 3D
  coordinates with its placement judged.
* **Bands that start well**: endpoints are renumbered without breaking a bond,
  and ligands turn rigidly and torsionally about their metal instead of being
  dragged through it.
* **Paths, saddles & open-ended discovery**: climbing-image NEB with jump
  refinement, growing and freezing strings, dimer, ARTn, P-RFO eigenvector
  following, multi-intermediate connected paths, and two-stage uMLIP barrier
  refinement (`load_umlip`, `refine_barrier_with_calculator`). Force-biased walks
  (`tfMC`) look for rearrangements nobody named; in the one comparison made, on
  Al(CH3)3 and hydroxylated alumina, they found fewer than molecular dynamics
  for the same evaluations.
* **Saddles on a surrogate**: a Gaussian process learned from energies and forces
  finds saddles with fewer evaluations of a costly calculator: for metal adatoms
  3.3 to 4.5 times fewer than CI-NEB, with the check of the saddle's order counted
  for both ([report](docs/surrogate_ts_report.md)). With a cheap potential it takes
  longer than the usual search. Linear surrogates, at the size that makes them
  cheap, fail beyond a few coordinates: 72 of 75 saddles found in 3 and 9, but none
  with products of splines from 10 on, and none with Fourier features in 30 and 60
  ([report](docs/surrogate_ts_benchmark_report.md)).
* **Surfaces & quantitative sterics**: slabs of any plane with polarity
  verdicts, symmetry-reduced adsorption sites, dangling bonds, reactive groups,
  generalized coordination numbers ($\overline{\text{CN}}$), monodentate,
  bidentate and coverage placements, site-spacing pair correlations $g(r)$,
  $B_2$ exclusion radii $R_{\text{eff}}$, buried volumes $\%V_{\text{bur}}$,
  and precursor blocking maps.
* **Structure matching & verified handoff**: symmetry-, wrapping- and
  permutation-invariant structure comparison (`match_structures`), and one
  checked JSON handoff (`srxnkit.export`) carrying barriers, modes,
  degeneracies and steric primitives to kinetics packages such as `msdep`.
* **Acceleration & guardrailed parallelism**: C++17/OpenMP inner kernels and
  `n_workers` process pools with automatic spawn-overhead and GPU safety
  guardrails. Several processes give the result of one; the compiled kernels
  agree with the Python they replace to 1e-11.
* **SR Studio & portable workflows**: a zero-dependency browser viewer/editor
  and declarative `workflow.json` pipelines that run identically from the GUI
  or CLI across Windows and Linux.

Any ASE calculator can be used.

## Scope and boundaries

| In `srxnkit` | Out of scope: `msdep`, or another package built on srxnkit |
|---|---|
| analysis of reactions on a potential energy surface: numerics, validation by verdicts, symmetry, bond graphs and chemical roles, reaction families and steps without templates, structures from graphs, searches for saddles and paths, vibrational modes and descents, slabs, sites, coordination and placements, geometric checks of steric fit and of the sites a precursor reaches, and structure matching. | thermochemistry (partition functions, free energies, chemical potentials), rate constants, microkinetics, grand canonical and kinetic Monte Carlo, deposition cycles with their growth and selectivity, and process simulation. |

srxnkit hands over structures (`Atoms` that carry their `StructureRoles`), barriers,
vibrational modes, the evidence for each (`Verdict`, `GuardReport`), and which sites
a molecule fits on. `msdep`, a separate package for simulating deposition, is where
temperature, pressure and time come in: it takes these to calculate thermochemistry
and rates, sample coverages by GCMC and kMC, and run deposition cycles. srxnkit never
imports it. The names meant for it are in the
[user guide](docs/USER_GUIDE.md#82-what-msdep-imports), the equations and tests in
[docs/MSDEP_HANDOFF.md](docs/MSDEP_HANDOFF.md).

## Install

Python 3.10 or later, with pip and git:

    pip install "git+https://github.com/DonghLee57/surface_reaction_toolkit.git"

This brings numpy, scipy, ase, spglib and networkx. With extras, here the figures:

    pip install "srxnkit[plot] @ git+https://github.com/DonghLee57/surface_reaction_toolkit.git"

To run the examples or change the code, from a copy of the repository:

    git clone https://github.com/DonghLee57/surface_reaction_toolkit.git
    cd surface_reaction_toolkit
    pip install -e ".[plot]"                # or ".[dev]" for the tests and ruff

The `plot` extra adds pictures of structures, and `draw` structural formulas. The
`accel` extra (pybind11) and a C++17 compiler build the optional kernels, 6 to 18
times faster than the Python they stand in for and equal to it to 1e-11:

    python -m srxnkit.numerics.build_kernels

## Quick start

The barrier of a copper adatom hopping on Cu(100), with ASE's EMT potential:

```python
from ase.build import add_adsorbate, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from srxnkit.atoms import minimum_energy_path, relax_to_minimum

slab = fcc100("Cu", size=(3, 3, 3), vacuum=6.0)
slab.set_constraint(FixAtoms(mask=[atom.tag == 3 for atom in slab]))
spacing = slab.cell[0, 0] / 3


def adatom_at(x, y):
    atoms = slab.copy()
    add_adsorbate(atoms, "Cu", 1.8, position=(x, y))
    return relax_to_minimum(atoms, EMT())["atoms"]


path = minimum_energy_path(adatom_at(0.5 * spacing, 0.5 * spacing),
                           adatom_at(1.5 * spacing, 0.5 * spacing), EMT())
print(path["initial_barrier_eV"], path["trusted"])       # 0.420 True
```

The distinct sites of a surface, and the steps of a molecule with water:

```python
from ase import Atoms
from ase.build import fcc111, molecule
from srxnkit.networks import gas_phase_network
from srxnkit.surfaces import slab_sites

distinct, every = slab_sites(fcc111("Cu", (3, 3, 4), vacuum=8.0))
print([(site.kind, site.multiplicity) for site in distinct])
# [('top', 9), ('bridge', 27), ('hollow', 9), ('hollow', 9)]

t = 2.17 / 3**0.5
ticl4 = Atoms("TiCl4", positions=[[0, 0, 0], [t, t, t], [-t, -t, t], [-t, t, -t], [t, -t, -t]])
network = gas_phase_network(ticl4, molecule("H2O"), max_depth=1)
for edge in network.edges:
    print(edge.family, edge.label, edge.paths)
```

The [user guide](docs/USER_GUIDE.md) goes on from here. The
[examples](examples/README.md) show one part of the library each, in seconds,
with figures.

## Literature Validation Benchmarks (`lit_01`–`lit_05`)

Numbers and mechanisms of papers beside those of `srxnkit`. No expected value was made with
the library; each README says where it comes from, what was read, and what differs. The
first three compute no energy. The last two build structures by default, and
find saddles with `--stage compute --calculator sevennet:7net-omni`, or another potential
that `load_umlip` knows and you have installed.

| Example | Beside | Sources |
|---|---|---|
| [lit_01_slabs_catkit_and_gcn](examples/lit_01_slabs_catkit_and_gcn/README.md) | polarity of ionic surfaces, unique sites, generalized coordination numbers | Goniakowski et al., Rep. Prog. Phys. 71, 016501 (2008), [10.1088/0034-4885/71/1/016501](https://doi.org/10.1088/0034-4885/71/1/016501); Boes et al., J. Phys. Chem. A 123, 2281 (2019), [10.1021/acs.jpca.9b00311](https://doi.org/10.1021/acs.jpca.9b00311); Calle-Vallejo et al., Science 350, 185 (2015), [10.1126/science.aab3501](https://doi.org/10.1126/science.aab3501) |
| [lit_02_sambvca_and_asd_sterics](examples/lit_02_sambvca_and_asd_sterics/README.md) | buried volumes of phosphines and carbenes; silanes whole and as fragments | Clavier, Nolan, Chem. Commun. 46, 841 (2010), [10.1039/b922984a](https://doi.org/10.1039/b922984a); Falivene et al., Nat. Chem. 11, 872 (2019), [10.1038/s41557-019-0319-5](https://doi.org/10.1038/s41557-019-0319-5); Kim et al. (2026), [arXiv:2610.22911](https://arxiv.org/abs/2610.22911) |
| [lit_03_ald_and_decomposition_mechanisms](examples/lit_03_ald_and_decomposition_mechanisms/README.md) | the steps of Al(CH3)3 with ozone; decomposition of two amides | Kayanuma et al., ACS Omega 6, 26282 (2021), [10.1021/acsomega.1c03326](https://doi.org/10.1021/acsomega.1c03326); Goldstein et al., J. Phys. Chem. C 112, 19530 (2008), [10.1021/jp804296a](https://doi.org/10.1021/jp804296a); Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010), [10.1021/am900807a](https://doi.org/10.1021/am900807a); Rodriguez-Reyes, Teplyakov, J. Phys. Chem. C 112, 9695 (2008), [10.1021/jp800436w](https://doi.org/10.1021/jp800436w) |
| [lit_04_sbh17_metal_barriers](examples/lit_04_sbh17_metal_barriers/README.md) | dissociation of H2, CH4 and N2 on Cu, Pt, Ni and Ru | Tchakoua et al., J. Chem. Theory Comput. 19, 245 (2023), [10.1021/acs.jctc.2c00824](https://doi.org/10.1021/acs.jctc.2c00824) |
| [lit_05_ald_and_si100_barriers](examples/lit_05_ald_and_si100_barriers/README.md) | Al(CH3)3 and H2O, an aminosilane on Si-OH, silanes on Si(100) | Widjaja, Musgrave, Appl. Phys. Lett. 80, 3304 (2002), [10.1063/1.1473237](https://doi.org/10.1063/1.1473237); J. Nanosci. Nanotechnol. (2014), [10.1166/jnn.2014.9474](https://doi.org/10.1166/jnn.2014.9474); Kang, Musgrave, Phys. Rev. B 64, 245330 (2001), [10.1103/PhysRevB.64.245330](https://doi.org/10.1103/PhysRevB.64.245330); Smardon, Srivastava, J. Chem. Phys. 123, 174703 (2005), [10.1063/1.2087347](https://doi.org/10.1063/1.2087347) |

## Interactive Viewer & Editor (`srxnkit.studio`)

A page in the browser that shows the structures and results below a folder, colors atoms by
role, and edits and saves structures. It needs nothing beyond srxnkit itself, and no network:

```sh
python -m srxnkit.studio examples/
```

On a server without a screen, start it there and forward its port from your computer, then
open `http://localhost:8765`:

```sh
python -m srxnkit.studio runs/ --no-browser --port 8765
ssh -L 8765:localhost:8765 user@host
```

Others on that server can reach the port too: add `--token` there, and `--read-only` where
nothing is to be saved or run.

Its **Run** tab puts steps together (slabs, sites, adsorbates, networks, relaxation, minimum
energy paths, a file for `msdep`), runs them in the background, shows the log and opens the
result. What ran is in the folder of the result as `workflow.json`, and runs again without a
browser, on Windows and Linux:

```sh
python -m srxnkit.studio.runner runs/my_job/workflow.json
```

The
[user guide](docs/USER_GUIDE.md#48-interactive-viewer--editor-srxnkitstudio) says what it
can do.

## Layers

Each subpackage imports only the ones before it, which a test enforces. The
arrows show the order; use any layer without the ones after it. Most work starts
in `atoms` (a barrier), `surfaces` (sites and adsorbates) or `networks` (a whole
reaction).

```mermaid
flowchart TB
    subgraph plain["plain data"]
        numerics --> validation --> symmetry --> graphs --> reactions
        reactions --> geometry --> saddles --> paths --> surrogate
    end
    subgraph structures["ASE structures and calculators"]
        atoms --> surfaces --> networks --> export
    end
    surrogate --> atoms
```

| Layer | Holds |
|---|---|
| `numerics` | shortest periodic images, neighbors within a cutoff, rotations, units; compiled kernels, processes |
| `validation` | can a result be trusted: verdicts, checks of saddles and paths, vibrational modes, provenance |
| `symmetry` | space, layer and molecular point groups, orbits |
| `graphs` | bond graphs, element tables, contact distances, relabeling, what each atom is for |
| `reactions` | states as bond graphs, reaction families, steps from valence alone |
| `geometry` | structures from bond graphs |
| `saddles` | dimer, ARTn, eigenvector following, minimization |
| `paths` | first images, elastic bands, strings, numbering of ligands |
| `surrogate` | saddles with few evaluations of a costly potential, on a Gaussian process or a linear model of its energies and forces |
| `atoms` | minima, saddles and paths of ASE structures, with their checks; comparison |
| `surfaces` | slabs, sites, coordination, dangling bonds, reactive groups, placements, coverages, steric access |
| `networks` | reaction networks: generated, relaxed, pruned, given barriers, drawn |
| `export` | what was computed as one checked file for another program |

## Validation

A converged search is a point with small forces, no more. Each saddle is
therefore checked apart from the search that found it: its modes are computed
and the imaginary ones counted, and it is descended to both sides to see which
minima it joins. Every check leaves a verdict that says what was measured, what
was expected and what the check cannot see. A result built on another inherits
its verdicts, and `trusted` is false as soon as one has failed, a saddle that does
not join the two ends among them, and where nothing was checked. Nothing is
hidden: a failed calculation is still returned, with the reason.

## Benchmarks

Expected answers come from symmetry, counting, an exhaustive search or an
independently converged reference, never from the output of the code
([docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Question | Systems | Result |
|---|---|---|
| **Tier 1: symmetry and counting** | | |
| distinct sites of a surface | 28 surfaces: fcc, bcc and hcp, stepped, kinked, a vacancy, Si, III-V, oxides | all; the same in a 2x2 cell, renumbered, turned, rounded to 1e-4 Å |
| terminations of a slab | 16 planes of 8 crystals, polar ones among them | all; the same from another cell of the crystal |
| arrangements of several adsorbates | fcc(100), (110), (111) | multiplicities add up to the binomials; the orbits of a full list |
| generalized coordination numbers | 8 facets, flat, stepped and kinked | equal to a count on the lattice |
| metal-metal bonds | 13 metal surfaces under oxygen, 4 oxides, 8 dimers | none lost, none false |
| rotational symmetry number | 13 point groups, turned, renumbered, each atom 0.001 Å off | all |
| **Tier 2: an analytic potential, or an exhaustive search** | | |
| adatom barriers, EMT | hop and exchange on fcc(100), (110), (211) | within 3 meV, atoms within 0.05 Å |
| states and steps of a network | 7 gas reactions, two with pi-bound ligands | one to one with an exhaustive search |
| Hessian from fewer displacements by symmetry | clusters (T<sub>d</sub>, O<sub>h</sub>, D<sub>3h</sub>), adatoms on fcc(111), (100) | modes within 1e-4 meV of the full one |
| what is no transition state | saddles of order 2 and 3, a ridge, a plane; three search methods | none accepted |
| lowest chain of saddles | 20 random networks | the best of every chain written out, the same from either end |
| first images of a molecule that turned | 2 complexes turned by 150°, a path without a barrier; a force field made from the same bond graph as the images | 9 force calls to converge; IDPP 555 and 632 |

[docs/CASE_LOG.md](docs/CASE_LOG.md) records the failures found and how each
was fixed.

## Development

    python -m pytest -q -n auto                    # everything
    python -m pytest -q -n auto -m "not slow"      # the quick run
    python -m ruff check srxnkit tests

Without installing, set `PYTHONPATH` to the root of the repository.
[docs/MODULE_MAP.md](docs/MODULE_MAP.md) says which function answers which
question. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

GNU Lesser General Public License, version 2.1 or (at your option) any
later version (`LGPL-2.1-or-later`, `LICENSE`). Software that imports
srxnkit may carry any license; a modified srxnkit that is distributed is
distributed under the LGPL, with its source.
