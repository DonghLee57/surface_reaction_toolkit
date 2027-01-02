# srxnkit user guide

What the library computes, layer by layer, with programs that run.  Every
Python block in this guide is run by `tests/test_documentation.py`, except the
one marked as needing a reactive potential.  Longer programs with figures, one for
each part of the library, are in [`examples/`](../examples/README.md).

- [1. The problem](#1-the-problem)
- [2. Conventions](#2-conventions)
- [3. Core data structures](#3-core-data-structures)
- [4. Workflows](#4-workflows)
  - [4.6 What each atom is for: roles](#46-what-each-atom-is-for-roles)
  - [4.8 Interactive Viewer & Editor (`srxnkit.studio`)](#48-interactive-viewer--editor-srxnkitstudio)
  - [4.9 How much room a molecule takes (`srxnkit.surfaces.sterics`)](#49-how-much-room-a-molecule-takes-srxnkitsurfacessterics)
  - [4.10 How a precursor falls apart, and its barriers by two potentials](#410-how-a-precursor-falls-apart-and-its-barriers-by-two-potentials)
- [5. The layers](#5-the-layers)
- [6. Reading a result that is not trusted](#6-reading-a-result-that-is-not-trusted)
- [7. Troubleshooting](#7-troubleshooting)
- [8. Limits, and where `srxnkit` stops and `msdep` begins](#8-limits-and-where-srxnkit-stops-and-msdep-begins)
  - [8.2 What `msdep` imports](#82-what-msdep-imports)
- [9. Settings on one page](#9-settings-on-one-page)
- [10. Speed](#10-speed)

## 1. The problem

A reaction on a potential energy surface $E(x)$ is described by its
stationary points, where the forces $-\nabla E$ vanish. With $H$ the
mass-weighted Hessian:

| Point | Eigenvalues of $H$ | Role |
|---|---|---|
| minimum | none negative | a state |
| first-order saddle | exactly one negative | a transition state |
| higher-order saddle | two or more negative | no thermally activated path crosses it |

An elementary step is two minima and the first-order saddle whose two
steepest-descent paths end in them.  Its barrier is
$E^\ddagger = E_\text{saddle} - E_\text{initial}$.  Three questions come before
any barrier, and the library is organized by them:

1. **Which states and steps are there?**  A state is a graph: atoms are nodes,
   bonds are edges.  An elementary step breaks and forms a few edges.  Listing
   the steps is a matter of counting, done before any energy is known, and
   graphs that a symmetry of the surface carries into one another are one state.
2. **Where are the atoms?**  Each graph is given a structure, and the two ends
   of a step are numbered alike.  A wrong numbering makes a band pull a ligand
   through its metal.
3. **Is the answer what it claims to be?**  A converged search is a point with
   small forces.  Whether it is a first-order saddle, and of this step, is
   checked apart from the search.

## 2. Conventions

**Units**

| Quantity | Unit | In names |
|---|---|---|
| length, position, displacement | Å | `_A` |
| energy | eV | `_eV` |
| force | eV/Å | `fmax` |
| curvature, spring constant | eV/Å² | `_eV_A2` |
| vibrational mode energy | meV; an imaginary mode is listed by its size as `imaginary_meV` | `_meV` |
| mass | amu | `_amu` |
| temperature | K | `_K` |
| angle | radians in `numerics`; degrees where the name says so | `_deg` |

**Coordinates.**  Positions are rows, `(n, 3)`.  Lattice vectors are the rows
of the cell, as in ASE.  Searches below the `atoms` layer work on one flat
vector of length `3 n`.

**Periodic boundaries.**  `numerics.minimum_image` returns the shortest image
of a displacement for any choice of cell vectors.  A slab is periodic along its
first two cell vectors, with the surface normal along +z.  Bonds are read to the
nearest image, so a cell has to be wide enough that no atom is bonded to two
images of one neighbor.

**Symmetry is data.**  Whatever is reduced by symmetry takes a list of
`SymmetryOperation`, and needs only the permutation of the atoms each one
induces.

**Tolerances that decide an answer**

| Name | Value | Decides |
|---|---|---|
| `graphs.bonds.BOND_SCALE` | 1.2 | bonded: closer than this times the sum of the covalent radii, or for H2 and F2 the length of the molecule (`MOLECULE_BOND_A`) |
| `graphs.contacts.CONTACT_SCALE` | 0.8 | nearest approach of atoms not bonded, over the van der Waals sum |
| `geometry.APART_SCALE` | 1.3 | a built structure keeps pairs that are not bonded beyond this, clear of 1.2 |
| `validation.transition_checks.IMAGINARY_FLOOR_MEV` | 1.0 meV | an imaginary mode below it is not counted |
| `validation.modes.DEFAULT_DELTA_A` | 0.01 Å | displacement of a finite-difference Hessian |
| `atoms.verify.MATCH_TOLERANCE_A` | 0.2 Å | two relaxed structures are the same minimum |
| `layer_tol_A` | 0.5 Å | atoms of one layer in the site finder |
| `site_tol_A` | 0.1 Å | two sites are one |

**What a call returns.**  Functions on ASE structures (`atoms`,
`networks`) return a dictionary, the *artifact*: numbers, structures,
the settings used, the versions of the packages and the verdicts.  Functions
on plain data return arrays or small records.

## 3. Core data structures

### Verdict and GuardReport (`srxnkit.validation.verdicts`)

A `Verdict` is the answer of one check: `id`, `severity`, `summary`, the `value`
that was checked, what was `expected`, an `interpretation`, and `blind_to`, what
the check cannot see.

| Severity | Meaning | Result |
|---|---|---|
| `PASS` | the check ran and was satisfied | trusted |
| `INFO` | worth recording | trusted |
| `WARN` | suspicious; look at it | trusted |
| `FAIL` | the check was violated, or the number is not the one asked for | not trusted |
| `LAW` | a law, such as conservation of atoms, was violated: the setup or the analysis is wrong | not trusted |

A `GuardReport` collects verdicts.  `trusted` is false as soon as one is `FAIL`
or `LAW`, and in a report without any: `checked` tells the two apart.
`absorb` takes on the report of a calculation this one is built from,
without lowering any severity.

```python
from srxnkit.validation.verdicts import GuardReport, Severity, Verdict

relaxation = GuardReport("relaxation")
relaxation.add(Verdict("example.converged", Severity.FAIL, "forces are still large",
                       value=0.4, expected="fmax <= 0.05 eV/A"))
energy = GuardReport("reaction energy")
energy.absorb(relaxation.to_dict(), source="final state")
assert not energy.trusted                    # it inherits the failure
print(energy.format())
```

### SymmetryOperation (`srxnkit.symmetry`)

`rotation` (3 x 3, Cartesian), `translation` (Å) and `permutation`: atom `k`
goes where atom `permutation[k]` is.

```python
from ase.build import fcc111
from srxnkit.symmetry import orbits, surface_operations

slab = fcc111("Cu", (3, 3, 4), vacuum=8.0)
operations = surface_operations(slab)        # those that keep the surface
assert len(operations) == 54                 # 9 translations x 3m
assert len(set(orbits(operations, len(slab)))) == 4      # one orbit for each layer
```

### NetworkState (`srxnkit.networks`)

`atoms` is `((id, symbol), ...)`, `bonds` is `{(i, j)}` with `i < j`, `contacts`
are hydrogen bonds, and `gas` counts the molecules exchanged with the gas:
`("ClH", 1)` was released, `("Cl4Ti", -1)` was taken up.  The ids are labels, so
removing atoms renumbers nothing.  A state is frozen; `canonical_key` names it
up to renumbering and the symmetry of the surface.

### Site (`srxnkit.surfaces`)

`position` is where a binding atom goes and `direction` the unit vector its bond
points along.  `kind` is `top`, `bridge`, `hollow`, `dangling` or `group`;
`orbit` numbers the symmetry orbit and `multiplicity` counts its members in the
cell.

## 4. Workflows

### 4.1 A barrier

A copper adatom hops between two hollows of Cu(100):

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


initial = adatom_at(0.5 * spacing, 0.5 * spacing)
final = adatom_at(1.5 * spacing, 0.5 * spacing)
path = minimum_energy_path(initial, final, EMT())

assert abs(path["initial_barrier_eV"] - 0.420) < 0.003
assert path["trusted"]
for verdict in path["guards"]["verdicts"]:
    print(verdict["severity"], verdict["id"])
```

`minimum_energy_path` numbers the final structure like the initial one, makes
the first images, runs a band with a climbing image, refines the top to a saddle,
computes its modes and descends from it to both sides.  `trusted` means that all
of these passed.  Held atoms are read from the constraints of the structure.

With a costly potential most calls go to the band and the refinement.  The fewest are taken by
a loose band and a refinement that learns the surface on the way:

```python
from srxnkit.paths import NEBSettings

path = minimum_energy_path(
    initial, final, EMT(), refine="surrogate",
    settings=NEBSettings(fmax=0.3, climb=False, optimizer="lbfgs"))
assert abs(path["initial_barrier_eV"] - 0.420) < 0.003
```

The order of the saddle is still counted with a full Hessian, and the two descents still run;
they are now most of the bill.  `descent_settings=QUICK_DESCENT` takes them down with L-BFGS and
tests each end by its lowest curvature alone, in place of FIRE and a Hessian.  What is asked of the
result is the same:

```python
from srxnkit.atoms import QUICK_DESCENT

quick = minimum_energy_path(
    initial, final, EMT(), refine="surrogate", descent_settings=QUICK_DESCENT,
    settings=NEBSettings(fmax=0.3, climb=False, optimizer="lbfgs"))
calls = [sum(side["force_calls"] for side in p["descent"].values()) for p in (path, quick)]
assert quick["trusted"] and calls[1] < 0.5 * calls[0]
```

Where a call takes under a hundredth of a second, as with EMT,
the other refinements are done sooner.  It is also less sure of its step: for N2 on Ru(0001)
it ended on the saddle of another one in two starts of five, where a FIRE band with
`refine="eigenvector"` did in none.  Look at `trusted`, and at the barrier from a second start.

A saddle can also be searched without a band, from a structure near it.
`method` is `"dimer"`, `"artn"`, `"eigenvector"` or `"surrogate"`; `direction` is the way over
the top, and `initial` and `final` say which minima the saddle should join:

```python
from srxnkit.atoms import find_saddle

middle = initial.copy()
middle.positions = 0.55 * initial.positions + 0.45 * final.positions
saddle = find_saddle(middle, EMT(), method="dimer", initial=initial, final=final,
                     direction=final.positions - initial.positions)
assert saddle["trusted"] and abs(saddle["initial_barrier_eV"] - 0.420) < 0.003
```

ARTn instead starts at a minimum and pushes its way out of it.

When the minima may not be neighbors, `connected_path` looks for the
intermediates and returns the chain of steps. It also relaxes each highest image whose
bonds are those of neither end: an intermediate can lie between two saddles closer than
the images, and the band then shows one top on which no saddle search converges.

### 4.2 Sites and adsorption candidates

```python
from ase import Atoms
from ase.build import fcc111, molecule
from srxnkit.surfaces import adsorption_candidates, slab_sites

slab = fcc111("Cu", (3, 3, 4), vacuum=8.0)
distinct, every = slab_sites(slab)
assert [(s.kind, s.multiplicity) for s in distinct] == [
    ("top", 9), ("bridge", 27), ("hollow", 9), ("hollow", 9)]

# CO bound by its carbon, upright and lying, one start for each distinct placement
starts = adsorption_candidates(slab, molecule("CO"), binding=1)
print(len(starts.candidates), "of", starts.n_tried)
```

`relax_candidates` relaxes the starts to true minima, says where each one ended
and merges those that are the same: end state, energy, and every atom in its place
when one structure is laid on the other.  It takes the candidates of every function
of this section: one molecule, fragments, two sites, coverages.

```python
import tempfile

from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from srxnkit.surfaces import relax_candidates

small = fcc111("Cu", (2, 2, 3), vacuum=7.0)
small.set_constraint(FixAtoms(mask=[atom.tag == 3 for atom in small]))
oxygen = adsorption_candidates(small, Atoms("O"))
with tempfile.TemporaryDirectory() as directory:
    for record in relax_candidates(oxygen, EMT(), directory):
        print(record.start, "->", record.end_sites, round(record.energy_eV, 3))
```

The surface itself can come from its crystal.  `generate_slabs` returns every
distinct termination of a plane, each with its two faces, whether they are alike,
its charge and dipole for given oxidation states, and a verdict on its polarity:

```python
from ase.build import bulk
from srxnkit.surfaces import generate_slabs

oxide = bulk("MgO", "rocksalt", a=4.21, cubic=True)
for miller in ((1, 0, 0), (1, 1, 1)):
    for slab_ in generate_slabs(oxide, miller, min_thickness_A=8.0, vacuum_A=12.0,
                                oxidation_states={"Mg": 2, "O": -2}):
        print(miller, slab_.top, "symmetric" if slab_.symmetric else "two faces",
              "polar" if slab_.polar else "not polar")
```

A molecule may hold the surface by two atoms, and there may be several molecules
in the cell.  `bidentate_candidates` finds the pairs of sites as far apart as the
two atoms; `coverage_candidates` lists the distinct arrangements.  Both say how
many arrangements of the cell each candidate stands for:

```python
from srxnkit.surfaces import bidentate_candidates, coverage_candidates

formate = Atoms("CHOO", [[0, 0, 0], [0, 0, 1.10], [1.12, 0, -0.56], [-1.12, 0, -0.56]])
bridging = bidentate_candidates(slab, formate, kinds=("top",))
print([(c.sites[0].label, c.sites[1].label, c.multiplicity) for c in bridging.candidates])

# half a layer of O on Cu(100): side by side, or across the square
from ase.build import fcc100

square = fcc100("Cu", (2, 2, 4), vacuum=8.0)
halves = coverage_candidates(square, [("O", 2)], kinds=("top",))
assert sorted(c.multiplicity for c in halves.candidates) == [2, 4]
```

Arrangements in which two adsorbates are nearer than a contact are left out and
counted (`n_crowded`); `crowded="flag"` keeps them with a failed verdict.

`coordination_numbers` gives the coordination of each surface atom, plain and
generalized (each neighbor counted by its own coordination,
doi:10.1126/science.aab3501), and that of any site:

```python
from srxnkit.surfaces import coordination_numbers

numbers = coordination_numbers(slab)
print({site.label: round(numbers.of_site(site), 2) for site in distinct})
# {'top1': 7.5, 'bridge2': 7.33, 'hollow3-L2': 6.95, 'hollow3-L1': 7.5}
```

`match_structures` says whether two structures are the same one, whatever their
numbering, origin and cell vectors, and if not, why:

```python
from srxnkit.atoms import match_structures
from srxnkit.surfaces import place_molecule

on_first, on_second = (place_molecule(slab, Atoms("O"), site, height_A="bonded")
                       for site in distinct[2:])
moved = on_first[::-1]
moved.positions += slab.cell[0] / 3
assert match_structures(on_first, moved).matched
print(match_structures(on_first, on_second).reason)     # fcc against hcp hollow
```

On a covalent surface `slab_sites` returns the dangling bonds, found from the
valences; `find_groups` returns reactive groups such as O-H.

### 4.3 A reaction network and its structures

TiCl4 on two hydroxyls, two steps deep.  No energy is computed:

```python
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from srxnkit.geometry import network_structures
from srxnkit.networks import half_reaction_network

surface = fcc111("Al", (3, 3, 2), vacuum=8.0)
metal, x = len(surface), surface.positions.copy()
for top in (9, 13):
    surface += Atoms("OH", positions=[x[top] + [0, 0, 1.9], x[top] + [0, 0, 2.87]])
surface.set_constraint(FixAtoms(range(metal)))

t = 2.17 / 3**0.5
ticl4 = Atoms("TiCl4", positions=[[0, 0, 0], [t, t, t], [-t, -t, t], [-t, t, -t], [t, -t, -t]])

network = half_reaction_network(surface, ticl4, max_depth=2)
for edge in network.edges:
    print(network.names[edge.source], "->", network.names[edge.target], edge.family, edge.paths)
released = [k for k, s in network.states.items() if dict(s.gas).get("ClH") == 1]
assert len(released) == 4                    # HCl has left

structures = network_structures(network, surface, {"Cl4Ti": ticl4})
assert all(s["mismatched"] == 0 for s in structures.values())   # the bonds of its graph
```

`edge.paths` counts the equivalent ways a step can happen: four for the four
chlorides.  With `families="bond_change"` the steps come from valence alone,
every way to break and form up to two bonds, instead of from templates.
Molecules alone are given to `gas_phase_network`.

Three things are left out of a network from a slab: a proton that moves between two groups
no adsorbate touches (give `HydrogenTransfer()` in `families` to have it), a molecule
or ligand on a cation with six or more non-metal neighbors and none of its element with
more, and an atom bonded to several lattice atoms that no one place reaches.  The verdict
`network.placeable` names the last; `fit_sites=False` keeps them, which a surface that
rearranges needs.

A ligand that may leave takes no site: water reacts with a chloride on five-fold Ti.
Without `roles`, `coreactant_network` knows such a ligand by its one center; name those
between two centers as ligands in `roles`.  Neighbors are counted once each, so in a cell
so small that an atom is bonded to two images of one neighbor a full cation looks open:
repeat the cell (TiO2(110) needs 2x2).

Two settings add steps to those of `families="bond_change"`, which otherwise joins atoms
only within `reach` and leaves every bond of the slab alone:

- `touching=True`: atoms of two ligands or groups may bond when they reach each other as
  each turns about the atom that holds it, by their van der Waals radii.  Where several
  atoms tie one to the slab, as a silicon on two N, it stays, and what hangs from it by one
  bond turns: the H of its methyl about the carbon, while a Cl stays in place.  The places are
  those of the slab given, so an atom reaches nothing in this way once its own ligand has
  changed.  `touching_slack_A` adds to the radii, for atoms that give way in the step; more
  of it also joins ligands that never meet.
- `displace_groups=True`: a group held by one atom of the slab may leave as that atom bonds
  to something else, as in `Si-OH + NH3 -> Si-NH2 + H2O`, also where roles call the atom
  substrate.  It keeps its other bonds.

A metal takes any number of bonds in these steps; `max_bonds={"Ti": 6}` limits it.

With only end states to compare, look at the edge's `label` too: a proton passed on through
a surface group ends in the same state as one that moves directly.

Silicon and germanium also react through molecules in which they have two bonds
and a lone pair, such as SiH2.  Name such elements in `divalent`; without it
silane has no reaction:

```python
from ase.build import molecule
from srxnkit.networks import gas_phase_network
from srxnkit.reactions import molecules_of

pyrolysis = gas_phase_network(molecule("Si2H6"), divalent=("Si",), max_depth=1)
products = {molecules_of(state) for state in pyrolysis.states.values()}
assert products == {("H6Si2",), ("H2", "H4Si2"), ("H2Si", "H4Si")}
```

The second half goes the same way with `coreactant_network(slab, molecule)`, on a
slab whose `center` atoms carry ligands: water exchanges them, and an oxidant
such as O3 burns them.  `max_doses` is how many molecules may be used; a methyl
takes three O3 to a formate, four to a bicarbonate.

The network is computed with a potential that describes the bonds that change.
EMT does not; use a reactive potential or an electronic-structure code:

<!-- not run: needs a reactive potential -->
```python
from srxnkit.networks import explore_network

result = explore_network(network, surface, {"Cl4Ti": ticl4, "ClH": hcl}, calculator,
                         max_step_eV=1.0)
result["realized"]["levels_eV"]     # infinite where the graph did not survive relaxation
result["pruned"]                    # the network that is left
result["bands"]                     # the steps that were computed
result["guards"].trusted
```

Each band says `trusted`, and where it is not, `failure`: one of `atoms.path_record.FAILURES`, such
as `disconnected_descent`, with the names of the checks that failed in `failed_checks`.
`force_calls` are those of the search and its verification.  A step computed alone with
`networks.measure_transition` has the same fields.  `saddle_sides` says where the saddle of a band
leads, trusted or not: the `mode`, and for both descents the structure, the `relation` to the end
it is `related_to` and `energy_over_end_eV`.  A refused step can be judged from it without a force call.

A state or a band whose calculation raises does not stop the others: it is left out,
its record has the `error`, and the verdict `network.computed` fails.  Only an error of the
clean surface or of a gas molecule is raised, because every level needs them.  A long run is
kept as it goes, and taken up again where it stopped:

<!-- not run: needs a reactive potential -->
```python
result = explore_network(network, surface, {"Cl4Ti": ticl4, "ClH": hcl}, calculator,
                         workdir="run", resume=True,
                         identity="bond_graph",     # a by-product that drifted is no other state
                         lift_A=0.0)                # the band ends with it beside the surface
```

`resume` reads what is in `workdir` from the same structures, settings, calculator class and
parameters, and computes the rest, with what raised before.  Two models that say nothing of
themselves look the same: give each a folder of its own.  A band's record has the structures
`initial`, `saddle`, `final` and `images`, also written as extended XYZ.  The barriers to
report come from a better calculator, which begins at those saddles:

<!-- not run: needs a reactive potential -->
```python
from srxnkit.networks import read_bands, refine_network_bands

refined = refine_network_bands(read_bands("run"), accurate, fast_calculator=calculator,
                               workdir="run", resume=True)
```

Each refined record has `ends_kept`: where it is false, a state of the fast calculator is no
minimum of the accurate one, and the barrier is of another step.  Levels stay those of the
fast calculator.

### 4.4 First images that keep the ligands whole

```python
import numpy as np
from srxnkit.graphs.bonds import molecule_bonds
from srxnkit.numerics import rotation_about
from srxnkit.paths import image_report, ligand_images, match_ligands

symbols = ticl4.get_chemical_symbols()
bonds = molecule_bonds(ticl4)
start = ticl4.positions
end = (start @ rotation_about([1, 2, 3], np.radians(100)).T)[[0, 3, 1, 4, 2]]   # renumbered

order, _ = match_ligands(start, end, symbols, bonds, bonds)
images = ligand_images(start, end[order], symbols, bonds, n_images=5)
report = image_report(images, symbols, bonds)
assert len(images) == 7                      # both ends included
assert report.squeeze > 0.99 and report.stretch < 1.01     # no bond changed its length
```

`minimum_energy_path` does this itself.  Call it directly to give the images to
another program.

### 4.5 Your own potential

Layers below `atoms` know nothing of ASE.  An objective is a function from a flat
vector to an energy and forces:

```python
import numpy as np
from srxnkit.paths import NEBSettings, nudged_elastic_band


def double_well(x):
    """One particle: minima at x = -1 and 1, a saddle of height 1 at the origin."""
    energy = (x[0] ** 2 - 1) ** 2 + 2.0 * (x[1] ** 2 + x[2] ** 2)
    return energy, -np.array([4 * x[0] * (x[0] ** 2 - 1), 4.0 * x[1], 4.0 * x[2]])


band = nudged_elastic_band(double_well, np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]),
                           NEBSettings(n_images=5, fmax=0.01))
assert band.converged and abs(max(band.energies_eV) - 1.0) < 1e-3
```

An ASE calculator is passed as it is; one of a machine-learned potential is loaded by name
([4.10](#410-how-a-precursor-falls-apart-and-its-barriers-by-two-potentials)).

### 4.6 What each atom is for: roles

A bond graph does not say which pieces are meant to react.  On a surface where an
inhibitor keeps the precursor off, the inhibitor's own C-H and C-O bonds count like
any others, and a third of the steps below take it apart.  `StructureRoles` says it: a role for each atom, groups that go
together, and the atoms that do not move.

| Role | What it is | Its bonds may change |
|---|---|---|
| `substrate` | the solid | no |
| `reactive_group` | O-H, N-H, a dangling site | yes |
| `precursor`, `ligand` | the center and what it holds | yes |
| `coreactant` | water, ozone, ammonia | yes |
| `inhibitor`, `spectator` | what blocks the surface, or only takes room | no |

Methoxy on one of four sites, three hydroxyls, and TiCl<sub>4</sub> from the gas:

```python
import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from srxnkit.geometry import network_structures
from srxnkit.graphs.bonds import graph_data, molecule_bonds
from srxnkit.graphs.roles import StructureRoles, attach_roles, read_roles
from srxnkit.networks import enumerate_network, half_reaction_network
from srxnkit.reactions import BondChange, Molecule, NetworkState

surface = fcc111("Pt", (2, 2, 2), a=4.8, vacuum=9.0)       # 0-7
top = surface.positions[4:].copy()
for k in range(3):                                         # 8-13: three O-H
    surface += Atoms("OH", top[k] + [[0, 0, 2.0], [0.75, 0, 2.6]])
surface += Atoms("OCH3", top[3] + [[0, 0, 2.0], [0, 0, 3.43], [1.03, 0, 3.8],
                                   [-0.51, 0.89, 3.8], [-0.51, -0.89, 3.8]])   # 14-18
surface.set_constraint(FixAtoms(range(4)))
s = 2.17 / 3**0.5
chloride = Atoms("TiCl4", [[0, 0, 0], [s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]])

roles = StructureRoles.from_atoms(
    {"substrate": range(8), "reactive_group": range(8, 14), "inhibitor": range(14, 19)},
    groups={"methoxy": range(14, 19)}, frozen=range(4))
state = NetworkState.from_graph(dict(enumerate(surface.symbols)), molecule_bonds(surface))
steps = [BondChange(molecules=(Molecule.from_graph(graph_data(chloride), center=0),), reach=5)]
anything = enumerate_network(state, steps, framework=range(8), max_depth=1)
intended = enumerate_network(state, steps, framework=range(8), max_depth=1, roles=roles)
print(len(anything.states), len(intended.states))          # 376 58

methoxy = set(range(14, 19))


def touched(network):
    before = network.states[network.root].bonds
    return sum(any(methoxy & set(bond) for bond in before ^ state.bonds)
               for state in network.states.values())


assert touched(anything) > 100 and touched(intended) == 0            # 118 and 0
```

The builders that start from a slab let only the chosen `group`, the bare metal atoms
and loose molecules react; with roles it is what the roles say.  They read the roles
from the slab.  The structures built from such a network keep the inhibitor where it was, move
each ligand as one piece, and carry the roles of all their atoms, those of the
molecule from the gas too:

```python
attach_roles(surface, roles)                               # in atoms.info; a file keeps them
network = half_reaction_network(surface, chloride, max_depth=1, reach_A=4.0)
built = network_structures(network, surface, {"Cl4Ti": chloride})
adduct = next(b["atoms"] for b in built.values() if len(b["atoms"]) == len(surface) + 5)
there = read_roles(adduct)
print(sorted(there.of("precursor")), len(there.groups_of("ligand")))    # [19] 4
assert np.allclose(adduct.positions[14:19], surface.positions[14:19])
```

- **No roles, no change.**  Every function works as before on a structure without them.
- **To let the inhibitor react too**, name it:
  `reactive_roles=(*REACTIVE_ROLES, "inhibitor")`, with `REACTIVE_ROLES` of
  `graphs.roles`.
- **`infer_roles`** guesses roles from bonds.  It never guesses an inhibitor, which
  differs from a ligand in what it is for and not in its graph.
- **`network.role_integrity`**, in the report of `realize_network`, fails when a
  relaxation broke a bond that should have held: this potential takes the inhibitor
  apart.
- Atoms that the symmetry of the surface exchanges must have the same role;
  otherwise the network is refused, and `symmetry=False` builds it.

### 4.7 What an inhibitor leaves open

`surfaces.steric_fit` says whether a rigid molecule has room on a site, among all that is
there, periodic images included.  The sites need no order: an amorphous surface is as good
as a crystal.  Here eight of 16 hydroxyls get an SiCl<sub>3</sub>, each in the first of 24
orientations that is clear:

```python
import numpy as np
from ase import Atoms
from ase.build import molecule
from srxnkit.graphs.contacts import CONTACT_SCALE
from srxnkit.surfaces import evaluate_precursor_blocking, find_groups
from srxnkit.surfaces.steric_fit import Body, Surroundings, anchors_of, random_turns

flat = np.array([[4.6 * i, 4.6 * j, 5.0] for i in range(4) for j in range(4)])
silica = Atoms("Si16O16H16", np.vstack([flat, flat + [0, 0, 1.63], flat + [0, 0, 2.60]]),
               cell=[18.4, 18.4, 25.0], pbc=(True, True, False))
body, rng = Body.of(molecule("SiCl4")[:4]), np.random.default_rng(0)       # Si binds

covered, held = silica.copy(), 0
for oxygen in range(16, 32, 2):
    group = next(g for g in find_groups(covered, "O-H", side="both", operations=())
                 if g.parent == oxygen)
    anchor, = anchors_of(covered, [group])
    x, there = covered.get_positions(), np.ones(len(covered), bool)
    there[list(anchor.leaving)] = False                                    # its H goes
    center = x[oxygen] + anchor.offset(covered, "Si")
    poses = body.x @ (anchor.axis @ random_turns(rng, 24, 60.0)).transpose(0, 2, 1)
    around = Surroundings(covered.get_chemical_symbols(), covered.cell[:], covered.pbc)
    clear = around.fits(body, poses, center, x, there,
                        Surroundings.bonds_from(covered, [anchor]), CONTACT_SCALE)
    if clear.any():
        covered = covered[there] + Atoms(body.symbols, center + poses[clear.argmax()])
        held += 1
```

`evaluate_precursor_blocking` puts a whole precursor on each hydroxyl that is left, as near
as two atoms that are not bonded come, and calls the site blocked when no orientation is
clear (the probe of G. Kim, S. Han and Y. Kang, arXiv:2610.22911):

```python
left = find_groups(covered, "O-H", side="both", operations=())
flat_methyls = 1.96 * np.array([[0, 0, 0], [1, 0, 0], [-0.5, 0.75**0.5, 0],
                                [-0.5, -0.75**0.5, 0]])
probe = Atoms("AlC3", flat_methyls)                    # Al(CH3)3 without its H
report = evaluate_precursor_blocking(covered, left, probe, occupied=held)
assert report.total_sites == 16 == held + report.unreacted_sites
print(held, report.accessible_sites, round(report.blocking_efficiency, 2))
```

- **`occupied`** is how many sites inhibitors hold.  When the surface carries roles it is
  the number of inhibitor groups.
- **Geometry only.**  Nothing bends or moves aside, and nothing is weighed by an energy.
  The verdict `blocking.orientations` warns when many sites were reached in one orientation
  only: raise `orientation_tries`.
- **Which sites an inhibitor takes** at a temperature and a pressure is for `msdep`
  ([8.2](#82-what-msdep-imports)).

### 4.8 Interactive Viewer & Editor (`srxnkit.studio`)

```sh
python -m srxnkit.studio examples/
```

serves one page to the browser of this computer (`srxnkit-studio` is the same command).  On
a server without a screen, start it there and forward the port from your own computer, then
open `http://localhost:8765`:

```sh
python -m srxnkit.studio runs/ --no-browser --port 8765
ssh -L 8765:localhost:8765 user@host
```

- **Files.**  Every `.extxyz`, `.xyz` and `.cif` below the folder, and every folder of
  results with a `manifest.json`: its verdicts with what each does not see, its table, its
  figures.
- **View.**  Drag to turn, Ctrl+drag or the right button to shift, wheel to zoom.  Click an
  atom for its place, its role and its distance from the last one; Shift+click selects
  several.  Color, opacity and visibility are set for each role.  A band plays with the
  energy and the largest force of each frame.
- **Edit.**  Add, move and delete atoms, assign roles and groups, or guess the roles from
  the bonds; undo and redo.  Red rings mark atoms that are too near each other.
- **Save.**  Only as `.extxyz`, with the roles.  The other frames of the file stay as they
  are, letter by letter.  When atoms were moved, added or deleted, the energy and the forces
  of that frame are left out, for they belong to another structure.  A file that another
  program has changed since is not overwritten.
- **Who can reach it.**  Nothing outside the folder is read or written, and only this
  computer is answered.  Others with an account on it can reach the port: `--token` asks
  for a secret that is in the address it prints.  `--host` opens it to the network,
  unencrypted; prefer `ssh`.  `--read-only` saves nothing and runs nothing.

**Run: steps one after another, in the background.**  Under *Run*, choose a kind of step and
*Add Step*, fill in what is marked with `*`, name the folder `runs/<name>` and press *Run
Workflow*.  One run goes at a time and the others wait; each can be canceled, with every
process it started.  *Open Result* shows its verdicts, table and structures.

| Step | What it calls | Structures for later steps |
|---|---|---|
| `generate_slabs` | `surfaces.generate_slabs` | `slab`, `slabs` |
| `surface_sites_and_sterics` | `surfaces.find_adsorption_sites`, `find_dangling_bonds` or `find_groups`; `coordination_numbers`, `buried_volume`, `evaluate_precursor_blocking` | `structure` |
| `place_adsorbates` | `surfaces.adsorption_candidates`, `bidentate_candidates`, `dissociated_candidates` or `coverage_candidates` | `candidates`, `first` |
| `reaction_network` | `networks.half_reaction_network`, `coreactant_network`, `decomposition_network` or `gas_phase_network`; `geometry.network_structures` | `structures` |
| `network_barriers` | `networks.released_molecules`, `realize_network`, `prune`, `network_bands`, or `realize_gas_network` and `gas_network_bands`; `refine_network_bands` | `states`, when any is a minimum |
| `relax_structures` | `surfaces.relax_candidates` when the clean slab is given, else `atoms.relax_to_minimum` | `relaxed`, `lowest` |
| `minimum_energy_path` | `atoms.minimum_energy_path`, `atoms.refine_barrier_with_calculator` | `band`, `saddle`, `initial`, `final` |
| `export_handoff` | `export.msdep_handoff` | none: `data/handoff.json` |

`network_barriers` comes after a `reaction_network` of the same workflow.  Its table has a row
for each step: `trusted` says whether the barrier can be used, `failure` why not (the names are
those of `atoms.path_record.FAILURES`), `outcome` what the number is or why there is none.
`level_change_eV` is between the relaxed states, the by-products far away.
A surface step that only brings a molecule near gets no band.  The bands and saddles found are
in `structures/`, written as they are done.  It takes long: with *Bands* off it stops at the
energies of the states, which show what is worth a band.

A workflow is a JSON file, from *Export workflow.json* or written by hand:

```json
{"schema_version": "srxnkit.workflow.v1", "name": "N on Cu(100)", "out_dir": "runs/my_job",
 "steps": [
  {"task": "generate_slabs", "parameters": {"element": "Cu", "crystal": "fcc", "a_A": 3.61,
    "miller": [1, 0, 0], "repeat": [2, 2], "fixed_layers": 2}},
  {"task": "place_adsorbates", "parameters": {"slab": "$step.0.slab", "molecule": "$molecule.N"}},
  {"task": "relax_structures", "parameters": {"structures": "$step.1.candidates",
    "slab": "$step.0.slab", "calculator": "emt"}}]}
```

- **Structures** are files below the folder, written with `/` on every system; what an
  earlier step made, `$step.<number from 0>.<name>`; or a small molecule of ASE,
  `$molecule.CO`.  `[2]` at the end takes the third frame.
- **Without a browser**, the same on Windows and Linux:

  ```sh
  python -m srxnkit.studio.runner runs/my_job/workflow.json
  python -m srxnkit.studio.runner workflow.json --root my_folder
  ```

  A `workflow.json` in the folder of its results knows where its paths start; for any other
  it is the folder you are in, or `--root`.  Running again replaces the files of the last
  run and no others.  The exit code is 0 when every step ran, 1 when one failed, 2 when the
  workflow is refused.  Whether to believe the result is `trusted` in `manifest.json`.
- **What it writes**: `manifest.json`, `workflow.json` with every default filled in,
  `run.log`, `job_status.json`, `data/results.json`, `data/table.csv` and
  `structures/step<number>_<name>.extxyz`.
- **What a workflow cannot do**: name a command, a Python module, a file of weights or a
  path outside the folder.  Calculators go by name: `emt`, `sevennet:7net-omni`,
  `mace:medium`, `chgnet`, `mattersim`, those that are installed; the first use of a model
  can download it.  For your own calculator call the functions from Python.
- **When the server ends**, its runs end with it.  For days of computing use the command
  above.

The edits are plain functions in `srxnkit.studio.edits`, for use without a browser:

```python
from ase.build import fcc111
from srxnkit.studio.edits import apply_structure_edit, close_contacts

slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
slab, roles = apply_structure_edit(slab, None, dict(
    action="add_atom", symbol="O", relative_to=18, offset_A=(0, 0, 1.0)))
print(close_contacts(slab)[0][:2])                     # (18, 27): too near
slab, roles = apply_structure_edit(slab, roles, dict(
    action="move_atoms", indices=[27], delta_A=(0, 0, 0.8)))
assert not close_contacts(slab)
```

### 4.9 How much room a molecule takes (`srxnkit.surfaces.sterics`)

Three questions, for hard atoms and rigid molecules: what one molecule covers, how near a
second one comes, and how open a place is.

```python
from ase.build import fcc111, molecule
from srxnkit.surfaces import (adsorption_footprint, approach_solid_angle, buried_volume,
                              pairwise_exclusion_radius)

ammonia = molecule("NH3")                              # stands on its nitrogen
shadow = adsorption_footprint(ammonia, binding=0)
print(round(shadow.swept_radius_A, 2), round(shadow.projected_area_A2, 1))

pair = pairwise_exclusion_radius(ammonia)              # two of them, spinning and tilting
print(round(pair.min_clearance_distance_A, 2), round(pair.free_rotation_distance_A, 2),
      round(pair.effective_radius_A, 2))
assert pair.verdicts.trusted
assert pair.min_clearance_distance_A < 2 * pair.effective_radius_A < pair.free_rotation_distance_A

metal = fcc111("Pt", (4, 4, 3), vacuum=8.0)
top = int(metal.positions[:, 2].argmax())
crowded = metal.copy()
crowded.extend(ammonia)
crowded.positions[-4:] += metal.positions[top] + [2.8, 0, 2.1] - ammonia.positions[0]
for slab in (metal, crowded):
    print(round(buried_volume(slab, top).percent_buried, 1),
          approach_solid_angle(slab, top).open_fraction)
```

- **The effective radius** is that of the hard disks that exclude the same area:
  $B_2 = \frac12\int (1 - f(r))\,2\pi r\,dr$ with $f(r)$ the clear fraction of the
  orientations at the distance $r$, and $R = \sqrt{B_2 / 2\pi}$.  For one atom it is the
  radius of the atom.  $\sqrt{B_2 / \pi}$, also in use, is $\sqrt2$ times as much.
- **Bound or on its way in.**  Give the fragment that stays, or the whole molecule with
  the atom that binds.  Two species: `pairwise_exclusion_radius(a, b, binding_b=1)`, and
  `height_offset_A` when the second is still higher.
- **How the orientations are taken.**  Any turn about the normal, tilts up to
  `max_tilt_deg`, all alike.  The verdict `sterics.orientations` warns when the radius is
  uncertain by more than 2 %.  The shortest and the longest distance are the extremes of what
  was tried, and move a little with `n_orientations`.
- **The radii of the atoms** are 0.8 times van der Waals for how near molecules come, and
  the full ones for `buried_volume`.  Published buried volumes mostly leave out the
  hydrogens and widen the radii: pass `exclude` and `contact_scale=1.17`.
- **`approach_solid_angle`** rolls a ball in along straight lines.  At an atom the ball rests
  on it; at a point, its center is there.
- `mean_projected_area`, `exposed_atoms` and `site_spacing` are the shadow over all
  directions, the atoms seen from above, and the density and spacing of sites.

### 4.10 How a precursor falls apart, and its barriers by two potentials

`decomposition_network` lists what heat does to a precursor that is already on the
surface, with no second molecule: the ways its ligands break, each edge named for its
mechanism.  Structures and bonds are enough, no energy is computed.

```python
from ase import Atoms
from ase.build import fcc111

from srxnkit.networks import compare_with_bond_changes, decomposition_network, step_ends

# Al(CH3)2 on an oxygen of Pt(111)
surface = fcc111("Pt", (3, 3, 2), vacuum=10.0)
oxygen = surface.positions[-1] + [0, 0, 2.0]
surface += Atoms("OAl", [oxygen, oxygen + [0, 0, 1.75]])
for side in (1, -1):
    carbon = oxygen + [1.7 * side, 0, 2.73]
    surface += Atoms("CH3", carbon + [[0, 0, 0], [0.9 * side, 0, -0.62], [0.1 * side, 0.89, 0.62],
                                      [0.1 * side, -0.89, 0.62]])

network = decomposition_network(surface, center="Al", include_radicals=True)
for edge in network.edges:
    print(edge.family, "|", network.describe(edge.target), "| like ways:", edge.paths)
assert {e.family for e in network.edges} == {
    "alpha_abstraction", "reductive_elimination", "homolysis"}      # no beta hydrogen

methane = next(e for e in network.edges
               if network.states[e.target].gas_dict == {"CH4": 1})
initial, final, placement = step_ends(network, surface, methane)    # not relaxed
assert placement.ok
print(len(compare_with_bond_changes(network).only_bond_changes), "steps have no name")
```

| Edge | Step |
|---|---|
| `beta_h_elimination`, `beta_alkyl_elimination` | M-X-A-Z to M-Z and X=A: an imine from an amide, an alkene from an alkyl, a ketone from an alkoxide |
| `alpha_abstraction` | M-A-H to H-M=A, or with another ligand to M=A and L-H |
| `metallaziridine` | an amide's C-H gives its hydrogen to another ligand, the carbon binds: M, N and C in a ring |
| `six_center_elimination` | the hydrogen of the third atom goes to N or O, an alkene leaves; or to a ligand that leaves, closing a ring of four |
| `intraligand_cleavage` | C-N, C-O or Si-N breaks, an amide becomes an imido, an alkoxide an oxo |
| `reductive_elimination` | two ligands leave as one molecule |
| `homolysis` | a bond breaks into two radicals; only with `include_radicals=True` |

- **Which atoms react.**  With roles ([4.6](#46-what-each-atom-is-for-roles)) the precursor
  and its ligands, nothing else; the bonds of the substrate and of an inhibitor stay.
  Without, the `center` and the pieces bonded to it that hold no metal and no fixed atom
  and do not run through the cell.
- **A graph is not a mechanism.**  The hydrogen of `M-O-C-C-H` may reach the oxygen over a
  ring of four or of six: one step here.  The band says which.
- **What has no name** is `compare_with_bond_changes(network)`: the steps of up to two bonds
  that valence allows and no rule makes, most of them of high energy.

A potential is loaded by name, and only then is its package needed:

```python
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms

from srxnkit.atoms import (load_umlip, minimum_energy_path, refine_barrier_with_calculator,
                           relax_to_minimum)

fast, accurate = load_umlip("emt"), load_umlip("ase.calculators.emt:EMT")

slab = fcc100("Al", size=(2, 2, 2))
add_adsorbate(slab, "Au", 1.7, "hollow")
slab.center(axis=2, vacuum=5.0)
slab.set_constraint(FixAtoms(range(4)))
start = relax_to_minimum(slab, fast.calculator)["atoms"]
end = start.copy()
end.positions[-1, 0] += slab.cell[0, 0] / 2

screened = minimum_energy_path(start, end, fast.calculator)
refined = refine_barrier_with_calculator(screened, accurate, fast_calculator=fast)
print(refined["comparison"]["change_eV"], refined["comparison"]["force_calls"])
assert refined["trusted"] and refined["verification"]["order"] == 1
```

With real potentials the two lines are `load_umlip("sevennet:7net-nano")` and
`load_umlip("sevennet:7net-mf-ompa", modal="mpa")`; also `"mace:medium"`, `"chgnet"`,
`"mattersim"`, or `"<module>:<callable>"`.

- **What refinement does.**  Both minima are relaxed with the accurate potential and the
  saddle is followed from where the fast one had it, starting with the Hessian of the fast
  one, which costs the accurate one nothing.  Then its imaginary modes are counted and both
  descents compared with the minima.  Where the two potentials prefer different
  conformers, pass `identity="bond_graph"`.
- **Another saddle.**  The accurate potential may have a lower one that the fast one never
  led to; nothing here looks for it.
- **Radicals and O2.**  None of these potentials knows unpaired electrons.  A network that
  makes radicals or changes the O2 in the gas gets the verdict `mlip.spin_coverage`, a
  failure, wherever its energies are computed.  A calculator with spin is loaded with
  `spin_polarized=True`.
- **What it ran with** (package, version, model, device, training set) is under
  `provenance` in every artifact.
- **Dispersion** (`dispersion="pbe"`) is D3(BJ) for that functional, added to a potential
  trained without it.
- **A model that is not on the machine** is downloaded by its package at the first use.

## 5. The layers

| To get | Start in |
|---|---|
| a barrier, a minimum, a saddle | `atoms` |
| slabs, sites, adsorbed molecules | `surfaces` |
| a reaction network, generated, computed and drawn | `networks` |
| computed steps in a file for a kinetics code | `export` |
| the structure of a bond graph | `geometry` |
| the reason a result is not trusted | `validation` |

The others are what these are built of, on plain arrays and graphs.

### Settled and experimental

What is settled changes its names and its results only with an entry in `CHANGELOG.md` that says how to
follow.  What is experimental may change or go in any version: it was tried on few systems, or on toy
potentials and EMT only.

| Settled | Experimental |
|---|---|
| `numerics`, `validation`, `symmetry`, `graphs`, `reactions`, `geometry` | `surrogate`, and what is built on it: `atoms.surrogate_transition_state`, `refine="surrogate"`, `method="surrogate"` |
| `saddles`, `paths` | `surrogate.BarrierModel`, `atoms.transition_descriptors`, `atoms.guessed_saddle` |
| `atoms`: minima, saddles, bands, modes, `match_structures`, `load_umlip`, `refine_barrier_with_calculator` | `atoms.force_bias_walk`, `atoms.collect_rearrangements` |
| `surfaces` | `networks.explore_network`, `explore_gas_network` and `refine_network_bands`: no network has been computed to its end with a machine-learned potential yet |
| `networks`: generating, drawing and building the states | `networks.decomposition_network` |
| `export.msdep_handoff` | `networks.TransitionStore`, `measure_transition`, `measure_approach`, `measure_network`, `learn_transitions`; `export.write_event_catalog`; `studio` |

Each imports only those above it in this list.  `docs/MODULE_MAP.md` says which
function answers which question.

### numerics
`minimum_image`, `reduced_lattice`, `neighbors_within` (every image within a cutoff),
`rotation_about`, `rotation_onto`,
`kabsch_rotation`, `kabsch_align`, `unit_vector`, `on_one_line`, `trapezoid`,
`union_of_disks` (their area, exactly), `hemisphere_directions`;
`check_positions`, `check_cell`, `check_settings` refuse bad input; `units` holds the
CODATA 2018 constants and conversions.  `accel`: whether the compiled kernels are in
use, and on how many threads.  `parallel`: one function of many items in several
processes ([10. Speed](#10-speed)).

### validation
`verdicts`: `Verdict`, `GuardReport`.  `transition_checks`: whether a search converged,
the order of a stationary point, whether it connects its ends, whether a band
started well.  `modes`: vibrational modes from a finite-displacement Hessian,
whole or over an active region.  `active_regions`: the atoms to displace.
`mode_localization`: how many atoms a mode moves.  `mode_checks`: the verdicts on modes.
`mode_reduction`: the displacements a symmetric structure needs.  `provenance`,
`records`: versions, hashes, and records written without losing the previous one.  In a
record `srxnkit` is the version and commit of the library that computed it, `dirty` when its
files were changed since, `"unknown"` for an installed copy; `working_folder` is the commit
of the folder the run was started in (`git` in older records).
`role_checks`: did the atoms that should not react keep their bonds.

### symmetry
`surface_operations`, `layer_group`, `crystal_operations` (through spglib),
`analyze_molecule` for the rotational symmetry number, `orbits`, `stabilizer`, and
`SurfaceLattice` for arrangements of adsorbates on a lattice of sites.

### graphs
`bonds`: who is bonded, connected pieces, ligands, the atoms by which a pi system
holds a metal, isomorphisms.  `elements`: valences, electronegativities, radii.
`contacts`: how close two atoms may come.  `identity`: one name for one graph.
`relabeling`: the numbering of least motion that keeps every bond.
`roles`: what each atom is there for ([4.6](#46-what-each-atom-is-for-roles)).

### reactions
`NetworkState`, a state as a bond graph, and the rules by which it reacts.
Families include adsorption, ligand exchange, hydrogen transfer, oxidative
addition, reductive elimination, metathesis, homolysis and the change of
hapticity.  `decomposition_families`: how the ligands of a bound precursor break
([4.10](#410-how-a-precursor-falls-apart-and-its-barriers-by-two-potentials)).
`BondChange` needs no template.  `valence`: closed shells and bond orders.

### geometry
`embed_graph`, `build_structure`, `network_structures`: structures from graphs;
`state_of` reads a structure back; `reaction_pairs` builds both ends of one step.

### saddles
`minimize`, `relax_with_mode_following` (to a true minimum), `dimer_search`,
`artn_search`, `eigenvector_following`, `descend_from_saddle`; `curvature.davidson_lowest`,
the lowest mode from a few forces and a rough Hessian.
`bond_change_direction` gives the push for a step from its bonds.

### paths
`nudged_elastic_band`, `string_path`, `energy_profile`, `spline_maximum`,
`ligand_images`, `match_ligands`, `image_report`, and `ConnectionGraph`, the minima
and saddles found so far with the next pair to join.

### surrogate

Saddles with few evaluations.  `surrogate_saddle_search` learns a surface from the energies
and forces computed so far, alone or as the difference to a cheap `prior`, and computes one
structure a round where that says most.  The saddle is accepted by the costly potential
alone: its force, and its Hessian (two calls for each free coordinate).  For ASE structures
`atoms.surrogate_transition_state(initial, final, calculator, prior_calculator=...)`; with
`coordinates="inverse_distances"` structures are compared by their distances.  Worth it
where one energy takes longer than about a tenth of a second; what was measured, and where
it gains little, is in `docs/surrogate_ts_report.md`.

The surface is a Gaussian process unless `model=` names another `SurrogateModel`:
`RandomFourierRegression`, `SplineRegression` or `LastLayerCorrection`, which corrects a cheap
potential through its own features.  Their cost does not grow with the structures known, but
they follow only as many numbers as they have functions.  Take the Gaussian process where
tens of structures are enough, which was every case tried; `docs/surrogate_ts_benchmark_report.md`
compares them with each other and with the searches on the surface itself.  Every model has
`update(x, energy, forces)` and `predict(x)`.

`BarrierModel` is another kind: it learns the barriers of whole transitions from descriptors of
their ends (`atoms.transition_descriptors`) and gives each with a standard deviation.
`grouped_errors` says how it does on a substrate or an adsorbate it has not seen.

### atoms

`force_bias_walk` moves every atom at once, more often along its force than against it (tfMC),
and refuses no step; `collect_rearrangements` relaxes a structure of the walk every so often
and keeps each change of bonds as a pair of minima, which `minimum_energy_path` takes.  It is
a search: steps of the walk are no time.  It takes the frames of molecular dynamics as well:

<!-- not run: thousands of evaluations; tests/test_tfmc.py runs the same on N on Cu(100) -->
```python
from srxnkit.atoms import (
    ForceBiasSettings, collect_rearrangements, force_bias_walk, minimum_energy_path)

walk = force_bias_walk(atoms, calculator, 4000, ForceBiasSettings(temperature_K=700.0))
for pair in collect_rearrangements(walk, calculator, check_every=200)["candidates"]:
    path = minimum_energy_path(pair["initial"], pair["final"], calculator)
```

`relax_to_minimum`, `minimum_energy_path`, `find_saddle`, `connected_path`,
`barrier_between`, `modes_from_calculator`, `relaxed_molecule`: the layers above on
any ASE structure and calculator, each with its checks and its artifact.
The path searches take their settings as keywords, or as one record to keep and use
again: `minimum_energy_path(a, b, calc, options=MinimumPathSettings(refine="eigenvector"))`,
`ConnectedPathSettings` for `connected_path`, and `SaddleSearchSettings` for
`find_saddle`.  The functions of `networks` take theirs the same way
(`networks.network_settings`).
`load_umlip`, `refine_barrier_with_calculator`, `spin_coverage`: machine-learned potentials.
`match_structures`: are two structures one.  `artifact_types`: the keys of each
artifact as types (`MinimumArtifact`, `SaddleArtifact`, `PathArtifact`,
`ConnectedPathArtifact`), which an editor completes and a type checker reads.

### surfaces
`slab_sites`, `find_adsorption_sites`, `find_dangling_bonds`, `find_groups`,
`place_molecule`, `adsorption_candidates`, `dissociated_candidates`,
`generate_slabs`, `bidentate_candidates`, `coverage_candidates`, `coordination_numbers`,
`relax_candidates`, `scan_slab_size` with `smallest_converged`,
`diffusion_moves` (the distinct hops and exchanges), `approach_profile` (is there a barrier on the
straight way in; `networks.measure_approach` searches for the saddle where there is),
`find_ligands`, `evaluate_precursor_blocking`, `steric_fit`, `sterics`
([4.9](#49-how-much-room-a-molecule-takes-srxnkitsurfacessterics)), `site_spacing`, and pictures.

### networks
A reaction network from beginning to end.

1. Generated: `half_reaction_network`, `coreactant_network`, `coadsorbed_network`
   and `gas_phase_network` from structures, `decomposition_network` for a precursor that
   is on the surface; `enumerate_network` and
   `enumerate_gas_network` from bond graphs.
2. Computed: `explore_network` and `explore_gas_network`, or stage by stage with
   `realize_network`, `prune` and `network_bands`.
3. Drawn: `drawings`.

Computing means: every state relaxed, the network
pruned, the steps that are left given bands, and minima the families did not
generate looked for by ARTn.  `networks.artifact_types` names the keys of what comes
back.

## 6. Reading a result that is not trusted

| Verdict | Usual cause | What to do |
|---|---|---|
| `transition.search_converged` | step limit; two ends that are not neighbors | look at the band; `connected_path` |
| `transition.stationary_order`, 0 | the climb slid back into a minimum | start nearer the top, more images |
| `transition.stationary_order`, 2 or more | a symmetric start holds the path on a mirror plane | displace the start, or follow the second mode |
| `transition.no_flat_direction` | nothing holds the structure along some direction | freeze it, or say with `rigid` what may move |
| `transition.connects_endpoints` | the saddle belongs to another step, or is one of several | look at `descent`; `connected_path`; `identity="bond_graph"` when a side reached the same bonds in another orientation |
| `transition.saddle_above_ends` | the search slid onto the saddle of another step, below an end | search again from the band with the calculator the barrier is for |
| `transition.band_intermediate_minima` | more than one step in the band | `connected_path` |
| `network.relaxed_graph` | a state is not a minimum of this potential | expected for some states; the network is pruned there |
| `network.clean_surface`, `network.reactants` | what every level is measured from changed its bonds on relaxation | mend the slab, its constraints or the potential |
| `network.refined_ends` | the accurate potential has other minima | the barrier is of another step; build its ends again |
| `law.atom_balance` | atoms lost or gained | an error in the input or a family; do not use the network |

A saddle that misses an end may still be of the step asked for.  `path["saddle"]["step_of_ends"]`
is `"yes"` when the bonds that break and form across it are those of the two ends, and each side
of `path["descent"]` has a `relation` to the end it is `related_to`: `"symmetric"`, the same
state moved by a symmetry of the held atoms, which moves the other end along; `"turned"`, the same but for a
methyl or a hydroxyl that has turned; `"same_sites"`, on other sites of the same kind;
`"same_bonds"`, held by the surface in another way, so that a minimum lies between; `"detached"`, with a molecule off
the surface that the end holds, a shallow well.  Then
`connected_path` joins the rest.  A step in which only bonds to the surface change, a hop or an
adsorption, is `"yes"` when the ends or their images under one symmetry operation were reached,
and otherwise `"no_change"`: the bonds among the molecules say nothing of it.

Of these only `"symmetric"` counts as reached for `trusted`: the operation that moved the ends
leaves the energies and the barrier as they are, whichever `identity` compares the ends.  The
verdict then reads "Passed by symmetry".  The saddle lies between the images, so do not put its
coordinates between the two ends given: `reached` stays `None` on that side, and
`barrier_between`, networks and the hand-off do not call the step elementary.

The log says the same while a calculation runs.  `vib.imaginary_modes` fails only what
should be a minimum; at a saddle `transition.stationary_order` counts the modes.
`modes_from_calculator` on a saddle of your own takes `expected_order=1`.

## 7. Troubleshooting

Look at what failed first; `detail` has the numbers, `interpretation` the usual
cause, `blind_to` what the check could not have seen:

<!-- not run: result is whatever a calculation returned -->
```python
for v in result["guards"]["verdicts"]:
    if v["severity"] in ("WARN", "FAIL", "LAW"):     # a WARN leaves the result trusted
        print(v["severity"], v["id"], v["detail"], v["interpretation"], v["blind_to"], sep="\n  ")
```

**The band jumps over the bond that breaks.**  `minimum_energy_path` runs finer
bands between the two images beside the top by itself
(`paths.saddle_from_band.resolve_band`), at most `max_bands` (5) in all.  Raise it
when `transition.band_resolves_bonds` warns.  On your own band, `resolve_band`
takes a function that runs one, and the bonds that change as `pairs`.

**The search for the saddle stalls.**  It is started again from where it
stopped, with a new Hessian (`paths.saddle_from_band.restarted_search`).  With
your own search, give each run a few tens of steps and let `max_restarts` repeat
it: a search that has lost the mode does not find it by going on.

**The barrier is right, the structure is off.**  A soft mode: with 0.02
eV/Å² a residual force of 0.003 eV/Å is still 0.15 Å.  Ask for less:
`refine_settings=DimerSettings(fmax=1e-3)`.

**`transition.no_flat_direction` fails.**  Nothing holds the structure along some
direction: an atom the potential does not see, or a molecule that floats
beside a surface.  Freeze it, or give `rigid` when the whole may move.

**Bonds of a state cannot be made** (`network.embedding`).  Its detail comes from
`geometry.placement_verdict`: the bonds that are missing, the atoms that were
held, and those for which there is no place among them.  More restarts do not
help there.  Leave the outermost non-metal atoms of the surface free: a
hydroxyl whose O is frozen straight above a metal atom keeps that atom from
taking a ligand; one that may lean makes room.  Freeze the layers beneath, and
the same ones in every state that is compared.

**Two metals are bonded, and should not be, or the other way round.**  Bonds are
read from distances, 1.2 times the sum of the radii.  Two metals with a non-metal
between them, which sees them at 80° or more, are bridged and not bonded, unless
a third metal is bonded to both, as in a metal surface under oxygen.  A metal
one atom thick and covered all over is the case this gets wrong; there, and for
other radii, pass `radii=` to `graphs.bonds.bond_pairs`.

**The cell is skewed.**  Any cell will do, left-handed ones too: distances use
the shortest vectors of the same lattice (`numerics.reduced_lattice`).  A slab
needs `a1` and `a2` in the xy plane and `a3` along z, and is refused otherwise.
Your own code should call `numerics.minimum_image` and not round fractional
coordinates.

**`ValueError`: ... not finite.**  A coordinate is not a number, mostly from a
relaxation that blew up.  The message names the atoms; look at the step before.

## 8. Limits, and where `srxnkit` stops and `msdep` begins

### 8.1 Limits

- A network holds the steps its families, reach and depth allow.  ARTn can show
  that a minimum is missing, not that none is.
- Bonds are read from distances.  A bond half broken is one or the other.
- `generate_slabs` cuts the crystal; it does not reconstruct a surface, and only
  flags a polar one.
- A saddle that passes every check is a saddle of this step.  That none is
  lower is not shown; `connected_path(..., lower_routes=True)` looks for one.
- `surfaces.steric_fit` and `evaluate_precursor_blocking` take molecules as rigid.
- Steps without templates are not complete (6 of 12 on a system the rules had not seen).  A step between two
  ligands on different metal atoms is not made when they are farther apart than `reach_A`, and a longer
  reach can pass `max_states` (F133).
- A band can end on the saddle of another step.  For N2 on Ru(0001) two starts of five did with
  `optimizer="lbfgs"` and `refine="surrogate"` together, and one of five with the latter alone (F149).
  The descents find it out and `trusted` is false.  Neither is the default.
- `atoms.surrogate_transition_state` without a prior can keep asking for a structure whose atoms overlap, and
  end with `converged=False` (F121); a prior, or inverse distances, avoid it.
- `docs/CASE_LOG.md` lists every failure found so far and what became of it.

### 8.2 What `msdep` imports

- **In `srxnkit`**: analysis of reactions on a potential energy surface: numerics,
  validation by verdicts, symmetry, bond graphs and chemical roles, reaction families
  and steps without templates, structures from graphs, searches for saddles and paths,
  vibrational modes and descents, slabs, sites, coordination and placements, geometric
  checks of steric fit and of the sites a precursor reaches, and structure matching.
- **In `msdep`, or another package built on srxnkit**: thermochemistry (partition
  functions, free energies, chemical potentials), rate constants, microkinetics, grand
  canonical and kinetic Monte Carlo, deposition cycles with their growth and
  selectivity, and process simulation.

What is meant to be imported from outside, and stays where it is:

| From | Names |
|---|---|
| `srxnkit.surfaces` | `generate_slabs`, `find_adsorption_sites`, `find_dangling_bonds`, `find_groups`, `find_ligands`, `coordination_numbers`, `evaluate_precursor_blocking`, `vacuum_gap`, `adsorption_footprint`, `pairwise_exclusion_radius`, `mean_projected_area`, `buried_volume`, `approach_solid_angle`, `exposed_atoms`, `site_spacing` |
| `srxnkit.surfaces.steric_fit` | `Body`, `Surroundings`, `anchors_of`, `random_turns`, `random_pair_turns` |
| `srxnkit.graphs` | `StructureRoles`, `AtomRole`, `attach_roles`, `read_roles` |
| `srxnkit.graphs.bonds`, `srxnkit.graphs.contacts` | `bond_pairs`; `contact_distance` |
| `srxnkit.numerics` | `neighbors_within`, `minimum_image`, `union_of_disks`, `hemisphere_directions` |
| `srxnkit.atoms` | `minimum_energy_path`, `find_saddle`, `modes_from_calculator`, `match_structures` |
| `srxnkit.networks` | `half_reaction_network`, `coreactant_network`, `explore_network` |
| `srxnkit.geometry` | `placement_verdict` |
| `srxnkit.validation.verdicts` | `Verdict`, `GuardReport` |
| `srxnkit.validation.role_checks` | `inhibitor_intact` |

What `msdep` adds:

| It calculates | From |
|---|---|
| chemical potentials $\Delta\mu(T, P)$, free energies | energies of minima and their modes |
| rates $k(T, P)$ by transition state theory | barriers, modes at the saddle, the verdicts on both |
| coverages, by GCMC and kMC off any lattice | sites, `steric_fit`, energies of a calculator |
| deposition cycles: growth per cycle, roughness, selectivity | all of these, pulse after pulse |

A result carries its verdicts along: `GuardReport.absorb` takes those of what it was
built from, and `trusted` is false when one of them failed.  The equations and exact tests
for the sampling are in [MSDEP_HANDOFF.md](MSDEP_HANDOFF.md); which functions of `msdep`
have their place here, in [MSDEP_CROSS_AUDIT.md](MSDEP_CROSS_AUDIT.md).

## 9. Settings on one page

Every search and network takes its settings as keywords, or as one frozen record,
`options=`, which can be kept, printed, compared and used again.  Not both.
`dataclasses.replace(options, fmax=...)` gives a changed copy.

| Workflow | Function | Record | Most often changed |
|---|---|---|---|
| a minimum | `atoms.relax_to_minimum` | `saddles.FollowingSettings`, as `settings=` | `fmax`, `max_relax_steps` |
| a saddle from a guess | `atoms.find_saddle` | `atoms.SaddleSearchSettings` | `method`, `settings`, `true_saddle` |
| a barrier between two minima | `atoms.minimum_energy_path` | `atoms.MinimumPathSettings` | `settings`, `refine`, `max_bands` |
| a path through intermediates | `atoms.connected_path` | `atoms.ConnectedPathSettings` | `max_cycles`, `explore`, `lower_routes` |
| precursor on a surface | `networks.half_reaction_network` | `networks.HalfReactionSettings` | `group`, `max_depth`, `families`, `reactive_roles` |
| co-reactant on what is left | `networks.coreactant_network` | `networks.CoreactantSettings` | `center`, `reach` |
| two molecules on one surface | `networks.coadsorbed_network` | `networks.CoadsorptionSettings` | `reach_A`, `allow_radicals` |
| a network from bare graphs | `networks.enumerate_network` | `networks.EnumerationSettings` | `max_states`, `beam`, `score` |
| bands of a surface network | `networks.network_bands` | `networks.SurfaceBandSettings` | `neb_settings`, `identity`, `lift_A`, `n_workers` |
| bands of a gas network | `networks.gas_network_bands` | `networks.GasBandSettings` | `separation_A`, `n_workers` |
| all of a surface network | `networks.explore_network` | `networks.SurfaceExplorationSettings` | `max_step_eV`, `bands`, `n_workers` |
| all of a gas network | `networks.explore_gas_network` | `networks.GasExplorationSettings` | `max_step_eV`, `artn_searches`, `n_workers` |

The records of the methods go inside these:

| Method | Record | Given as |
|---|---|---|
| elastic band | `paths.NEBSettings` | `settings` of a path, `neb_settings` of a network |
| growing or freezing string | `paths.StringSettings` | `string_settings` |
| dimer | `saddles.DimerSettings` | `refine_settings`; `settings` of `SaddleSearchSettings` |
| eigenvector following | `saddles.EigenvectorFollowingSettings` | the same, with `refine` or `method="eigenvector"` |
| following on a surrogate | `surrogate.SurrogateFollowingSettings` | the same, with `refine` or `method="surrogate"` |
| descents from a saddle | `saddles.FollowingSettings`, `atoms.QUICK_DESCENT` | `descent_settings` of the searches in `atoms` |
| ARTn | `saddles.ARTnSettings` | the same, with `"artn"`; `explore_settings` |
| search on a surrogate, and what it assumes | `surrogate.SurrogateSearchSettings`, `surrogate.RegressionSettings` (`FourierSettings`, `LinearSettings`) | `settings`, `regression` of `atoms.surrogate_transition_state` |

```python
from dataclasses import replace

from srxnkit.atoms import MinimumPathSettings
from srxnkit.networks import SurfaceExplorationSettings
from srxnkit.paths import NEBSettings
from srxnkit.saddles import DimerSettings

quick = MinimumPathSettings(settings=NEBSettings(n_images=5, fmax=0.05))
tight = replace(quick, refine_settings=DimerSettings(fmax=1e-3))
survey = SurfaceExplorationSettings(max_step_eV=1.0, bands=False, n_workers=4)
assert tight.settings is quick.settings and quick.refine_settings is None
```

## 10. Speed

Three things, none of which changes a result.

**The compiled kernels.**  Neighbors within a cutoff, shortest images, and the energy
and forces by which a graph is embedded exist twice: in Python, and in C++ with
OpenMP.  Nothing needs the second.  To build it, with a C++17 compiler on the path
and the extra `accel` installed (`python -m pip install -e ".[accel]"`, which is
pybind11):

    python -m srxnkit.numerics.build_kernels

It is then used by itself.  The two give the same numbers to 1e-11, in the same order,
on any number of threads (`tests/test_accel_parity.py`).

```python
from srxnkit.numerics import accel

print(accel.accel_available(), accel.threads())       # True 1, or False 1 without it
with accel.accelerated(False):                        # as SRXNKIT_NO_ACCEL=1 for a program
    assert not accel.accel_available()
```

| Work, one thread | Python, ms | Compiled, ms | |
|---|---|---|---|
| `neighbors_within`, 576 atoms, 3 Å | 5.2 | 0.29 | 18x |
| `neighbors_within`, 2304 atoms, 6 Å | 63 | 3.9 | 16x |
| energy and forces of an embedding, 349 atoms | 0.046 | 0.008 | 5.8x |
| `minimum_image`, 100 000 vectors | 21 | 3.0 | 7x |

`OMP_NUM_THREADS`, or `accel.set_threads(n)`, gives the kernels more threads.  It pays
from some thousands of atoms, or 100 000 vectors, on; below that one is used.

**Processes.**  `n_workers=4` shares out what is independent.  The result is that of one
process, in the same order.

<!-- not run: starts processes, and needs a potential -->
```python
from srxnkit.networks import explore_network
from srxnkit.surfaces import relax_candidates

if __name__ == "__main__":                            # each process reads this file again
    out = explore_network(network, surface, gas, calculator, n_workers=4)
    minima = relax_candidates(starts, calculator, "relaxed", n_workers=4)
```

What is shared out, and what is not:

| Work | How | From how much on |
|---|---|---|
| relaxing states (`realize_network`) and candidates (`relax_candidates`), bands (`network_bands`, `gas_network_bands`) | processes | two |
| structures of states (`network_structures`) | processes | 32 states |
| restarts of `embed_graph` | processes | 32 |
| starts of one molecule (`adsorption_candidates`) | processes, a site each | 200 atoms to put down: sites x conformers x binding atoms x atoms of the molecule |
| pairs of sites (`bidentate_candidates`) | processes | 512 |
| distinct arrangements (`coverage_candidates`) | processes | 20 000 |
| neighbors, shortest images, the energy of an embedding | OpenMP threads of the compiled kernels | some thousands of atoms, 100 000 vectors |
| listing a network (`enumerate_network`), one relaxation, one band, `connected_path`, matching and merging | one process, one thread | - |

- **Keep the program under `if __name__ == "__main__":`.**
- **Starting processes takes 1 to 1.6 s**, so less work than in the table is done in the
  program itself, whatever `n_workers` says.  The numbers are where work of about two
  seconds begins, by the times measured for one item.  Nor are there ever more processes than items or
  processors (`numerics.effective_workers`).  Functions of your own can be shared out
  with `numerics.parallel_map(function, items, ..., n_workers=4, min_items=100)`.
- **The calculator is copied to each process.**  One that cannot be is used in one
  process, and a warning says why (`numerics.calculator_workers`): it is on a graphics
  card or another accelerator, whose memory would hold the model `n_workers` times; it
  runs under MPI; it works with files in one directory (ASE's `FileIOCalculator`); or it
  does not pickle.  ASE's `EMT` pickles until it has calculated once: give a new one.
  The device is what the calculator, or its model, says it is: one that hides it is not
  recognized.
- **No processes of processes.**  A worker calculates on one thread and starts none of
  its own, so `n_workers` is the number of cores in use.
- 33 states relaxed with EMT took 15.5 s in one process, 9.8 in two, 6.8 in four and 6.1
  in eight, on 12 cores.
- An error in one of them is raised in the program, and the others are stopped.

**Threads of NumPy.**  The arrays here are small, and a linear algebra library that
shares them out over all cores loses by it: building 92 structures took 6.4 s with the
threads it chose and 2.8 s with one.  Set `OPENBLAS_NUM_THREADS=1` (or
`MKL_NUM_THREADS=1`) before Python starts, unless the calculator needs them.  Worker
processes always have one each.
