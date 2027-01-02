# What msdep builds on srxnkit

For whoever works on the coverage sampling, the rates and the deposition cycles in `msdep`:
what to import, the equations that were found to be right, and the tests that show it.

## Scope

**In `srxnkit`**: analysis of reactions on a potential energy surface: numerics,
validation by verdicts, symmetry, bond graphs and chemical roles, reaction families and
steps without templates, structures from graphs, searches for saddles and paths,
vibrational modes and descents, slabs, sites, coordination and placements, geometric
checks of steric fit and of the sites a precursor reaches, and structure matching.

**In `msdep`, or another package built on srxnkit**: thermochemistry (partition
functions, free energies, chemical potentials), rate constants, microkinetics, grand
canonical and kinetic Monte Carlo, deposition cycles with their growth and selectivity,
and process simulation.

## Where the code is

In `msdep`, as the subpackage `msdep.offlattice` (since 2026-12-27).  It was in srxnkit for
a short time and never released; that version stays at commit `d027391`, for whoever builds
another package.  `main` does not hold it: its commits were grouped on 2026-12-30, and the
ones before are kept by pull request 66:

    git fetch origin refs/pull/66/head
    git show d027391:srxnkit/surfaces/gcmc.py

| In `msdep` | At `d027391` | Holds |
|---|---|---|
| `msdep/offlattice/moves.py` | `srxnkit/surfaces/gcmc_moves.py` | places on one site or two, the molecules there, trial states, final roles |
| `msdep/offlattice/gcmc.py` | `srxnkit/surfaces/gcmc.py` | grand canonical steps, several species, a potential, relaxation |
| `msdep/offlattice/kmc.py` | `srxnkit/surfaces/kmc.py` | the same places filled by rates |
| `msdep/offlattice/deposition.py` | `srxnkit/surfaces/deposition.py` | pulses in cycles, growth, roughness, selectivity |
| `tests/offlattice/` | `tests/surfaces/test_gcmc.py`, `test_gcmc_multi.py`, `test_kmc.py`, `test_deposition.py` | the exact answers below |
| `examples/offlattice/` | `examples/07_asd_off_lattice_gcmc/`, `examples/08_deposition_cycles/` | an inhibitor's coverage; growth on two surfaces |

Only imports and references changed on the way: the 42 tests pass there, and both examples
give the same numbers.  The version at `d027391` is LGPL-2.1-or-later, as srxnkit is.

`msdep` pins the commit of srxnkit that it was tested with.  What it takes from here is
below; when one of these names changes, `msdep` has to follow.

## How it came about

For whoever goes on from here.  `git fetch origin refs/pull/66/head` brings all of them; `git show` with
the commit gives the description, and for a merge `git diff COMMIT^1 COMMIT` what changed.

| Commit | Pull request | What it did |
|---|---|---|
| `eb3cc8a` | 33 | grand canonical steps of one species, off a lattice, and what a precursor still reaches |
| `d027391` | 34 | several species, molecules on two sites, filling by rates, deposition cycles: the last version here |
| `deb57c8` | 35 | the scope as above; this code taken out, `steric_fit` and the blocking of sites kept.  `msdep` pins this commit |
| `1d85d37` | 36 | the code is in `msdep.offlattice` |
| `29cc6f3` | 38 | `surfaces.sterics`, and what it could replace in `msdep` ([MSDEP_CROSS_AUDIT.md](MSDEP_CROSS_AUDIT.md)) |
| `585f87f` | 41 | the hand-off file |
| `73601be` | 47 | `srxnkit.export`: computed steps written as that file |

To go on: move the pin of `msdep` to a commit of `main`, run its tests, then take the rows of
MSDEP_CROSS_AUDIT.md one at a time.  What is still missing is at the end of this file.

## The hand-off file

`msdep` can also take computed steps as a file instead of importing anything:

    python -m srxnkit.export.msdep_handoff request.json -o handoff.json

`export.msdep_handoff.build_handoff` adds to a request what the structures and bond graphs
say (imaginary modes, the checks a barrier passes, equivalent ways, the room of each
species); it computes nothing with a potential and fills nothing in.  A step that was not
computed stays empty and does not converge.  The format is `srxnkit-msdep-handoff/1.0`.

Beside `schema_version` a file has `system`, `precursor`, `reactant`, `surface_model`,
`level_of_theory`, `provenance`; `steric_primitives`, the room of each species by its name;
and `reactions`.  `steps` and `species_sterics` hold the same again under the names that the
loader of `msdep` asks for, and can go once it reads the others.  `converged` of a reaction is
true only when every check of its `verdict` passed.  `mechanism_tag` is one of
`export.msdep_handoff.MECHANISMS`; one without a name there is `other`, with its name in
`mechanism_detail`.  `ts_xyz_path` is relative to the folder the request was read from.

Two channels came later: `desorption` and `diffusion`.  A step between sites has
`origin_site`, `target_site` and `jump_vector_A`, and its `degeneracy_sigma` is given, not counted
from bonds; a diffusion step without them is refused.  One with `barrierless: true` has no saddle:
`E_elec_ts_eV` is then the higher of its two ends and `n_imag_ts` is empty.  A loader has to read
that field before it asks for one imaginary mode.  Older files are read as before.

`export.write_event_catalog` writes such a file from a `networks.TransitionStore`, the folder where
`measure_transition`, `measure_approach` and `measure_network` (the steps of an explored network,
each checked again from its saddle) keep what they computed, failures with their reason
included.  Only trusted records go in.  A trusted one that misses a check of this file is listed under
`left_out` with its `step_id`, its two barriers, the `checks` it missed and a `reason`:
`small_reverse_barrier` (sound, but the barrier back is below `MIN_REVERSE_EV`), `missing_data` or
`failed_check`, which alone is an error.  A loader may pass `left_out` over; files without it are read as before.

An adsorption or desorption has `barrierless: false` and a saddle where there is a barrier on the way in.
Its state far away is the slab and the free molecule: the wavenumbers are those of both, without the
free motions of the molecule.  Its desorption is left out as `small_reverse_barrier` when the barrier on the
way in is below `MIN_REVERSE_EV`; the adsorption holds the same saddle.

## What to import

| For | Import |
|---|---|
| does a molecule fit here | `srxnkit.surfaces.steric_fit`: `Body`, `Surroundings`, `anchors_of`, `random_turns`, `random_pair_turns`, `perpendicular_to` |
| which sites are left to a precursor | `srxnkit.surfaces.evaluate_precursor_blocking`, `srxnkit.surfaces.BlockingReport` |
| the sites | `srxnkit.surfaces.find_groups`, `srxnkit.surfaces.find_ligands` (a methyl with its hydrogens), `srxnkit.surfaces.find_dangling_bonds` |
| pairs of sites, across every boundary | `srxnkit.numerics.neighbors_within` |
| who is who | `srxnkit.graphs.StructureRoles`, `srxnkit.graphs.AtomRole`, `srxnkit.graphs.attach_roles`, `srxnkit.graphs.read_roles` |
| sites per area, the vacuum left | `srxnkit.surfaces.functional_groups.group_density_per_nm2`, `srxnkit.surfaces.vacuum_gap` |
| evidence | `srxnkit.validation.verdicts.Verdict`, `srxnkit.validation.verdicts.GuardReport`, `srxnkit.validation.verdicts.Severity`, `srxnkit.validation.role_checks.inhibitor_intact` |
| how much room a species takes, how open a site is | `srxnkit.surfaces.sterics`; what it replaces in `msdep` is in [MSDEP_CROSS_AUDIT.md](MSDEP_CROSS_AUDIT.md) |
| bonds and contacts | `srxnkit.graphs.bonds.bond_pairs`, `srxnkit.graphs.bonds.molecule_bonds`, `srxnkit.graphs.bonds.covalent_distance`, `srxnkit.graphs.bonds.BOND_SCALE`, `srxnkit.graphs.contacts.contact_radius`, `srxnkit.graphs.contacts.CONTACT_SCALE` |
| smaller parts | `srxnkit.graphs.roles.molecule_roles`, `srxnkit.surfaces.functional_groups.ReactiveGroup`, `srxnkit.surfaces.functional_groups.middle_height_A`, `srxnkit.surfaces.orientations.binding_indices`, `srxnkit.surfaces.sites.as_site`, `srxnkit.numerics.check_settings`, `srxnkit.numerics.minimum_image`, `srxnkit.numerics.unit_vector`, `srxnkit.numerics.units.kT` |

One question to `Surroundings.fits`, step by step, is in the docstring of `steric_fit` and
in section 4.7 of the [user guide](USER_GUIDE.md).

## Grand canonical steps

A molecule brings a fragment to a site, which gives up its group; a byproduct leaves.
With $\Delta\mu$ the chemical potential of the molecule less that of the byproduct, and
$\Delta E$ the change of the energy of the surface and of what the gas side adds:

$$\text{insert:}\quad \min\left(1, \frac{M}{N+1}\, W\, e^{-(\Delta E - \Delta\mu)/kT}\right)$$

$$\text{remove:}\quad \min\left(1, \frac{N}{M+1}\, \frac{1}{W}\, e^{-(\Delta E + \Delta\mu)/kT}\right)$$

$$\text{turn:}\quad \min\left(1, \frac{W_\text{new}}{W_\text{old}}\, e^{-\Delta E/kT}\right)$$

$M$ is the number of free places before an insertion, $N$ that of molecules before the step.
In a removal $M + 1$ stands for the places free afterwards; for molecules on two sites count
them, for one removal can free several.

**The weight** $W$.  Of $k$ orientations drawn, $W = n_\text{clear}/k$ have room, and one of
those is taken at random.  To remove or turn a molecule, $W$ of where it is now comes from
its present orientation and $k - 1$ new ones, the present one counted as clear.  This is the
Rosenbluth weight of hard bodies (J. I. Siepmann and D. Frenkel, Mol. Phys. 75, 59, 1992).

**Three rules** without which the averages are wrong:

1. $W$ is in the acceptance.  Picking a clear orientation and leaving $W$ out favors crowded
   states: 0.73 where 0.637 is exact.
2. If the whole molecule has to fit on its way in, it has to fit on its way out, in the
   orientation the fragment has.  Refusing insertions only gives 0.54.
3. The group that comes back has to have room as well.

**Several species.**  Draw the species first, each equally often, for insertions and for
removals; $M$, $N$, $W$ and $\Delta\mu$ are then those of that species.  When insertions and
removals are not tried equally often, multiply by the ratio of how often.

**Two sites at once.**  A place is a pair of free sites at the right distance.  In a small
cell two sites are neighbors across more than one boundary, and each way is a place: a 2 x 2
lattice has 8, not 4.  A molecule held by two different atoms must be allowed either way
around: count bonds from the nearer of the two.

## Filling by rates

With the rates $k_i$ of all events possible now and $u, v$ uniform on $(0, 1]$: the time
goes on by $-\ln u / \sum_i k_i$, and event $j$ is the first with
$\sum_{i \le j} k_i \ge v \sum_i k_i$.  An event whose time is past the end of the pulse does
not happen.  After each event only the places near it have to be looked at again.

## Tests with exact answers

| System | Exact | Reached |
|---|---|---|
| sites that do not see each other | $1/(1 + e^{(\Delta E - \Delta\mu)/kT})$ | within 0.03 |
| two species on them | $K_i/(1 + \sum_j K_j)$, $K_i = e^{(\Delta\mu_i - \Delta E_i)/kT}$ | within 0.03 |
| two sites, bent fragments that hinder and attract each other | below: 0.637 | 0.641 |
| 2 x 2 periodic lattice, molecules on one site and on two | the sum over all ways to put them | within 0.03 |
| filling at one rate | $1 - e^{-kt}$ | 3.5 standard errors |

**Two sites.**  Two O-H 3.1 Å apart at 400 K, $K = e$, a fragment C-Cl whose Cl turns about
the axis, contact scale 0.9, 4 orientations.  On a grid of both angles take $w_1$, the
fraction of angles with room beside the other group, and $w_2$, the mean of
$e^{-U(\phi_1, \phi_2)/kT}$ over all pairs of angles, 0 where the two clash.  The mean
fraction of sites taken is

$$\theta = \frac{1}{2}\,\frac{2 K w_1 + 2 K^2 w_2}{1 + 2 K w_1 + K^2 w_2}.$$

With a whole molecule that has to fit too, $\theta$ is the same: that is what rule 2 is for.

## What is left to msdep

- $\Delta\mu(T, P)$ and $k(T, P)$: srxnkit gives energies, barriers and modes, not these.
- Molecules that move from one site to two without leaving first.  The code lets
  the two compete.
- Anything after a pulse: bonds that close, a film that gets denser.  There a function of
  the caller's is called after each pulse.
- A run with a machine-learned potential.  None was made.
