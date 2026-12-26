# Deposition cycles and selectivity

Three cycles of Al(CH3)3 and water on silanols without order, once bare and once after a
short dose of an inhibitor, (CH3)3Si-N(CH3)2. How much grows on each, how rough does it
get, and how long does the difference last? Then one pulse by rates: how fast does each
surface fill? Rigid molecules, made-up energies, no potential.

## How it works

1. **Sites.** Every pulse finds its own on the surface as it is: Al(CH3)3 the O-H groups,
   water the methyls on aluminum (`"Al-C"`, the whole CH3 leaves).
2. **A pulse of Al(CH3)3** leaves Al(CH3)2 on one hydroxyl or AlCH3 between two whose
   oxygens are 2.5 to 3.5 Å apart. The two compete in one Monte Carlo. A step takes a
   kind, one of its $M$ free places and some orientations, of which the fraction $W$ has
   room:
   $$P(N \to N+1) = \min\left(1, \frac{M}{N+1}\, W\, e^{-(\Delta E - \Delta\mu)/kT}\right),$$
   $M$ and $N$ of that kind; a place between two is a pair of free sites. The Al(CH3)3 needs
   room for the first; the bridge forms from a molecule already on one of the two, so only
   what it leaves needs room.
3. **A pulse of water** puts OH where a methyl was. Its H is the next cycle's site.
4. **After each pulse** the cell gets higher when less than 12 Å of vacuum is left.
5. **After each cycle** the topmost atoms, those no other hides from above, give the height
   and its scatter: the growth is the rise of their mean, the roughness $R_q$ their root
   mean square deviation. C, N, H and the inhibitor count for neither.
6. **Selectivity.** With $\theta$ the aluminum per nm² so far,
   $S = (\theta_G - \theta_{NG})/(\theta_G + \theta_{NG})$.
   `delay_cycles` is how much earlier the bare surface had as much.
7. **One pulse by rates.** An event at each place that has room, with the rate $k_i$; the
   next after $-\ln u / \sum k_i$, and it is event $j$ with the probability
   $k_j/\sum k_i$. Here $k$ is 1 per second times the fraction of orientations with room.
   Sites that do not see each other would fill as $1 - e^{-kt}$.

## Functions

| Step | Function | Settings |
|---|---|---|
| 1-5 | `srxnkit.surfaces.run_deposition_cycles` | `srxnkit.surfaces.PulseSpec`, `srxnkit.surfaces.DepositionSettings` |
| 1 | `srxnkit.surfaces.find_ligands` | |
| 2, 3 | `srxnkit.surfaces.run_off_lattice_gcmc`, `srxnkit.surfaces.GCMCSpecies` | `srxnkit.surfaces.GCMCSettings` |
| 6 | `srxnkit.surfaces.selectivity` | |
| 7 | `srxnkit.surfaces.run_off_lattice_kmc` | `srxnkit.surfaces.KMCSettings` |

## With a potential and a purge that moves the atoms

Any ASE calculator goes in as `calculator`. With `relax_steps` in the settings of a pulse
each trial is relaxed; `post_pulse_hook` gets the structure and the calculator after each
pulse, and returns it as the purge leaves it:

    from ase import units
    from ase.md.langevin import Langevin
    from ase.optimize import FIRE
    from sevenn.calculator import SevenNetCalculator      # or mace.calculators.mace_mp

    def densify(atoms, calculator):
        atoms.calc = calculator
        FIRE(atoms, logfile=None).run(fmax=0.1, steps=200)
        Langevin(atoms, 0.5 * units.fs, temperature_K=600, friction=0.02 / units.fs).run(4000)
        FIRE(atoms, logfile=None).run(fmax=0.05, steps=300)
        return atoms

    pulse = PulseSpec("Al(CH3)3", [one, between_two], post_pulse_hook=densify,
                      gcmc_settings=GCMCSettings(423.0, delta_mu, 500, relax_steps=30))
    run_deposition_cycles(slab, [pulse, water], settings=DepositionSettings(10),
                          calculator=SevenNetCalculator())

`reaction_energy_eV` of each species is then only what the gas side adds, and
`delta_mu` holds the pressures and entropies; srxnkit calculates neither. A hook that adds
or removes atoms has to attach roles itself. `gcmc.bonds_kept` fails when a relaxation in
the Monte Carlo takes a fragment or an inhibitor apart; what a hook does is not looked at.

## What this model leaves out

* Nothing moves once it is bound: no Al-O-Al closes, no film gets denser. Thickness and
  O/Al ratio are those of stacked fragments, not of Al2O3.
* All hydroxyls have one energy, and everything that finds room stays.
* The inhibitor does not react or leave, so all loss of selectivity here is growth on the
  sites it left open.
* The pulse by rates has time in units of one rate, not of an exposure.

## Run

    python examples/08_deposition_cycles/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/08_deposition_cycles/output`),
`--quick` uses a smaller surface and one run. It takes about 15 s, or 3 s. The exit code is
0 when every check passed. The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/*_start`, `*_after_3_cycles`: with roles, and the cycle each atom came in
  (`deposition_cycle`).
* `fig1_multicycle_growth`: aluminum, growth, hydroxyls and roughness by cycle.
* `fig2_asd_selectivity_and_kmc`: both surfaces and their selectivity; the pulse by rates.
* `data/table.csv`: every run and cycle. Runs share the surfaces and differ in the pulses.
