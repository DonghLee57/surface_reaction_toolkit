# The barriers of a whole network

All checks passed: **yes**.

## Steps

| system | step | what | barrier_eV | reaction_energy_eV | result | trusted |
|---|---|---|---|---|---|---|
| surface | * to S1 | ClLi(g) + O* to adduct | - | - | adsorption, no band asked for | - |
| surface | * to S2 | ClLi(g) to M-O* + Cl-Al* | - | - | an end is no minimum | - |
| surface | S1 to S3 | Li-Cl + O-H to Li-O + ClH | 1.597 | 0.897 | one step, saddle verified | yes |
| gas | * to S1 | b1f0: Br-H to none | - | - | too far uphill, no band | - |
| gas | * to S2 | b1f1: Br-H to Cl-H | 0.178 | -0.700 | one step, saddle verified | yes |
| gas | * to S3 | b1f1: Br-H to Br-Cl | 1.676 | 1.661 | one step, saddle verified | yes |

Energies are of the formula in `valence_bond.py`, not of the real materials.

## States

| system | state | gas_released | level_eV | minimum |
|---|---|---|---|---|
| surface | * | - | 0.000 | yes |
| surface | S1 | - | -1.014 | yes |
| surface | S2 | - | - | no |
| surface | S3 | ClH | -0.131 | yes |
| gas | * | - | 0.000 | yes |
| gas | S1 | - | 3.920 | yes |
| gas | S2 | - | -0.700 | yes |
| gas | S3 | - | 1.660 | yes |

## Stopped and taken up again

The whole gas run takes 3360 force calls. Stopped after 3310, it had kept 6 molecules and 1 of 2 bands; with `resume=True` it needed 1757 more: the band it was stopped in begins anew.

## Refined with a second potential

| step | barrier_eV | refined_barrier_eV | saddle_moved_A | ends_kept |
|---|---|---|---|---|
| b1f1: Br-H to Cl-H | 0.178 | 0.123 | 0.026 | yes |
| b1f1: Br-H to Br-Cl | 1.676 | 1.669 | 0.204 | yes |

The second potential is the same formula with the overlap 0.12 in place of 0.1.

## Figures

![Black: the relaxed states, against the start. Color: the saddle between two states, where a band was asked for; its barrier is from the state it leaves.](figures/fig1_levels_and_barriers.png)

*Black: the relaxed states, against the start. Color: the saddle between two states, where a band was asked for; its barrier is from the state it leaves.*

![Above: the step on the surface from the side: LiCl held by the hydroxyl, the saddle, and HCl leaving Li on the oxygen. Below: force calls of the gas network in one run, and of the same run stopped and taken up again.](figures/fig2_step_and_resumed_run.png)

*Above: the step on the surface from the side: LiCl held by the hydroxyl, the saddle, and HCl leaving Li on the oxygen. Below: force calls of the gas network in one run, and of the same run stopped and taken up again.*

## Checks

| check | result | what |
|---|---|---|
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.translational_invariance | PASS | the full Hessian obeys the acoustic sum rule |
| vib.numerical_zero_modes | INFO | modes below the eigensolver's resolution are zero, not imaginary |
| vib.zero_modes | PASS | the modes at zero energy are the ones symmetry requires |
| transition.rigid_projection | INFO | rigid-body motion is projected out of the Hessian |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.fidelity_shift | INFO | the barrier of the fast calculator beside the refined one |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| network.refined_ends | PASS | both ends keep their bonds with the accurate calculator |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.translational_invariance | PASS | the full Hessian obeys the acoustic sum rule |
| vib.numerical_zero_modes | INFO | modes below the eigensolver's resolution are zero, not imaginary |
| vib.zero_modes | WARN | the modes at zero energy are the ones symmetry requires |
| transition.rigid_projection | INFO | rigid-body motion is projected out of the Hessian |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.fidelity_shift | INFO | the barrier of the fast calculator beside the refined one |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| network.refined_ends | PASS | both ends keep their bonds with the accurate calculator |
| network.refined_steps | PASS | 2 of 2 bands are elementary steps to refine |
| network.computed | PASS | 2 of 2 refined steps were computed |
| law.atom_balance | PASS | all 4 states conserve atoms |
| network.placeable | PASS | states with an atom bonded to lattice atoms that no one place reaches are left out |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| network.gas_species | PASS | every gas molecule given has the bonds of the one exchanged |
| transition.search_converged | PASS | the search met its own convergence criterion |
| network.clean_surface | PASS | the clean surface keeps its graph on relaxation |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| network.embedding | WARN | every embedded guess has its state's bonds |
| network.relaxed_graph | INFO | 3 of 4 states are minima of the calculator |
| network.computed | PASS | 3 of 3 states were computed |
| network.pruned | INFO | kept 3 of 4 states, 2 of 3 edges |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.band_resolves_bonds | INFO | the bonds that break and form change gradually on both sides of the top |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.frozen_coupling | INFO | how hard the modes pull on the atoms PHVA holds still |
| vib.translational_invariance | INFO | the acoustic sum rule does not apply to a partial Hessian |
| vib.zero_modes | WARN | the modes at zero energy are the ones symmetry requires |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| network.computed | PASS | 1 of 1 bands were computed |
| law.atom_balance | PASS | all 4 states conserve atoms |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| network.relaxed_graph | PASS | 4 of 4 states have every molecule a minimum of the calculator |
| network.molecules | INFO | 6 distinct molecules relaxed for 4 states |
| network.computed | PASS | 3 of 3 states were computed |
| network.pruned | INFO | kept 3 of 4 states, 2 of 3 edges |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.translational_invariance | PASS | the full Hessian obeys the acoustic sum rule |
| vib.numerical_zero_modes | INFO | modes below the eigensolver's resolution are zero, not imaginary |
| vib.zero_modes | PASS | the modes at zero energy are the ones symmetry requires |
| transition.rigid_projection | INFO | rigid-body motion is projected out of the Hessian |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.translational_invariance | PASS | the full Hessian obeys the acoustic sum rule |
| vib.numerical_zero_modes | INFO | modes below the eigensolver's resolution are zero, not imaginary |
| vib.zero_modes | WARN | the modes at zero energy are the ones symmetry requires |
| transition.rigid_projection | INFO | rigid-body motion is projected out of the Hessian |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| network.computed | PASS | 2 of 2 bands were computed |
| barrier.map | PASS | the barrier of HBr + Cl to Br + HCl is the lowest pass of a map of the energy |
| resume.same | PASS | the run stopped and taken up again gives the barriers of the whole one |
| resume.fewer | PASS | what was done before the stop is not computed again |
